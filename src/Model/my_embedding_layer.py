import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoModel

from .delta_token_generator import DeltaTokenGenerator
from .global_to_region_proxy import GlobalToRegionProxy
from .helpers import PerceiverResampler
from .gpi import GlobalPriorIntegration
from .vit_3d import ViT

# Pre-extracted frozen ViT feature cache directory (optional, reused across epochs).
_FEATURE_CACHE_DIR = None  # override via feature_cache_dir arg or ALTER_VIT_CACHE_DIR env var

REGIONS = [
    "abdomen",
    "bone",
    "breast",
    "esophagus",
    "heart",
    "lung",
    "mediastinum",
    "pleura",
    "thyroid",
    "trachea and bronchie",
]


class MyEmbedding(nn.Module):
    def __init__(
        self,
        pretrained_visual_encoder=None,
        pretrained_adapter=None,
        history_text_model_name=None,
        history_text_trainable=False,
        num_embeddings=32000,
        embedding_dim=4096,
        perceiver_num=32,
        vis_dim=768,
        patch_size=32,
        frame_patch_size=4,
        feature_cache_dir=None,
        use_region_query: bool = False,  # True: per-region learnable proxy query
        use_mgtdt: bool = True,  # False: omit RDE change token (33 tokens/region)
        mgtdt_pool_mode: str = "max",  # DEG pooling mode: "max" (default) or "mean" (ablation)
        rta_mode: str = "cross_attn",  # RTA proxy mode: "cross_attn" (default), "global_mean", or "off"
        deg_mode: str = "explicit_token",  # DEG mode: "explicit_token" (default) or "implicit_residual"
    ):
        super().__init__()
        self.use_mgtdt = use_mgtdt
        self.mgtdt_pool_mode = mgtdt_pool_mode
        self.deg_mode = deg_mode
        self.rta_mode = rta_mode  # ablation: "off" fully bypasses region-diff fusion
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.feature_cache_dir = feature_cache_dir or _FEATURE_CACHE_DIR
        if self.feature_cache_dir:
            os.makedirs(self.feature_cache_dir, exist_ok=True)
        self.weight = nn.Parameter(
            torch.randn((num_embeddings, embedding_dim)),
            requires_grad=True,
        )
        self.image_token_weight = nn.Parameter(torch.randn((2, embedding_dim)), requires_grad=True)
        self.region_token_weight = nn.Parameter(torch.randn((2, embedding_dim)), requires_grad=True)

        self.vision_encoder = ViT(
            image_size=512,
            frames=512,
            image_patch_size=patch_size,
            frame_patch_size=frame_patch_size,
            dim=vis_dim,
            depth=12,
            heads=8,
            mlp_dim=2048,
            dropout=0.1,
            emb_dropout=0.1,
        )
        self.mask_encoder = ViT(
            image_size=256,
            frames=64,
            image_patch_size=patch_size,
            frame_patch_size=16,
            dim=255,
            depth=3,
            heads=8,
            mlp_dim=512,
            channels=1,
            dropout=0.1,
            emb_dropout=0.1,
        )

        if pretrained_visual_encoder is not None:
            vit3d_ckpt = torch.load(pretrained_visual_encoder, map_location="cpu")
            self.vision_encoder.load_state_dict(vit3d_ckpt, strict=True)

        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        # Frozen modules must also be in eval mode to disable dropout/BN noise.
        # Without this, dropout (rate=0.1 × 12 transformer blocks) makes ViT output
        # stochastic per forward pass — incompatible with pre-extracted features
        # and violates the "frozen" semantics. See train() override below.
        # Note: ALTER_FORCE_VIT_TRAIN=1 disables the .eval() patch to test H2
        # (an earlier variant was trained with ViT in train() mode → dropout active)
        if os.environ.get("ALTER_FORCE_VIT_TRAIN", "0") != "1":
            self.vision_encoder.eval()

        self.vis_dim = vis_dim
        self.perceiver = PerceiverResampler(dim=self.vis_dim, num_latents=perceiver_num)
        if pretrained_adapter is not None:
            state_dict = torch.load(pretrained_adapter, map_location="cpu")
            self.perceiver.load_state_dict(state_dict["perceiver"])

        self.gpi = GlobalPriorIntegration(dim=self.vis_dim, d_state=16, d_conv=4)
        self.fc = nn.Linear(self.vis_dim, self.embedding_dim)
        self.mask_fc = nn.Linear(255, self.embedding_dim)
        self.region_prior_proj = nn.Linear(self.vis_dim, self.vis_dim)
        self.region_delta_proj = nn.Linear(self.vis_dim, self.vis_dim)
        self.region_gate = nn.Sequential(
            nn.Linear(self.vis_dim * 3, self.vis_dim),
            nn.SiLU(),
            nn.Linear(self.vis_dim, self.vis_dim),
            nn.Sigmoid(),
        )
        self.region_norm = nn.LayerNorm(self.vis_dim)
        self.mask_prior_proj = nn.Linear(255, 255)
        self.mask_delta_proj = nn.Linear(255, 255)
        self.mask_gate = nn.Sequential(
            nn.Linear(255 * 3, 255),
            nn.SiLU(),
            nn.Linear(255, 255),
            nn.Sigmoid(),
        )
        self.mask_norm = nn.LayerNorm(255)

        self.use_region_query = use_region_query
        self.global_to_region_proxy = GlobalToRegionProxy(
            dim=self.vis_dim, heads=8,
            use_learnable_query=use_region_query,
            num_regions=len(REGIONS),
            num_query_tokens=perceiver_num,
            rta_mode=rta_mode,
        )

        # DeltaTokenGenerator: compress current-prior temporal difference into an explicit change-summary token.
        self.delta_token_gen = DeltaTokenGenerator(dim=self.vis_dim, pool_mode=self.mgtdt_pool_mode)
        self.change_fc = nn.Linear(self.vis_dim, self.embedding_dim, bias=False)
        nn.init.normal_(self.change_fc.weight, std=0.01)  # small init to avoid injecting high-variance noise into LLaMA at training start

        # Cross-region interaction is disabled in ALTER: regional temporal evidence
        # is carried by RDE (per-region prior proxy + change token) and summarized
        # for PSR, so no additional cross-region routing module is instantiated.
        self.tscri = None
        self.petra = None

        # Stash for the ALTER CE-aux head. Reset on every forward; cleared by
        # ALTER.forward after consumption to release the autograd graph.
        self._last_ce_pool = None

        # PSR stashes: populated during forward, consumed by ALTER ICF modules.
        self._icf_pool = None          # (B, 4096) — mean-pooled region features for status head
        self._icf_delta_regions = None # (B, R, 768) — per-region RDE delta summaries for visual progression

        self.history_text_encoder = None
        self.history_text_proj = None
        self.history_cross_attn = None
        self.history_gate = None
        self.history_norm = None
        if history_text_model_name:
            self.history_text_encoder = AutoModel.from_pretrained(history_text_model_name, trust_remote_code=True)
            if not history_text_trainable:
                for param in self.history_text_encoder.parameters():
                    param.requires_grad = False
            text_hidden_size = self.history_text_encoder.config.hidden_size
            self.history_text_proj = nn.Sequential(
                nn.Linear(text_hidden_size, self.embedding_dim),
                nn.GELU(),
                nn.Linear(self.embedding_dim, self.embedding_dim),
            )
            self.history_cross_attn = nn.MultiheadAttention(
                embed_dim=self.embedding_dim,
                num_heads=8,
                batch_first=True,
            )
            self.history_gate = nn.Sequential(
                nn.Linear(self.embedding_dim * 2, self.embedding_dim),
                nn.SiLU(),
                nn.Linear(self.embedding_dim, self.embedding_dim),
                nn.Sigmoid(),
            )
            self.history_norm = nn.LayerNorm(self.embedding_dim)

    def train(self, mode: bool = True):
        """Override train() to keep frozen vision_encoder in eval mode regardless of parent state.

        This makes the frozen ViT fully deterministic (dropout disabled), which is
        the standard practice for frozen backbones and required for pre-extracted
        feature compatibility.

        ALTER_FORCE_VIT_TRAIN=1 disables the override (ViT follows parent train/eval).
        """
        super().train(mode)
        if os.environ.get("ALTER_FORCE_VIT_TRAIN", "0") != "1":
            self.vision_encoder.eval()
        return self

    def _encode_volume_tokens(self, volume_tensor, cache_key=None):
        # NEW: pre-extracted ViT feature shortcut.
        # Input convention:
        # 6D (B, S, C, H, W, D): raw CT volume → run frozen ViT
        # 4D (B, S, V, D):       pre-extracted ViT output → skip ViT, go straight to Perceiver
        # ViT is frozen, so pre-extraction is bit-exact equivalent (verified).
        if volume_tensor.dim() == 4:
            batch_size, steps, _, _ = volume_tensor.shape
            vision_temp = rearrange(volume_tensor, "b s v d -> (b s) v d")
        else:
            batch_size, steps, _, _, _, _ = volume_tensor.shape
            # cache_key: cache ViT+Perceiver output at inference (not cached during training since Perceiver is trainable).
            if cache_key is not None and not self.training:
                cache_path = os.path.join(self.feature_cache_dir, f"{cache_key}.pt")
                if os.path.exists(cache_path):
                    cached = torch.load(cache_path, map_location=volume_tensor.device, weights_only=False)
                    return cached.to(dtype=volume_tensor.dtype)

            vision_temp = rearrange(volume_tensor, "b s c h w d -> (b s) c h w d")
            with torch.no_grad():
                vision_temp, _ = self.vision_encoder(vision_temp)
        vision_temp = rearrange(vision_temp, "(b s) v d -> b s v d", b=batch_size, s=steps)
        vision_temp = vision_temp.unsqueeze(2)
        vision_temp = self.perceiver(vision_temp)
        num_latents = vision_temp.shape[2]
        vision_temp = rearrange(vision_temp, "b s n d -> (b s n) d")
        vision_temp = rearrange(vision_temp, "(b t) d -> b t d", b=batch_size, t=num_latents * steps)
        return vision_temp

    def _fuse_history_text(self, image_embedding, prior_input_ids, prior_attention_mask, has_prior_mask):
        if self.history_text_encoder is None or prior_input_ids is None or prior_attention_mask is None:
            return image_embedding
        if has_prior_mask is None or not has_prior_mask.any():
            return image_embedding

        has_prior_mask = has_prior_mask.to(device=image_embedding.device, dtype=torch.bool)
        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()

        # Only encode history text for samples that have a prior, skipping zero-padded entries.
        requires_grad = any(param.requires_grad for param in self.history_text_encoder.parameters())
        with torch.set_grad_enabled(requires_grad):
            text_outputs = self.history_text_encoder(
                prior_input_ids[has_prior_idx],
                attention_mask=prior_attention_mask[has_prior_idx],
            )
        # Use the full token sequence (not just CLS) for fine-grained image-text correspondence.
        text_seq = text_outputs.last_hidden_state                          # (b', L, text_dim)
        text_seq = self.history_text_proj(text_seq).to(dtype=image_embedding.dtype)  # (b', L, emb_dim)

        # Cross-attention: image tokens as query, prior text tokens as key/value.
        key_padding_mask = (prior_attention_mask[has_prior_idx] == 0)       # True  padding
        cross_out, _ = self.history_cross_attn(
            query=image_embedding[has_prior_idx],
            key=text_seq,
            value=text_seq,
            key_padding_mask=key_padding_mask,
        )
        gate = self.history_gate(torch.cat([image_embedding[has_prior_idx], cross_out], dim=-1))
        fused_sub = self.history_norm(image_embedding[has_prior_idx] + gate * cross_out)

        fused = image_embedding.clone()
        fused[has_prior_idx] = fused_sub.to(dtype=fused.dtype)
        return fused

    def _encode_region_tokens(self, region_tensor):
        return self._encode_volume_tokens(region_tensor)

    def _encode_mask_embedding(self, mask_tensor):
        mask_embedding, _ = self.mask_encoder(mask_tensor)
        return torch.mean(mask_embedding, dim=1)

    def _fuse_region_history(self, current_tokens, prior_tokens, has_prior_mask):
        # rta_mode="off": skip regional proxy differencing entirely; region tokens are unchanged.
        if getattr(self, "rta_mode", "cross_attn") == "off":
            return current_tokens
        # Compute gate only for has-prior samples to avoid zero-vector gradient contamination.
        if has_prior_mask is None or not has_prior_mask.any():
            return current_tokens

        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()
        fused = current_tokens.clone()

        curr = current_tokens[has_prior_idx]
        pri = prior_tokens[has_prior_idx]
        delta_tokens = curr - pri
        gate = self.region_gate(torch.cat([curr, pri, delta_tokens], dim=-1))
        fused_tokens = self.region_norm(
            curr
            + gate * self.region_delta_proj(delta_tokens)
            + 0.5 * self.region_prior_proj(pri)
        )
        fused[has_prior_idx] = fused_tokens
        return fused

    def _fuse_mask_history(self, current_mask, prior_mask, has_prior_mask):
        # Compute gate only for has-prior samples to avoid zero-vector gradient contamination.
        if has_prior_mask is None or not has_prior_mask.any():
            return current_mask

        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()
        fused = current_mask.clone()

        curr = current_mask[has_prior_idx]
        pri = prior_mask[has_prior_idx]
        delta_mask = curr - pri
        gate = self.mask_gate(torch.cat([curr, pri, delta_mask], dim=-1))
        fused_mask = self.mask_norm(
            curr
            + gate * self.mask_delta_proj(delta_mask)
            + 0.5 * self.mask_prior_proj(pri)
        )
        fused[has_prior_idx] = fused_mask
        return fused

    def forward(
        self,
        vision_x,
        mask_x,
        text_input,
        region2areas,
        prior_image=None,
        prior_vision_x=None,
        prior_mask_x=None,
        prior_input_ids=None,
        prior_attention_mask=None,
        has_prior=None,
    ):
        # Reset CE-aux pool at entry — guarantees no stale graph survives from
        # a previous forward where `region_keys` was empty (defensive: the
        # `if region_keys` branch is the only place that re-assigns it).
        self._last_ce_pool = None
        # reset independent ICF pool on every forward (same lifecycle).
        self._icf_pool = None
        self._icf_delta_regions = None

        current_image = vision_x["image"]
        batch_size = current_image.shape[0]
        if has_prior is None:
            has_prior_mask = torch.zeros(batch_size, dtype=torch.bool, device=current_image.device)
        else:
            has_prior_mask = has_prior.to(device=current_image.device, dtype=torch.bool)

        current_image_tokens = self._encode_volume_tokens(current_image)
        if prior_image is None or not has_prior_mask.any():
            prior_image_tokens = torch.zeros_like(current_image_tokens)
        else:
            has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()
            prior_image_tokens = torch.zeros_like(current_image_tokens)
            # Only run ViT/Perceiver on has-prior samples; skip zero-padded entries.
            prior_image_tokens[has_prior_idx] = self._encode_volume_tokens(prior_image[has_prior_idx])

        # gpi already handles has_prior branching and applies LayerNorm internally;
        # use its output directly without a torch.where override (which would bypass LayerNorm).
        image_tokens = self.gpi(
            current=current_image_tokens,
            prior=prior_image_tokens,
            has_prior_mask=has_prior_mask,
        )
        global_history_tokens_for_region = prior_image_tokens  # (B, 32, 768)
        image_embedding = self.fc(image_tokens)
        image_embedding = self._fuse_history_text(
            image_embedding=image_embedding,
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_mask,
            has_prior_mask=has_prior_mask,
        )

        current_region_inputs = {key: value for key, value in vision_x.items() if key != "image"}
        current_mask_inputs = {key: value for key, value in mask_x.items()}
        # prior_vision_x and prior_mask_x are always empty (global prior only strategy)
        region_embeddings = {}

        region_keys = list(current_region_inputs.keys())
        _num_latents = self.perceiver.latents.shape[0]

        if region_keys:
            cur_stack = torch.cat([current_region_inputs[k] for k in region_keys], dim=0)  # 6D raw CT or 4D pre-ext
            # Validity check: sum over all non-batch dims (works for both 6D raw and 4D pre-extracted)
            cur_valid = cur_stack.abs().flatten(1).sum(dim=1) > 0  # [N*B]
            cur_all_tokens = torch.zeros(
                cur_stack.shape[0], _num_latents, self.vis_dim,
                device=cur_stack.device, dtype=cur_stack.dtype,
            )
            if cur_valid.any():
                cur_all_tokens[cur_valid] = self._encode_region_tokens(cur_stack[cur_valid])

            # prior region inputs are always empty (global prior only strategy)
            prior_all_tokens = torch.zeros_like(cur_all_tokens)

            cur_mask_stack = torch.cat([current_mask_inputs[k] for k in region_keys], dim=0)  # [N*B, 1, H, W, D]
            cur_mask_valid = cur_mask_stack.abs().sum(dim=(1,2,3,4)) > 0
            cur_mask_emb_all = torch.zeros(
                cur_mask_stack.shape[0], 255,
                device=cur_mask_stack.device, dtype=cur_mask_stack.dtype,
            )
            if cur_mask_valid.any():
                cur_mask_emb_all[cur_mask_valid] = self._encode_mask_embedding(cur_mask_stack[cur_mask_valid])

            # prior mask inputs are always empty (global prior only strategy)
            prior_mask_emb_all = torch.zeros_like(cur_mask_emb_all)

            region_pretokens = {}   # stash pre-FC region tokens for PSR pool
            delta_token_dict_768 = {}
            for i, key in enumerate(region_keys):
                s, e = i * batch_size, (i + 1) * batch_size
                region_tokens = cur_all_tokens[s:e]

                # GlobalToRegionProxy: Q=region_current, K/V=global_history
                proxy_prior = self.global_to_region_proxy(
                    region_current=region_tokens,
                    global_history=global_history_tokens_for_region,
                    has_prior_mask=has_prior_mask,
                    region_idx=i,     # index for the per-region learnable query
                )

                raw_region_tokens = region_tokens.clone()
                region_tokens = self._fuse_region_history(region_tokens, proxy_prior, has_prior_mask)

                current_mask_embedding = cur_mask_emb_all[s:e]
                mask_embedding = current_mask_embedding

                region_pretokens[key] = region_tokens           # (B, N, vis_dim)

                mask_embedding = self.mask_fc(mask_embedding)

                delta_token, delta_summary_768 = self.delta_token_gen(
                    raw_region_tokens, proxy_prior, has_prior_mask
                )  # (B, 1, 768), (B, 768)
                delta_token_dict_768[key] = delta_summary_768    # ICF
                delta_embedding = self.change_fc(delta_token.to(dtype=region_tokens.dtype))  # (B, 1, 4096)

                region_embeddings[key] = (mask_embedding, delta_embedding)

            # PSR visual pool: mean-pool every region's pre-fc tokens (B, N, 768)
            # over both the region and token axes, then project with self.fc →
            # (B, 4096). .detach() isolates the auxiliary status-BCE gradient from
            # the shared visual path.
            region_pool_768 = torch.stack(
                [region_pretokens[k].mean(dim=1) for k in region_keys], dim=0
            ).mean(dim=0)  # (B, 768)
            self._icf_pool = self.fc(
                region_pool_768.to(dtype=self.fc.weight.dtype)
            ).detach()  # (B, 4096)

            # RDE → PSR visual-progression source: stack per-region prior-current
            # delta summaries (B, R, vis_dim). .detach() isolates the LM-side
            # gradient (via the progression soft-prompt) from the shared visual path.
            self._icf_delta_regions = torch.stack(
                [delta_token_dict_768[k] for k in region_keys], dim=1
            ).detach()  # (B, R, 768)

            for key in region_keys:
                # project the per-region tokens into the LM embedding space
                region_embedding = self.fc(
                    region_pretokens[key].to(dtype=self.fc.weight.dtype)
                )  # (B, N, 4096)

                mask_embedding, delta_embedding = region_embeddings[key]

                if self.use_mgtdt:
                    if getattr(self, "deg_mode", "explicit_token") == "implicit_residual":
                        # DCC-DEG: add delta as a residual to region_embedding, no extra token
                        region_embedding = region_embedding + delta_embedding.expand_as(region_embedding)
                        region_embeddings[key] = torch.cat(
                            [region_embedding, mask_embedding.unsqueeze(1)], dim=1
                        )  # (B, 33, 4096) — no appended change token
                    else:
                        # default: explicit change token appended (B, 34, 4096)
                        region_embeddings[key] = torch.cat(
                            [region_embedding, mask_embedding.unsqueeze(1), delta_embedding], dim=1
                        )
                else:
                    # Ablation: no change token (B, 33, 4096)
                    region_embeddings[key] = torch.cat(
                        [region_embedding, mask_embedding.unsqueeze(1)], dim=1
                    )

        max_region = len(region_embeddings)
        tokens_per_region = next(iter(region_embeddings.values())).shape[1] if max_region > 0 else 0
        vision_region_embedding = torch.zeros(
            (batch_size, tokens_per_region * max_region, self.embedding_dim),
            device=text_input.device,
            dtype=image_embedding.dtype,
        )
        for i in range(batch_size):
            for j in range(len(region2areas[i])):
                region = region2areas[i][j]
                vision_region_embedding[i, j * tokens_per_region : (j + 1) * tokens_per_region, :] = region_embeddings[region][i, :, :].to(dtype=vision_region_embedding.dtype)

        target_dtype = self.weight.dtype
        base_weight = torch.cat(
            [
                self.weight,
                self.image_token_weight.to(target_dtype),
                self.region_token_weight.to(target_dtype),
            ],
            dim=0,
        )  # (vocab, dim)
        full_weight = torch.cat(
            [base_weight.unsqueeze(0).expand(batch_size, -1, -1), image_embedding, vision_region_embedding],
            dim=1,
        )  # (B, vocab+img_tokens+region_tokens, dim)

        text_input = F.one_hot(text_input, full_weight.shape[1]).to(full_weight.dtype).to(text_input.device)
        output = torch.matmul(text_input, full_weight)
        return output
