import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import LlamaTokenizer
from transformers.models.llama import LlamaForCausalLM

from .my_embedding_layer import MyEmbedding
from .icf_head import (  # ICF: Interval Change Fusion soft-prompt injection
    ICFStatusHead,
    ICFProgressionEmbedding,
    ICFSoftPrompt,
    ICFVisualProgressionPrompt,
)


class ALTER(nn.Module):
    def __init__(
        self,
        text_tokenizer_path,
        lang_model_path,
        pretrained_visual_encoder,
        pretrained_adapter,
        history_text_model_path=None,
        history_text_trainable=False,
        feature_cache_dir=None,
        max_region_size=10,
        max_img_size=1,
        image_num=32,
        region_num=34,
        use_mgtdt: bool = True,
        rta_mode: str = "cross_attn",
        deg_mode: str = "explicit_token",
        ce_aux_num_labels: int = 0,
        ce_aux_weight: float = 0.1,
        use_icf: bool = False,
        icf_aux_weight: float = 0.1,
        icf_n_soft: int = 4,
        icf_gamma_init: float = 0.0,
        icf_ss_gt_prob: float = 1.0,
        use_progression: bool = True,
        progression_gamma_init: float = 0.0,
        use_visual_progression: bool = False,
        visual_progression_gamma_init: float = 0.0,
    ):
        super().__init__()
        # Ablation without the RPD change token: 33 tokens/region (must match vocab + embedding cat)
        if not use_mgtdt:
            region_num = 33
        self.image_padding_tokens = []
        self.text_tokenizer = LlamaTokenizer.from_pretrained(text_tokenizer_path, trust_remote_code=True)
        self.base_text_vocab_size = len(self.text_tokenizer)
        special_token = {
            "additional_special_tokens": ["<image>", "</image>", "<region>", "</region>"]
        }

        self.image_padding_tokens = []
        for i in range(max_img_size):
            image_padding_token = ""
            for j in range(image_num):
                image_token = "<image" + str(i * image_num + j) + ">"
                image_padding_token = image_padding_token + image_token
                special_token["additional_special_tokens"].append(image_token)
            self.image_padding_tokens.append(image_padding_token)

        self.region_padding_tokens = []
        for i in range(max_region_size):
            region_padding_tokens = ""
            for j in range(region_num):
                region_token = "<region" + str(i * region_num + j) + ">"
                region_padding_tokens = region_padding_tokens + region_token
                special_token["additional_special_tokens"].append(region_token)
            self.region_padding_tokens.append(region_padding_tokens)

        self.text_tokenizer.add_special_tokens(special_token)
        self.text_tokenizer.pad_token_id = 0
        self.text_tokenizer.bos_token_id = 1
        self.text_tokenizer.eos_token_id = 2

        # Flash Attention 2: 1.5-2x speedup on Blackwell GPUs; requires bf16/fp16.
        # NaN-fix escape hatch (ICF-P3): ALTER_ATTN_IMPL=sdpa (or eager) lets
        # training fall back from flash_attention_2 without code edits. Default
        # unchanged => fully backward compatible.
        attn_impl = os.environ.get("ALTER_ATTN_IMPL", "flash_attention_2")
        self.lang_model = LlamaForCausalLM.from_pretrained(
            lang_model_path,
            trust_remote_code=True,
            attn_implementation=attn_impl,
            torch_dtype=torch.bfloat16,
        )
        if self.lang_model.get_input_embeddings().weight.shape[0] != self.base_text_vocab_size:
            self.lang_model.resize_token_embeddings(self.base_text_vocab_size)

        peft_config = LoraConfig(
            task_type="CAUSAL_LM",
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
        )
        # Call get_peft_model first (adapters initialize in fp32), then cast to
        # bf16, matching the Trainer --bf16 autocast behaviour.
        self.lang_model = get_peft_model(self.lang_model, peft_config)
        self.lang_model = self.lang_model.to(torch.bfloat16)
        self.lang_model.print_trainable_parameters()
        # gradient_checkpointing is disabled for roughly 30% higher throughput,
        # at the cost of memory. Uncomment the two lines below if you hit OOM.
        # self.lang_model.gradient_checkpointing_enable()
        # self.lang_model.enable_input_require_grads()

        self.embedding_layer = MyEmbedding(
            pretrained_visual_encoder=pretrained_visual_encoder,
            pretrained_adapter=pretrained_adapter,
            history_text_model_name=history_text_model_path,
            history_text_trainable=history_text_trainable,
            num_embeddings=self.base_text_vocab_size,
            feature_cache_dir=feature_cache_dir,
            use_mgtdt=use_mgtdt,
            rta_mode=rta_mode,
            deg_mode=deg_mode,
        )
        self.embedding_layer.weight = self.lang_model.get_input_embeddings().weight
        self.loss_function = nn.CrossEntropyLoss()
        self.hidden_dim = 4096
        self.voc_size = self.base_text_vocab_size

        # Auxiliary multi-label CE head on pooled ICF delta features (~0.07M params).
        # Enabled when ce_aux_num_labels > 0; loss = lm_loss + ce_aux_weight * BCE.
        self.ce_aux_num_labels = ce_aux_num_labels
        self.ce_aux_weight = ce_aux_weight
        if ce_aux_num_labels > 0:
            self.ce_head = nn.Linear(self.hidden_dim, ce_aux_num_labels, bias=False)
            nn.init.normal_(self.ce_head.weight, std=0.01)
        else:
            self.ce_head = None

        # ICF — Evidence-grounded Binary Prediction → Text-token injection.
        # Mutually exclusive with ce_head (cannot enable both).
        self.use_icf = use_icf
        self.icf_aux_weight = icf_aux_weight
        if use_icf:
            if ce_aux_num_labels > 0:
                raise ValueError("use_icf=True is mutually exclusive with ce_aux_num_labels > 0; disable ce_head.")
            self.icf_status_head = ICFStatusHead(hidden_dim=self.hidden_dim, num_classes=18)
            # ICF: continuous soft-prompt generator (present_prob -> soft tokens).
            # ReZero gate gamma_init=0.0 keeps step0 strictly equivalent to baseline.
            self.icf_soft_prompt = ICFSoftPrompt(
                num_classes=18,
                embed_dim=self.hidden_dim,
                n_soft=icf_n_soft,
                gamma_init=icf_gamma_init,
            )
            self.icf_n_soft = icf_n_soft
            # Scheduled sampling: probability of using GT-based soft-prompt vs
            # predicted-based during training. 1.0 = full teacher forcing.
            self.icf_ss_gt_prob = icf_ss_gt_prob
            # ICF: longitudinal progression conditioning. Produces a
            # progression-aware soft-prompt that is FUSED (added) onto the P1
            # status soft-prompt for has_prior samples only. ReZero gamma_init=0.0
            # keeps step0 identical to P1 pure-status behavior; no_prior samples
            # gracefully degrade to P1 status soft-prompt (progression term skipped).
            self.use_progression = use_progression
            if use_progression:
                self.icf_progression = ICFProgressionEmbedding(
                    num_classes=18,
                    embed_dim=self.hidden_dim,
                    n_soft=icf_n_soft,
                    gamma_init=progression_gamma_init,
                )
            else:
                self.icf_progression = None
            # ICF: learned visual-diff progression. Reads per-region prior-current
            # visual delta summaries (embedding_layer._icf_delta_regions, produced by
            # DeltaTokenGenerator/RPD) instead of noisy label-derived 4-state progression.
            # Same conditioning at train and inference (no exposure gap); mutually preferred
            # over label progression. ReZero gamma_init=0.0 => step0 == pure-status.
            self.use_visual_progression = use_visual_progression
            if use_visual_progression:
                self.icf_visual_progression = ICFVisualProgressionPrompt(
                    embed_dim=self.hidden_dim,
                    vis_dim=768,
                    n_soft=icf_n_soft,
                    gamma_init=visual_progression_gamma_init,
                )
            else:
                self.icf_visual_progression = None
        else:
            self.icf_status_head = None
            self.icf_soft_prompt = None
            self.icf_n_soft = 0
            self.icf_ss_gt_prob = icf_ss_gt_prob
            self.use_progression = False
            self.icf_progression = None
            self.use_visual_progression = False
            self.icf_visual_progression = None

    def _get_icf_pool(self):
        """Fetch the pooled region-mean visual features used by the ICF status head.

        Returns the (B, 4096) pool tensor produced during forward, or None when
        unavailable (e.g. no region tokens in the current batch).
        """
        return getattr(self.embedding_layer, "_icf_pool", None)

    def _build_soft_tokens(self, present_prob):
        """present_prob (B, 18) in [0,1] -> soft tokens (B, n_soft, hidden) via ICFSoftPrompt.

        Returns None when ICF is disabled. The dtype/device follow input present_prob;
        caller is responsible for casting to input_embedding.dtype before concat.
        """
        if self.icf_soft_prompt is None:
            return None
        return self.icf_soft_prompt(present_prob)

    def _fuse_progression(self, status_tokens, progression, has_prior):
        """Fuse P1 status soft-prompt with progression soft-prompt (has_prior only).

        Args:
            status_tokens: (B, n_soft, H) from ICFSoftPrompt (P1 path).
            progression:   (B, 18) long {0..3}, or None.
            has_prior:     (B,) bool / {0,1} tensor, or None.

        Returns:
            (B, n_soft, H) fused tokens. no_prior samples keep the pure status
            tokens (graceful degrade); has_prior samples get status + progression.
            When progression is disabled/unavailable, returns status_tokens as-is.

        DDP-safe: progression contribution is computed for the WHOLE batch (so the
        ICFProgressionEmbedding + its MLP always receive gradient under DDP), then
        masked to zero for no_prior rows via a (B,1,1) multiplier — no Python-side
        per-sample branching, no torch.where on the autograd path.
        """
        # ICF: learned visual-diff progression (preferred over noisy label path).
        # Reads per-region prior-current visual delta summaries stashed by the embedding
        # layer; conditioning is identical at train and inference (no exposure gap).
        if (
            getattr(self, "use_visual_progression", False)
            and self.icf_visual_progression is not None
            and not self.icf_visual_progression.is_gated_off
        ):
            delta_regions = getattr(self.embedding_layer, "_icf_delta_regions", None)
            if delta_regions is None:
                return status_tokens
            prog_tokens = self.icf_visual_progression(
                delta_regions.to(status_tokens.device), has_prior
            ).to(status_tokens.dtype)   # (B, n_soft, H); has_prior gating done inside
            return status_tokens + prog_tokens

        if (
            not getattr(self, "use_progression", False)
            or self.icf_progression is None
            or progression is None
            or self.icf_progression.is_gated_off
        ):
            return status_tokens

        prog = progression.to(status_tokens.device).long()
        prog_tokens = self.icf_progression(prog).to(status_tokens.dtype)   # (B, n_soft, H)

        if has_prior is None:
            return status_tokens + prog_tokens

        # Mask progression to has_prior rows only (no_prior => pure status).
        gate = has_prior.to(device=status_tokens.device).reshape(-1, 1, 1).to(status_tokens.dtype)
        return status_tokens + gate * prog_tokens

    @staticmethod
    def _assert_finite_soft_tokens(soft_tokens):
        """NaN-fix guard (ICF-P3): refuse to prepend non-finite soft tokens.

        A NaN/Inf soft token silently poisons the whole LLaMA backward (observed
        as grad_norm=nan from step1); failing fast here pins the blame to the
        soft-prompt path instead of an opaque optimizer blow-up.
        """
        if not torch.isfinite(soft_tokens).all():
            raise FloatingPointError(
                "ICF soft_tokens contain NaN/Inf before LLaMA prepend"
            )

    @staticmethod
    def _prepend_soft_prompt(input_embedding, soft_tokens, attention_mask=None, labels=None):
        """Inject soft tokens at the FIXED sequence-front position.

        This single helper is used by BOTH forward (training) and generate
        (inference), guaranteeing identical injection position. Soft tokens are
        prepended; attention_mask is extended with 1s (soft tokens are attended)
        and labels with -100 (soft tokens never contribute to LM loss).

        Args:
            input_embedding: (B, T, H)
            soft_tokens:      (B, n_soft, H), already cast to input_embedding.dtype
            attention_mask:   (B, T) or None
            labels:           (B, T) or None

        Returns:
            (new_input_embedding, new_attention_mask, new_labels)
        """
        b, n_soft, _ = soft_tokens.shape
        new_embed = torch.cat([soft_tokens, input_embedding], dim=1)    # (B, n_soft+T, H)

        new_mask = attention_mask
        if attention_mask is not None:
            pad = torch.ones(
                (b, n_soft), dtype=attention_mask.dtype, device=attention_mask.device
            )
            new_mask = torch.cat([pad, attention_mask], dim=1)

        new_labels = labels
        if labels is not None:
            ignore = torch.full(
                (b, n_soft), -100, dtype=labels.dtype, device=labels.device
            )
            new_labels = torch.cat([ignore, labels], dim=1)

        return new_embed, new_mask, new_labels

    def _train_present_prob(self, abnormality_labels):
        """Build training present-prob (B, 18) with per-sample scheduled sampling.

        For each sample, with probability icf_ss_gt_prob use GT-based present prob
        (hard 0/1 from abnormality_labels); otherwise use the ICFStatusHead-predicted
        present prob (differentiable softmax). The predicted branch keeps gradient
        flowing into icf_status_head so the soft-prompt path co-trains the predictor.

        Returns (B, 18) tensor, or None if no pool is available for the predicted path.
        """
        gt_prob = ICFStatusHead.present_prob_from_labels(
            abnormality_labels.to(torch.float32)
        )                                                               # (B, 18) {0,1}

        # Predicted present prob from the ICF visual pool (differentiable).
        pred_prob = None
        pool = self._get_icf_pool()
        if pool is not None:
            pool = pool.to(dtype=self.icf_status_head.status_proj.weight.dtype)
            logits = self.icf_status_head(pool)                               # (B, 18, 2)
            pred_prob = ICFStatusHead.present_prob_from_logits(logits)       # (B, 18)

        gt_prob = gt_prob.to(device=pred_prob.device if pred_prob is not None else gt_prob.device)

        # Full teacher forcing or no predictor available -> use GT directly.
        if self.icf_ss_gt_prob >= 1.0 or pred_prob is None:
            return gt_prob.to(dtype=pred_prob.dtype) if pred_prob is not None else gt_prob

        # Per-sample Bernoulli mask: 1 => GT branch, 0 => predicted branch.
        b = gt_prob.size(0)
        use_gt = (torch.rand(b, device=pred_prob.device) < self.icf_ss_gt_prob)
        use_gt = use_gt.unsqueeze(1).to(pred_prob.dtype)               # (B, 1)
        return use_gt * gt_prob.to(pred_prob.dtype) + (1.0 - use_gt) * pred_prob

    def forward(
        self,
        lang_x,
        vision_x,
        mask_x,
        region2area,
        attention_mask,
        labels,
        prior_image=None,
        prior_vision_x=None,
        prior_mask_x=None,
        prior_input_ids=None,
        prior_attention_mask=None,
        has_prior=None,
        abnormality_labels=None,        # (B, K) float, optional
        progression=None,               # ICF: (B, 18) long {0..3} per-class progression
    ):
        if labels.shape == lang_x.shape:
            input_embedding = self.embedding_layer(
                vision_x,
                mask_x,
                lang_x,
                region2area,
                prior_image=prior_image,
                prior_vision_x=prior_vision_x,
                prior_mask_x=prior_mask_x,
                prior_input_ids=prior_input_ids,
                prior_attention_mask=prior_attention_mask,
                has_prior=has_prior,
            )

            # ICF: inject continuous status soft-prompt at the FIXED sequence-front
            # position (identical to generate). Skipped entirely when gamma == 0 so that
            # step0 is bit-equivalent to the use_icf=False baseline (no length/attn change).
            if (
                self.use_icf
                and self.icf_soft_prompt is not None
                and not self.icf_soft_prompt.is_gated_off
                and abnormality_labels is not None
                and self._get_icf_pool() is not None
            ):
                present_prob = self._train_present_prob(abnormality_labels)
                if present_prob is not None:
                    soft_tokens = self._build_soft_tokens(present_prob).to(input_embedding.dtype)
                    # ICF: fuse longitudinal progression (has_prior rows only).
                    soft_tokens = self._fuse_progression(soft_tokens, progression, has_prior)
                    self._assert_finite_soft_tokens(soft_tokens)        # NaN-fix guard
                    input_embedding, attention_mask, labels = self._prepend_soft_prompt(
                        input_embedding, soft_tokens, attention_mask, labels
                    )

            output = self.lang_model(
                inputs_embeds=input_embedding,
                attention_mask=attention_mask,
                labels=labels,
            )

            lm_loss = output["loss"]
            total_loss = lm_loss
            ce_loss_value = None
            aux_kind = None
            if (
                self.ce_head is not None
                and abnormality_labels is not None
                and getattr(self.embedding_layer, "_last_ce_pool", None) is not None
            ):
                pool = self.embedding_layer._last_ce_pool.to(dtype=self.ce_head.weight.dtype)
                ce_logits = self.ce_head(pool)
                target = abnormality_labels.to(dtype=ce_logits.dtype, device=ce_logits.device)
                ce_loss = F.binary_cross_entropy_with_logits(ce_logits, target)
                total_loss = total_loss + self.ce_aux_weight * ce_loss
                ce_loss_value = ce_loss.detach()
                aux_kind = "ce_bce"
                aux_weight = self.ce_aux_weight
            elif (
                self.use_icf
                and self.icf_status_head is not None
                and abnormality_labels is not None
                and self._get_icf_pool() is not None
            ):
                # ICF auxiliary status loss — gradient isolated to the status head only
                # via pool.detach() inside compute_aux_loss.
                pool = self._get_icf_pool().to(dtype=self.icf_status_head.status_proj.weight.dtype)
                target = abnormality_labels.to(dtype=pool.dtype, device=pool.device)
                icf_loss = self.icf_status_head.compute_aux_loss(pool, target)
                total_loss = total_loss + self.icf_aux_weight * icf_loss
                ce_loss_value = icf_loss.detach()
                aux_kind = "icf"
                aux_weight = self.icf_aux_weight

            if ce_loss_value is not None and int(os.environ.get("RANK", "0")) == 0:
                self._loss_decomp_step = getattr(self, "_loss_decomp_step", 0) + 1
                if self._loss_decomp_step % 50 == 1:
                    lm_v = float(lm_loss.detach())
                    aux_v = float(ce_loss_value)
                    ratio = (aux_weight * aux_v) / max(lm_v, 1e-8)
                    print(f"[loss_decomp] micro={self._loss_decomp_step} kind={aux_kind} lm={lm_v:.4f} aux_raw={aux_v:.4f} aux_weighted={aux_weight * aux_v:.4f} ratio_to_lm={ratio:.3f}", flush=True)

            # Release the autograd-graph reference held by `_last_ce_pool` now
            # that consumption (or skip) is complete. Otherwise it would survive
            # until the next forward overwrites it, pinning ICF + RPD
            # activations in memory across the optimizer step.
            self.embedding_layer._last_ce_pool = None
            # Release independent ICF pool.
            self.embedding_layer._icf_pool = None
            self.embedding_layer._icf_delta_regions = None

            result = dict(loss=total_loss)
            if ce_loss_value is not None:
                result["ce_loss"] = ce_loss_value
            return result

    def generate(
        self,
        lang_x,
        vision_x,
        mask_x,
        region2area,
        prior_image=None,
        prior_vision_x=None,
        prior_mask_x=None,
        prior_input_ids=None,
        prior_attention_mask=None,
        has_prior=None,
        progression=None,
    ):
        with torch.no_grad():
            input_embedding = self.embedding_layer(
                vision_x,
                mask_x,
                lang_x,
                region2area,
                prior_image=prior_image,
                prior_vision_x=prior_vision_x,
                prior_mask_x=prior_mask_x,
                prior_input_ids=prior_input_ids,
                prior_attention_mask=prior_attention_mask,
                has_prior=has_prior,
            )

            # ICF soft-prompt injection — active when the status head produced a pool.
            do_inject = (
                self.use_icf
                and self.icf_status_head is not None
                and self.icf_soft_prompt is not None
                and not self.icf_soft_prompt.is_gated_off
                and self._get_icf_pool() is not None
            )
            if do_inject:
                pool = self._get_icf_pool().to(dtype=self.icf_status_head.status_proj.weight.dtype)
                logits = self.icf_status_head(pool)                                       # (B, 18, 2)
                present_prob = ICFStatusHead.present_prob_from_logits(logits)            # (B, 18)
                soft_tokens = self._build_soft_tokens(
                    present_prob.to(self.icf_soft_prompt.mlp[0].weight.device)
                ).to(input_embedding.dtype)
                soft_tokens = self._fuse_progression(soft_tokens, progression, has_prior)
                self._assert_finite_soft_tokens(soft_tokens)
                input_embedding, _, _ = self._prepend_soft_prompt(
                    input_embedding, soft_tokens, attention_mask=None, labels=None
                )

            self.embedding_layer._last_ce_pool = None
            self.embedding_layer._icf_pool = None

            generation = self.lang_model.generate(
                inputs_embeds=input_embedding,
                max_new_tokens=1024,
                top_k=30,
                eos_token_id=self.text_tokenizer.eos_token_id,
                pad_token_id=self.text_tokenizer.pad_token_id,
            )
            report = self.text_tokenizer.batch_decode(generation, skip_special_tokens=True)

        return report
