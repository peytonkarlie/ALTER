"""ICF: Evidence-grounded Binary Prediction → Text-token injection.

Replaces ICF v2's broken `ce_head` (BCE classifier that pollutes visual path) with
a status-token generator whose gradient flows back via LLM embedding lookup,
not directly into shared visual features.

Training mode (teacher forcing, default):
    abnormality_status_text (GT, from dataset) → tokenizer → prepended to lang_x
    LM CE flows back to LLM token embeddings (frozen) — visual path unaffected
    `ICFStatusHead.status_proj` is trained via auxiliary BCE on pool.detach()
        (gradient isolated to status_proj only; pool is detached)

Inference mode:
    ICFStatusHead(pool) → logits (B, 18, 2) → argmax → token id sequence → prepend to lang_x
    Then LLM generates report conditioned on predicted status

Key contrast with ICF v2 broken BCE head:
    v2:    BCE(ce_head(pool), GT) → pool **NOT detached** → grad flows to ICF → region tokens
    ICF:  BCE(ICFStatusHead(pool.detach()), GT) → pool detached → status_proj self-trained only
           Main signal: GT/predicted status tokens prepended to LM input → LM CE → LM embed (frozen)
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Must match Dataset.radgenome_dataset_train.RadGenomeDataset_Train.ICF_STATUS_CODES
# Order matches CT-RATE abnormality_label_columns.
ICF_STATUS_CODES: tuple = (
    "material", "arterial_calc", "cardiomegaly", "pericardial",
    "coronary_calc", "hiatal_hernia", "lymph", "emphysema",
    "atelectasis", "nodule", "opacity", "fibrotic",
    "pleural", "mosaic", "peribronch", "consolidation",
    "bronchiectasis", "septal",
)


class ICFStatusHead(nn.Module):
    """Status-token predictor that bridges visual classification and LLM generation.

    Architecture:
        pool (B, hidden_dim) → Linear(hidden_dim, 18*2) → logits (B, 18, 2)

    Loss is computed in ALTER.forward (BCE on pool.detach() for self-supervision).
    Forward inference returns logits + utilities to build prompt prefix.
    """

    def __init__(
        self,
        hidden_dim: int = 4096,
        num_classes: int = 18,
        status_codes: Sequence[str] = ICF_STATUS_CODES,
        bias: bool = False,
    ):
        super().__init__()
        assert len(status_codes) == num_classes, (
            f"status_codes len {len(status_codes)} != num_classes {num_classes}"
        )
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.status_codes = tuple(status_codes)

        # logits: (B, num_classes * 2) → view (B, num_classes, 2)
        self.status_proj = nn.Linear(hidden_dim, num_classes * 2, bias=bias)
        nn.init.normal_(self.status_proj.weight, std=0.01)
        if bias and self.status_proj.bias is not None:
            nn.init.zeros_(self.status_proj.bias)

    def forward(self, pool: torch.Tensor) -> torch.Tensor:
        """pool: (B, hidden_dim) → logits: (B, num_classes, 2)

        Note: caller (ALTER) typically passes pool.detach() to isolate gradient.
        """
        if pool.dim() != 2:
            raise ValueError(f"pool must be 2D (B, hidden_dim), got shape {tuple(pool.shape)}")
        if pool.size(1) != self.hidden_dim:
            raise ValueError(f"pool hidden_dim mismatch: expected {self.hidden_dim}, got {pool.size(1)}")
        logits = self.status_proj(pool)                            # (B, num_classes * 2)
        return logits.view(-1, self.num_classes, 2)                # (B, num_classes, 2)

    def predict_status_text(
        self,
        logits: torch.Tensor,
        threshold: float | None = None,
    ) -> List[str]:
        """Convert logits (B, 18, 2) to status text per sample.

        Args:
            logits: (B, num_classes, 2) from forward()
            threshold: If set, use sigmoid prob > threshold for `present`; else use argmax.

        Returns:
            List of B strings in format `[STATUS] code+, code-, ... [/STATUS]`
        """
        if threshold is None:
            # argmax: index 1 = present, 0 = absent
            choices = logits.argmax(dim=-1)            # (B, num_classes)
        else:
            # Threshold on softmax probability of `present`
            probs = logits.softmax(dim=-1)              # (B, num_classes, 2)
            choices = (probs[..., 1] > threshold).long()  # (B, num_classes)

        out = []
        for sample in choices:
            parts = [f"{self.status_codes[i]}{'+' if sample[i].item() == 1 else '-'}" for i in range(self.num_classes)]
            out.append("[STATUS] " + ", ".join(parts) + " [/STATUS]")
        return out

    @staticmethod
    def build_status_text_from_labels(
        labels: torch.Tensor,
        status_codes: Sequence[str] = ICF_STATUS_CODES,
    ) -> List[str]:
        """Build status text from ground-truth labels (B, 18) — used in teacher forcing.

        Matches RadGenomeDataset_Train._build_status_text format exactly.
        """
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if labels.size(1) != len(status_codes):
            raise ValueError(f"labels.size(1)={labels.size(1)} != status_codes len {len(status_codes)}")
        out = []
        for sample in labels:
            parts = [f"{status_codes[i]}{'+' if sample[i].item() > 0.5 else '-'}" for i in range(len(status_codes))]
            out.append("[STATUS] " + ", ".join(parts) + " [/STATUS]")
        return out

    @staticmethod
    def present_prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
        """logits (B, num_classes, 2) -> present probability (B, num_classes).

        present prob = softmax over the 2-way {absent, present} dim, take index 1.
        Differentiable: used to feed ICFSoftPrompt in train/predicted paths.
        """
        return logits.softmax(dim=-1)[..., 1]

    @staticmethod
    def present_prob_from_labels(labels: torch.Tensor) -> torch.Tensor:
        """GT labels (B, num_classes) {0,1} -> present probability (B, num_classes).

        GT labels are used directly as hard present probabilities (0.0 / 1.0).
        Used by the GT branch of scheduled sampling during training.
        """
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        return (labels > 0.5).to(labels.dtype)

    def compute_aux_loss(
        self,
        pool: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute BCE auxiliary loss for self-training ICFStatusHead.

        Critical: pool is DETACHED inside this method to isolate gradient.
        BCE updates ONLY status_proj.weight, never ICF / region tokens.

        Args:
            pool: (B, hidden_dim) — typically the ICF pool from embedding_layer._last_ce_pool
            labels: (B, num_classes) binary labels (float, 0 or 1)

        Returns:
            scalar BCE loss
        """
        pool_detached = pool.detach()                                   # GRADIENT ISOLATION
        logits = self.forward(pool_detached)                            # (B, num_classes, 2)
        # Use softmax cross-entropy over 2 classes (equivalent to binary CE on logit diff)
        log_probs = logits.log_softmax(dim=-1)                          # (B, num_classes, 2)
        target_ids = (labels > 0.5).long()                              # (B, num_classes) {0, 1}
        loss = -log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1).mean()
        return loss


def _mlp_fp32(mlp: nn.Sequential, x32: torch.Tensor) -> torch.Tensor:
    """Run a [Linear, GELU, Linear] stack in fp32 regardless of parameter dtype.

    NaN-fix (Codex diag, ICF-P3): soft-prompt MLPs must compute in fp32 even
    when the whole model has been cast to bf16; gradients flow back through the
    .float() casts to the (possibly bf16) parameters.
    """
    for m in mlp:
        if isinstance(m, nn.Linear):
            x32 = F.linear(
                x32, m.weight.float(), m.bias.float() if m.bias is not None else None
            )
        else:
            x32 = m(x32)
    return x32


def _layer_norm_fp32(ln: nn.LayerNorm, x32: torch.Tensor) -> torch.Tensor:
    """Apply a LayerNorm in fp32 regardless of parameter dtype (NaN-fix companion)."""
    return F.layer_norm(
        x32, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps
    )


class ICFSoftPrompt(nn.Module):
    """Continuous soft-prompt generator: present_prob (B, K) -> soft tokens (B, n_soft, H).

    Replaces the broken discrete-text status prefix. Pipeline:
        present_prob (B, num_classes)
          -> MLP(num_classes -> hidden -> n_soft * embed_dim)   [fp32]
          -> reshape (B, n_soft, embed_dim) -> LayerNorm        [fp32]
          -> out = base_prompt + gamma * residual               [fp32 -> cast]

    base_prompt (NaN-fix, Codex diag of grad_norm=nan from step1):
        A learnable (n_soft, embed_dim) prompt initialized at normal LLaMA
        embedding scale (std=0.02). The old pure `gamma * mlp(present_prob)`
        form could emit zero/near-zero CONTINUOUS tokens (std=0.01 init, hard
        0/1 GT probs) which, prepended as VALID attention tokens, made the bf16
        FlashAttention2/RMSNorm backward produce NaN gradients. The base prompt
        guarantees injected tokens always live at normal embedding scale.

    ReZero gate (gamma, scalar):
        At gamma == 0 the residual term vanishes (output == base_prompt) AND the
        caller skips injection entirely (`is_gated_off`), so step-0 with
        gamma_init=0.0 stays strictly equivalent to the use_ebpt=False baseline
        (no sequence-length / attention perturbation).

    Zero-intrusion: produces input-layer embeddings only; never touches the
    LLaMA attention kernel, so flash_attention_2 + LoRA stay untouched.
    """

    def __init__(
        self,
        num_classes: int = 18,
        embed_dim: int = 4096,
        n_soft: int = 4,
        hidden: int = 256,
        gamma_init: float = 0.0,
    ):
        super().__init__()
        if n_soft < 1:
            raise ValueError(f"n_soft must be >= 1, got {n_soft}")
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.n_soft = n_soft
        self.mlp = nn.Sequential(
            nn.Linear(num_classes, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_soft * embed_dim),
        )
        # Small init so that, even once gamma lifts off zero, the prompt starts
        # close to the baseline and is learned gradually.
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # NaN-fix (bf16, Codex diag): normalize residual magnitude BEFORE gamma gate
        # so gamma is directly interpretable as residual RMS.
        self.out_norm = nn.LayerNorm(embed_dim)
        # NaN-fix (bf16, Codex diag): learnable base prompt at normal LLaMA embedding
        # scale (std=0.02). Output = base_prompt + gamma * residual, so injected
        # tokens are never zero/near-zero continuous vectors.
        self.base_prompt = nn.Parameter(torch.empty(n_soft, embed_dim))
        nn.init.normal_(self.base_prompt, std=0.02)
        # ReZero scalar gate. zero-init => step0 equivalence (caller skips injection).
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    @property
    def is_gated_off(self) -> bool:
        """True when gamma is exactly zero (step-0 / disabled => caller skips inject)."""
        return bool(torch.all(self.gamma == 0).item())

    def forward(self, present_prob: torch.Tensor) -> torch.Tensor:
        """present_prob: (B, num_classes) in [0,1] -> soft tokens (B, n_soft, embed_dim).

        NaN-fix: all internal compute is fp32; output is cast to the module dtype
        (== input_embedding dtype once the model is .bfloat16()) only at the end.
        """
        if present_prob.dim() != 2:
            raise ValueError(
                f"present_prob must be 2D (B, num_classes), got {tuple(present_prob.shape)}"
            )
        if present_prob.size(1) != self.num_classes:
            raise ValueError(
                f"present_prob num_classes mismatch: expected {self.num_classes}, got {present_prob.size(1)}"
            )
        # target dtype taken at forward start (project DDP/bf16 convention).
        target_dtype = self.mlp[0].weight.dtype
        x32 = present_prob.float()
        soft32 = _mlp_fp32(self.mlp, x32)                               # (B, n_soft * embed_dim)
        soft32 = soft32.view(-1, self.n_soft, self.embed_dim)           # (B, n_soft, embed_dim)
        soft32 = _layer_norm_fp32(self.out_norm, soft32)                # residual RMS ~1
        out32 = self.base_prompt.float().unsqueeze(0) + self.gamma.float() * soft32
        return out32.to(target_dtype)


# Per-class longitudinal progression states. Order is significant: it is the
# index used in ICFProgressionEmbedding lookup AND the value the dataset derives.
# 0 absent   : prior=0, cur=0
# 1 stable   : prior=1, cur=1
# 2 new      : prior=0, cur=1
# 3 resolved : prior=1, cur=0
PROGRESSION_STATES: tuple = ("absent", "stable", "new", "resolved")
NUM_PROGRESSION_STATES: int = len(PROGRESSION_STATES)


def derive_progression(
    prior_present: torch.Tensor,
    cur_present: torch.Tensor,
) -> torch.Tensor:
    """Derive per-class 4-state progression from binary prior/current presence.

    Pure tensor utility (no I/O) so it can be unit-tested directly and reused by
    both datasets. Inputs are {0,1} tensors of identical shape; output is a long
    tensor of the same shape with values in {0,1,2,3} per PROGRESSION_STATES.

    DDP/bf16-safe: builds the result with zeros_like + boolean indexed assignment
    (no torch.where, no in-place ops on autograd tensors — these are label ints).
    """
    prior_b = prior_present > 0.5
    cur_b = cur_present > 0.5
    prog = torch.zeros_like(prior_b, dtype=torch.long)                 # (… ) all absent (0)
    prog[prior_b & cur_b] = 1                                          # stable
    prog[(~prior_b) & cur_b] = 2                                       # new
    prog[prior_b & (~cur_b)] = 3                                       # resolved
    return prog


class ICFProgressionEmbedding(nn.Module):
    """Longitudinal progression conditioning: progression (B, K) {0..3} -> soft tokens.

    This is the project's core novelty: single-timepoint methods cannot condition
    on progression (they have no prior). longitudinal data does — progression states
    (new/stable/resolved/absent) carry strictly more signal than static presence
    and align with how longitudinal reports are actually written.

    Pipeline:
        progression (B, num_classes) long in {0..3}
          -> per-(class, state) Embedding lookup (B, num_classes, state_embed)
          -> flatten -> MLP(num_classes*state_embed -> hidden -> n_soft*embed_dim)
          -> reshape (B, n_soft, embed_dim)
          -> ReZero gate: out = gamma * soft_tokens

    ReZero gate (gamma, scalar, zero-init): at gamma==0 the progression term is
    all-zero, so the fused prompt collapses to the P1 pure-status soft-prompt
    (graceful, learnable lift-off). The (class, state) table is indexed as
    `class_idx * num_states + state`, giving every (class, state) pair its own
    learnable vector while keeping a single embedding table.
    """

    def __init__(
        self,
        num_classes: int = 18,
        num_states: int = NUM_PROGRESSION_STATES,
        embed_dim: int = 4096,
        n_soft: int = 4,
        state_embed: int = 32,
        hidden: int = 256,
        gamma_init: float = 0.0,
    ):
        super().__init__()
        if n_soft < 1:
            raise ValueError(f"n_soft must be >= 1, got {n_soft}")
        if num_states < 2:
            raise ValueError(f"num_states must be >= 2, got {num_states}")
        self.num_classes = num_classes
        self.num_states = num_states
        self.embed_dim = embed_dim
        self.n_soft = n_soft
        self.state_embed = state_embed

        # One vector per (class, state) pair. Index = class * num_states + state.
        self.embed = nn.Embedding(num_classes * num_states, state_embed)
        nn.init.normal_(self.embed.weight, std=0.01)
        # Constant offset so progression (B, K) maps to flat table indices.
        self.register_buffer(
            "class_offsets",
            torch.arange(num_classes).unsqueeze(0) * num_states,        # (1, num_classes)
            persistent=False,
        )

        self.mlp = nn.Sequential(
            nn.Linear(num_classes * state_embed, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_soft * embed_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # NaN-fix (bf16): residual normalized before gamma gate (as ICFSoftPrompt).
        self.out_norm = nn.LayerNorm(embed_dim)
        # No base_prompt here ON PURPOSE: progression tokens are ADDED onto the
        # status soft-prompt (which already carries a base prompt at embedding
        # scale), so the fused result can never be zero/near-zero. Keeping the
        # pure `gamma * residual` form preserves the exact gamma==0 => P1
        # collapse contract (test_step0_equivalence_gated_off).
        # ReZero scalar gate. zero-init => fused prompt == P1 pure-status at step0.
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    @property
    def is_gated_off(self) -> bool:
        """True when gamma is exactly zero (progression term contributes nothing)."""
        return bool(torch.all(self.gamma == 0).item())

    def forward(self, progression: torch.Tensor) -> torch.Tensor:
        """progression: (B, num_classes) long in {0..num_states-1} -> (B, n_soft, embed_dim)."""
        if progression.dim() != 2:
            raise ValueError(
                f"progression must be 2D (B, num_classes), got {tuple(progression.shape)}"
            )
        if progression.size(1) != self.num_classes:
            raise ValueError(
                f"progression num_classes mismatch: expected {self.num_classes}, got {progression.size(1)}"
            )
        prog = progression.long()
        if torch.any(prog < 0) or torch.any(prog >= self.num_states):
            raise ValueError(
                f"progression values must be in [0, {self.num_states}); got "
                f"min={int(prog.min())}, max={int(prog.max())}"
            )
        idx = prog + self.class_offsets.to(prog.device)                 # (B, num_classes)
        e = self.embed(idx)                                             # (B, num_classes, state_embed)
        # NaN-fix: target dtype at forward start; all internal compute in fp32.
        target_dtype = self.mlp[0].weight.dtype
        x32 = e.reshape(e.size(0), -1).float()                          # (B, num_classes*state_embed)
        soft32 = _mlp_fp32(self.mlp, x32)                               # (B, n_soft * embed_dim)
        soft32 = soft32.view(-1, self.n_soft, self.embed_dim)           # (B, n_soft, embed_dim)
        soft32 = _layer_norm_fp32(self.out_norm, soft32)                # residual RMS ~1
        out32 = self.gamma.float() * soft32
        return out32.to(target_dtype)


class ICFVisualProgressionPrompt(nn.Module):
    """Learned longitudinal progression conditioning from prior-vs-current VISUAL diff.

    Replaces label-derived ICFProgressionEmbedding (which derived a 4-state progression from
    a weak F1~0.30 classifier -> compounded noise -> the model gated it off, gamma->0).
    Here progression is read directly from per-region prior-current visual delta summaries
    (delta_token_dict_768, produced by DeltaTokenGenerator/RPD), so the conditioning is
    IDENTICAL at train and inference (no GT/predicted exposure gap) and free of noisy
    discrete labels.

    Pipeline:
        delta_regions (B, R, vis_dim)        [prior-current visual diff per region]
          -> n_soft learnable queries cross-attend over delta_regions
          -> mean-pool attended -> MLP(vis_dim -> hidden -> n_soft*embed_dim)   [fp32]
          -> reshape (B, n_soft, embed_dim) -> LayerNorm -> gamma * residual      [fp32 -> cast]
        No base_prompt (ADDED onto the status soft-prompt which already carries one),
        preserving the gamma==0 => pure-status collapse contract.

    DDP-safe: computed for the WHOLE batch (queries/attn/mlp always receive gradient),
    then masked to zero for no_prior rows via a (B,1,1) gate. Attention runs in the module
    dtype (real visual features, no near-zero degeneracy); the token-producing MLP+LayerNorm
    run in fp32 (bf16 NaN-safety, same contract as ICFSoftPrompt/ICFProgressionEmbedding).
    """

    def __init__(
        self,
        embed_dim: int = 4096,
        vis_dim: int = 768,
        n_soft: int = 4,
        hidden: int = 512,
        num_heads: int = 8,
        gamma_init: float = 0.0,
    ):
        super().__init__()
        if n_soft < 1:
            raise ValueError(f"n_soft must be >= 1, got {n_soft}")
        self.embed_dim = embed_dim
        self.vis_dim = vis_dim
        self.n_soft = n_soft
        # learnable queries that pool the region-level visual deltas
        self.query = nn.Parameter(torch.empty(n_soft, vis_dim))
        nn.init.normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(vis_dim, num_heads=num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(vis_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_soft * embed_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.out_norm = nn.LayerNorm(embed_dim)
        # ReZero scalar gate. zero-init => fused prompt == pure-status at step0.
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    @property
    def is_gated_off(self) -> bool:
        """True when gamma is exactly zero (progression term contributes nothing)."""
        return bool(torch.all(self.gamma == 0).item())

    def forward(self, delta_regions: torch.Tensor, has_prior=None) -> torch.Tensor:
        """delta_regions: (B, R, vis_dim) -> soft tokens (B, n_soft, embed_dim).

        no_prior rows are zeroed via the has_prior gate (whole-batch compute is DDP-safe).
        """
        if delta_regions.dim() != 3:
            raise ValueError(
                f"delta_regions must be 3D (B, R, vis_dim), got {tuple(delta_regions.shape)}"
            )
        if delta_regions.size(2) != self.vis_dim:
            raise ValueError(
                f"delta_regions vis_dim mismatch: expected {self.vis_dim}, got {delta_regions.size(2)}"
            )
        target_dtype = self.mlp[0].weight.dtype
        b = delta_regions.size(0)
        # attention in module dtype (real visual features; no near-zero degeneracy)
        q = self.query.to(target_dtype).unsqueeze(0).expand(b, -1, -1)   # (B, n_soft, vis_dim)
        kv = delta_regions.to(target_dtype)                              # (B, R, vis_dim)
        attn_out, _ = self.attn(q, kv, kv)                               # (B, n_soft, vis_dim)
        # token-producing path in fp32 (bf16 NaN-safety)
        pooled32 = attn_out.float().mean(dim=1)                          # (B, vis_dim)
        soft32 = _mlp_fp32(self.mlp, pooled32)                           # (B, n_soft * embed_dim)
        soft32 = soft32.view(-1, self.n_soft, self.embed_dim)            # (B, n_soft, embed_dim)
        soft32 = _layer_norm_fp32(self.out_norm, soft32)                 # residual RMS ~1
        out32 = self.gamma.float() * soft32
        if has_prior is not None:
            gate = has_prior.to(device=out32.device).reshape(-1, 1, 1).float()
            out32 = gate * out32
        return out32.to(target_dtype)
