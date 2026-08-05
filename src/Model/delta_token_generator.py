import torch
import torch.nn as nn


class DeltaTokenGenerator(nn.Module):
    """Produces a region-level change summary token.

    Self-attention over the difference (current_tokens - proxy_prior) compresses
    it into a single token that the language model reads directly, so the change
    description is grounded in explicit interval evidence. Samples without a
    prior get all zeros (DDP safe).

    forward returns a tuple (delta_token, delta_summary):
      - delta_token:   (B, 1, dim) - raw output; change_fc projects it to the
                       language model width before it fills the delta slot of
                       region_embeddings
      - delta_summary: (B, dim)    - the same tensor squeezed, for downstream
                       modules that consume the summary directly
    Both hold identical content and differ only in shape.
    """

    def __init__(self, dim: int = 768, pool_mode: str = "max"):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.scale = dim ** -0.5
        # pool_mode: "max" (default, original) or "mean" (ablation variant)
        assert pool_mode in ("max", "mean"), f"pool_mode must be 'max' or 'mean', got {pool_mode!r}"
        self.pool_mode = pool_mode

    def forward(
        self,
        current_tokens: torch.Tensor,
        proxy_prior: torch.Tensor,
        has_prior_mask: torch.Tensor,
    ):
        """
        Args:
            current_tokens: (B, N, dim) - region tokens after _fuse_region_history
            proxy_prior:    (B, N, dim) - prior proxy produced by GlobalToRegionProxy
            has_prior_mask: (B,) bool
        Returns:
            tuple (delta_token, delta_summary):
                delta_token:   (B, 1, dim) - difference summary if a prior exists, else zeros
                delta_summary: (B, dim)    - the same content viewed as (B, dim)
        """
        B, N, dim = current_tokens.shape
        target_dtype = current_tokens.dtype

        delta_token = torch.zeros(B, 1, dim, device=current_tokens.device, dtype=target_dtype)

        if has_prior_mask is None or not has_prior_mask.any():
            return delta_token, delta_token.squeeze(1)

        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()

        # Compute internally in float32 to avoid bf16 precision loss.
        curr = current_tokens[has_prior_idx].float()
        prior = proxy_prior[has_prior_idx].float()
        diff = curr - prior  # (b', N, dim)

        q = self.q_proj(diff)
        k = self.k_proj(diff)
        v = self.v_proj(diff)

        attn_w = torch.softmax(
            torch.bmm(q, k.transpose(-2, -1)) * self.scale, dim=-1
        )  # (b', N, N)
        delta_summary_attn = (attn_w @ v)
        if self.pool_mode == "max":
            delta_summary_attn = delta_summary_attn.max(dim=1, keepdim=True)[0]  # (b', 1, dim)
        else:  # mean
            delta_summary_attn = delta_summary_attn.mean(dim=1, keepdim=True)   # (b', 1, dim)
        out = self.norm(self.out_proj(delta_summary_attn))  # (b', 1, dim)

        delta_token_out = delta_token.clone()
        delta_token_out[has_prior_idx] = out.to(dtype=target_dtype)
        return delta_token_out, delta_token_out.squeeze(1)
