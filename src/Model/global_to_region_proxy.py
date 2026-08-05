import torch
import torch.nn as nn


class GlobalToRegionProxy(nn.Module):
    """
    Builds a prior proxy representation for each anatomical region from the
    shared prior-volume global tokens.

    Approach:
    - The current region tokens act as the Query (asking "what did this region
      look like in the prior study").
    - The prior global tokens act as Key/Value (the historical reference).
    - Cross-attention extracts the part of the prior study most relevant to the
      current region.
    - This avoids running a ViT forward pass per region (O(N_region) -> O(1)).

    DDP safety: the two branches are merged with zeros_like plus indexed
    assignment rather than torch.where, so the gradients of the with-prior and
    without-prior paths stay independent.
    """

    def __init__(self, dim: int = 768, heads: int = 8,
                 use_learnable_query: bool = False,
                 num_regions: int = 10, num_query_tokens: int = 32,
                 rta_mode: str = "cross_attn"):
        # rta_mode options:
        # "cross_attn"   (default) per-region cross-attention proxy
        # "global_mean"  broadcast the global-mean prior to every region
        # "off"          bypass the proxy entirely (return zeros)
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            batch_first=True,
        )
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.rta_mode = rta_mode
        # Optional: use a per-region learnable query instead of the current
        # region tokens, so the current content cannot leak into the proxy.
        self.use_learnable_query = use_learnable_query
        if self.use_learnable_query:
            self.region_queries = nn.Parameter(
                torch.randn(num_regions, num_query_tokens, dim) * 0.02
            )

    def forward(
        self,
        region_current: torch.Tensor,
        global_history: torch.Tensor,
        has_prior_mask: torch.Tensor,
        region_idx: int = None,   # region index, used to pick the learnable query
    ) -> torch.Tensor:
        """
        Args:
            region_current:  (B, N, dim)  current region Perceiver output tokens
            global_history:  (B, M, dim)  prior global Perceiver output tokens (M is typically 32)
            has_prior_mask:  (B,)         bool; True if the sample has a prior CT

        Returns:
            proxy_prior: (B, N, dim)  prior region proxy; all zeros for samples without a prior
        """
        has_prior_mask = has_prior_mask.to(device=region_current.device, dtype=torch.bool)
        target_dtype = region_current.dtype

        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()

        # Initialize to zeros so the no-prior path introduces no noise.
        proxy_out = torch.zeros_like(region_current)

        if has_prior_idx.numel() == 0:
            return proxy_out

        # Only compute over the subset that actually has a prior.
        curr_sub = region_current[has_prior_idx].to(target_dtype)   # (b', N, dim)
        hist_sub = global_history[has_prior_idx].to(target_dtype)   # (b', M, dim)

        # off mode: bypass the proxy entirely, return zeros (no temporal fusion)
        if self.rta_mode == "off":
            return proxy_out  # already zeros_like(region_current)

        # global_mean mode: broadcast the mean of the prior global tokens to every region
        if self.rta_mode == "global_mean":
            # (b', M, dim) -> (b', 1, dim) -> (b', N, dim)
            mean_prior = hist_sub.mean(dim=1, keepdim=True).expand_as(curr_sub)
            proxy_sub = self.norm(self.out_proj(mean_prior))
            proxy_out = proxy_out.clone()
            proxy_out[has_prior_idx] = proxy_sub.to(dtype=proxy_out.dtype)
            return proxy_out

        # Query selection: learnable per-region query, or the current region tokens.
        if self.use_learnable_query and region_idx is not None:
            # (N, dim) -> (b', N, dim), one independent query set per region
            q_sub = self.region_queries[region_idx].unsqueeze(0).expand(
                curr_sub.shape[0], -1, -1
            ).to(target_dtype)
        else:
            q_sub = curr_sub

        # Cross-attention: query the prior global tokens
        attn_out, _ = self.cross_attn(
            query=q_sub,
            key=hist_sub,
            value=hist_sub,
        )  # (b', N, dim)

        proxy_sub = self.norm(self.out_proj(attn_out))  # (b', N, dim)

        # DDP-safe write-back: clone() keeps the gradient paths independent.
        proxy_out = proxy_out.clone()
        proxy_out[has_prior_idx] = proxy_sub.to(dtype=proxy_out.dtype)

        return proxy_out
