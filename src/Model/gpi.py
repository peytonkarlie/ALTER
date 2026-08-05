import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalPriorIntegration(nn.Module):
    """
    Temporal fusion at study level: the current representation is the Query and
    the prior representation supplies Key/Value, so cross-attention folds the
    prior study into the current one.

    Samples without a prior take an identity + out_proj residual path instead.
    The two branches are merged by addition, keeping their gradient paths fully
    independent (DDP safe).
    """

    def __init__(self, dim, d_state=16, d_conv=4, num_heads=8):
        super().__init__()
        self.dim = dim
        self.temp_pos_embed = nn.Parameter(torch.randn(2, 1, dim))
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, current, prior, has_prior_mask):
        has_prior_mask = has_prior_mask.to(device=current.device, dtype=torch.bool)
        # Unify dtype: temp_pos_embed is initialized in fp32 while current/prior may be bf16.
        target_dtype = current.dtype

        has_prior_idx = has_prior_mask.nonzero(as_tuple=False).flatten()
        no_prior_idx = (~has_prior_mask).nonzero(as_tuple=False).flatten()

        no_prior_out = torch.zeros_like(current)
        has_prior_out = torch.zeros_like(current)

        if no_prior_idx.numel() > 0:
            no_prior_feat = self.out_proj(current[no_prior_idx]) + current[no_prior_idx]
            no_prior_out = no_prior_out.clone()
            no_prior_out[no_prior_idx] = self.norm(no_prior_feat)

        if has_prior_idx.numel() > 0:
            curr = current[has_prior_idx] + self.temp_pos_embed[0].to(target_dtype)  # (b', v, dim)
            pri = prior[has_prior_idx] + self.temp_pos_embed[1].to(target_dtype)     # (b', v, dim)

            # Cross-attention: current as Query, prior as Key/Value
            attn_out, _ = self.cross_attn(query=curr, key=pri, value=pri)  # (b', v, dim)

            # The gate controls how strongly the prior information is mixed in.
            gate_weight = self.gate(torch.cat([curr, attn_out], dim=-1))   # (b', v, dim)
            fused_feat = self.norm(curr + gate_weight * attn_out)          # (b', v, dim)

            has_prior_out = has_prior_out.clone()
            has_prior_out[has_prior_idx] = fused_feat

        fused = no_prior_out + has_prior_out
        return fused
