from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ddgntoc_core import NBF, OperatorBank, SuperDAGCell, dag_edges


class DDGNTOC(nn.Module):
    """
    Depthwise trajectory in normalized TOC space:
    y_hat[t] = y_hat[t-1] + NBF(f_DAG(z_t; a_t)), with SAC producing structural logits a_t.
    """

    def __init__(
        self,
        *,
        window: int,
        channels: int,
        beta_L: float,
        beta_U: float,
        stack_cells: int = 8,
    ):
        super().__init__()
        self.window = window
        self.stack_cells = stack_cells
        self.in_dim = 8
        self.cells = nn.ModuleList(
            [SuperDAGCell(self.in_dim, channels, window) for _ in range(stack_cells)]
        )
        self.n_edges = 14
        self.n_ops = 8
        self.nbf = NBF(beta_L, beta_U)
        self.y0_head = nn.Sequential(
            nn.Linear(7, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def init_y0(self, logs_mm_first: torch.Tensor) -> torch.Tensor:
        return self.y0_head(logs_mm_first).squeeze(-1)

    def pack_logits(self, a_flat: torch.Tensor) -> torch.Tensor:
        b = a_flat.shape[0]
        x = a_flat.view(b, self.n_edges, self.n_ops)
        return torch.softmax(x, dim=-1)

    def forward_trajectory(
        self,
        logs_mm: torch.Tensor,
        toc_norm_target: torch.Tensor | None,
        edge_logits_fn,
        *,
        use_nbf: bool = True,
        teacher_forcing_first: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        T = logs_mm.shape[0]
        device = logs_mm.device
        dtype = logs_mm.dtype
        y = torch.empty(T, device=device, dtype=dtype)
        if teacher_forcing_first and toc_norm_target is not None:
            y0 = toc_norm_target[0]
        else:
            y0 = self.init_y0(logs_mm[0])
        y[0] = torch.clamp(y0, 0.0, 1.0)
        incs: list[torch.Tensor] = []

        for t in range(1, T):
            start = max(0, t - self.window + 1)
            seg = logs_mm[start : t + 1, :]
            Ls = seg.shape[0]
            pad = self.window - Ls
            if pad > 0:
                seg_pad = F.pad(seg, (0, 0, pad, 0), value=0.0)
            else:
                seg_pad = seg
            y_prev = y[t - 1]
            y_col = y_prev.view(1, 1).expand(self.window, 1)
            z = torch.cat([seg_pad, y_col], dim=1)
            z_b = z.unsqueeze(0)

            le = edge_logits_fn(t, z, y_prev)
            le_b = le.unsqueeze(0) if le.dim() == 2 else le

            raw_s0 = self.cells[0](z_b, le_b).squeeze(0)
            raw_mix = torch.zeros_like(raw_s0)
            for s in range(self.stack_cells):
                raw_s = self.cells[s](z_b, le_b).squeeze(0)
                raw_mix = raw_mix + raw_s / float(self.stack_cells)

            delta = self.nbf(raw_mix, enabled=use_nbf)
            incs.append(delta)
            y[t] = torch.clamp(y[t - 1] + delta, 0.0, 1.0)
        return y, incs


__all__ = ["DDGNTOC", "NBF", "OperatorBank", "SuperDAGCell", "dag_edges"]
