from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def dag_edges() -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for j in range(2, 6):
        for i in range(j):
            edges.append((i, j))
    assert len(edges) == 14
    return edges


class OperatorBank(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        C = channels
        self.c3 = nn.Conv1d(C, C, kernel_size=3, padding=1, bias=True)
        self.c5 = nn.Conv1d(C, C, kernel_size=5, padding=2, bias=True)
        self.dc = nn.Conv1d(C, C, kernel_size=3, padding=2, dilation=2, bias=True)
        self.m1 = nn.Conv1d(C, C, kernel_size=1, bias=True)
        self.m2 = nn.Conv1d(C, C, kernel_size=1, bias=True)
        self.ln = nn.GroupNorm(1, C)
        self.ap = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.mp = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)

    def apply_op(self, op_id: int, x: torch.Tensor) -> torch.Tensor:
        if op_id == 0:
            return x
        if op_id == 1:
            return torch.zeros_like(x)
        if op_id == 2:
            return self.c3(x)
        if op_id == 3:
            return self.c5(x)
        if op_id == 4:
            return self.dc(x)
        if op_id == 5:
            return self.m2(F.relu(self.m1(x)))
        if op_id == 6:
            return self.ap(x)
        if op_id == 7:
            return self.ln(x)
        raise ValueError(op_id)


class SuperDAGCell(nn.Module):
    def __init__(self, in_dim: int, channels: int, window: int):
        super().__init__()
        self.C = channels
        self.window = window
        self.embed0 = nn.Conv1d(in_dim, channels, kernel_size=1, bias=True)
        self.embed1 = nn.Conv1d(in_dim, channels, kernel_size=1, bias=True)
        self.ops = OperatorBank(channels)
        self.edges = dag_edges()
        self.readout = nn.Linear(channels * 6, 1, bias=True)

    def forward(self, z: torch.Tensor, edge_logits: torch.Tensor) -> torch.Tensor:
        x = z.transpose(1, 2)
        h: list[torch.Tensor] = [torch.empty(0)] * 6
        h[0] = self.embed0(x)
        h[1] = self.embed1(x)
        e_idx = 0
        for j in range(2, 6):
            acc = torch.zeros_like(h[0])
            for i in range(j):
                w = edge_logits[:, e_idx, :]
                mixed = torch.zeros_like(h[0])
                for o in range(8):
                    mixed = mixed + w[:, o, None, None] * self.ops.apply_op(o, h[i])
                acc = acc + mixed
                e_idx += 1
            h[j] = acc
        feat = torch.cat([h[k][:, :, -1] for k in range(6)], dim=1)
        return self.readout(feat).squeeze(-1)


class NBF(nn.Module):
    def __init__(self, beta_L: float, beta_U: float):
        super().__init__()
        self.register_buffer("beta_L", torch.tensor(beta_L, dtype=torch.float32))
        self.register_buffer("beta_U", torch.tensor(beta_U, dtype=torch.float32))

    def forward(self, raw_delta: torch.Tensor, enabled: bool = True) -> torch.Tensor:
        if not enabled:
            return raw_delta
        lo = self.beta_L
        hi = self.beta_U
        span = torch.clamp(hi - lo, min=1e-6)
        return lo + torch.sigmoid(raw_delta) * span
