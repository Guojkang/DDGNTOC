from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models.ddgntoc import DDGNTOC
from .models.sac import SACAgent
from .preprocess import PreprocessBundle, inverse_toc_norm
from .utils import state_vector


@dataclass
class TrainConfig:
    epochs: int
    window: int
    traj_lr: float
    traj_momentum: float
    sac_batch: int
    sac_updates_per_epoch: int
    sac_warmup: int
    grad_clip: float
    teacher_forcing_frac: float = 0.3


def _tau_depth(t: int, T: int) -> float:
    """
    Paper Eq.(19): τ_d = exp(i), i ∈ {1/T, 2/T, …, 1}; t is 1-based index (1 … T-1).
    """
    if T <= 1:
        return float(math.e)
    step_idx = t - 1
    n_steps = T - 1
    if step_idx >= n_steps - 1:
        i = 1.0
    else:
        i = (step_idx + 1) / float(T)
    return float(math.exp(i))


class DDGNTrainer:
    """Train DDGNTOC with SAC-generated structural weights (112-D logits per depth)."""

    def __init__(
        self,
        model: DDGNTOC,
        sac: SACAgent,
        *,
        device: torch.device,
        cfg: TrainConfig,
        bundle: PreprocessBundle,
    ):
        self.model = model.to(device)
        self.sac = sac.to(device)
        self.device = device
        self.cfg = cfg
        self.bundle = bundle
        self.opt = torch.optim.SGD(model.parameters(), lr=cfg.traj_lr, momentum=cfg.traj_momentum)

    def _edge_logits(self, z_win: torch.Tensor) -> torch.Tensor:
        s = state_vector(z_win).to(self.device)
        mu, _ = self.sac.actor(s.unsqueeze(0))
        a = mu.squeeze(0)
        return self.model.pack_logits(a.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def rollout_sac_buffer(
        self,
        logs: torch.Tensor,
        toc_norm: torch.Tensor,
        *,
        explore: bool,
        use_nbf: bool,
    ) -> list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]]:
        transitions: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = []
        T = logs.shape[0]
        y = torch.empty_like(toc_norm)
        y[0] = torch.clamp(self.model.init_y0(logs[0]), 0.0, 1.0)

        for t in range(1, T):
            start = max(0, t - self.model.window + 1)
            seg = logs[start : t + 1, :]
            pad = self.model.window - seg.shape[0]
            seg_pad = torch.nn.functional.pad(seg, (0, 0, pad, 0), value=0.0) if pad > 0 else seg
            y_prev = y[t - 1]
            z = torch.cat([seg_pad, y_prev.view(1, 1).expand(self.model.window, 1)], dim=1)
            s = state_vector(z).cpu().numpy()
            s_t = torch.tensor(s, device=self.device, dtype=torch.float32)
            if explore:
                a, _ = self.sac.actor.sample(s_t.unsqueeze(0))
                a = a.squeeze(0)
            else:
                a = self.sac.act(s_t, deterministic=True)
            le = self.model.pack_logits(a.unsqueeze(0)).squeeze(0)

            z_b = z.unsqueeze(0)
            raw_mix = torch.zeros_like(self.model.cells[0](z_b, le.unsqueeze(0)).squeeze(0))
            for sidx in range(self.model.stack_cells):
                raw_s = self.model.cells[sidx](z_b, le.unsqueeze(0)).squeeze(0)
                raw_mix = raw_mix + raw_s / float(self.model.stack_cells)
            delta = self.model.nbf(raw_mix, enabled=use_nbf)
            y[t] = torch.clamp(y[t - 1] + delta, 0.0, 1.0)

            err_sq = float((y[t] - toc_norm[t]).item() ** 2)
            r = -0.5 * err_sq * _tau_depth(t, T)

            if t < T - 1:
                start2 = max(0, (t + 1) - self.model.window + 1)
                seg2 = logs[start2 : t + 2, :]
                pad2 = self.model.window - seg2.shape[0]
                seg2_pad = torch.nn.functional.pad(seg2, (0, 0, pad2, 0), value=0.0) if pad2 > 0 else seg2
                y_prev2 = y[t]
                z2 = torch.cat([seg2_pad, y_prev2.view(1, 1).expand(self.model.window, 1)], dim=1)
                s2 = state_vector(z2).cpu().numpy()
            else:
                s2 = s

            transitions.append((s, a.detach().cpu().numpy(), r, s2, t == T - 1))

        return transitions

    def train_epoch(self, logs: torch.Tensor, toc_norm: torch.Tensor, *, epoch: int, use_nbf: bool) -> dict[str, float]:
        self.model.train()
        self.sac.actor.train()
        self.sac.q.train()

        tf = epoch < int(self.cfg.teacher_forcing_frac * max(self.cfg.epochs, 1))

        def edge_fn(_t: int, z: torch.Tensor, _y_prev: torch.Tensor):
            return self._edge_logits(z)

        y_hat, _ = self.model.forward_trajectory(
            logs,
            toc_norm if tf else None,
            edge_fn,
            use_nbf=use_nbf,
            teacher_forcing_first=tf,
        )
        loss = torch.mean((y_hat - toc_norm) ** 2)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.opt.step()

        sac_stats: dict[str, float] = {}
        if self.cfg.sac_updates_per_epoch > 0:
            with torch.no_grad():
                tr = self.rollout_sac_buffer(logs, toc_norm, explore=True, use_nbf=use_nbf)
                for item in tr:
                    self.sac.push(*item)
            if len(self.sac.buffer) >= self.cfg.sac_warmup:
                for _ in range(self.cfg.sac_updates_per_epoch):
                    sac_stats = self.sac.update(self.cfg.sac_batch, self.device)
        return {"loss": float(loss.detach().cpu()), **sac_stats}

    @torch.no_grad()
    def predict_well(
        self,
        logs: torch.Tensor,
        *,
        use_nbf: bool,
        deterministic_policy: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        self.sac.actor.eval()
        T = logs.shape[0]
        y = torch.empty(T, device=self.device, dtype=torch.float32)
        y[0] = torch.clamp(self.model.init_y0(logs[0]), 0.0, 1.0)
        alphas: list[np.ndarray] = []

        for t in range(1, T):
            start = max(0, t - self.model.window + 1)
            seg = logs[start : t + 1, :]
            pad = self.model.window - seg.shape[0]
            seg_pad = torch.nn.functional.pad(seg, (0, 0, pad, 0), value=0.0) if pad > 0 else seg
            y_prev = y[t - 1]
            z = torch.cat([seg_pad, y_prev.view(1, 1).expand(self.model.window, 1)], dim=1)
            s = state_vector(z).to(self.device)
            if deterministic_policy:
                a = self.sac.act(s, deterministic=True)
            else:
                a, _ = self.sac.actor.sample(s.unsqueeze(0))
                a = a.squeeze(0)
            le = self.model.pack_logits(a.unsqueeze(0)).squeeze(0)
            alphas.append(le.detach().cpu().numpy())
            z_b = z.unsqueeze(0)
            raw_mix = torch.zeros_like(self.model.cells[0](z_b, le.unsqueeze(0)).squeeze(0))
            for sidx in range(self.model.stack_cells):
                raw_s = self.model.cells[sidx](z_b, le.unsqueeze(0)).squeeze(0)
                raw_mix = raw_mix + raw_s / float(self.model.stack_cells)
            delta = self.model.nbf(raw_mix, enabled=use_nbf)
            y[t] = torch.clamp(y[t - 1] + delta, 0.0, 1.0)

        y_np = y.detach().cpu().numpy()
        raw_pred = inverse_toc_norm(y_np, self.bundle)
        alpha_mat = np.stack(alphas, axis=0) if alphas else np.zeros((0, 14, 8), dtype=np.float32)
        return raw_pred, alpha_mat


def train_ddgn(
    logs_a: np.ndarray,
    toc_norm_a: np.ndarray,
    bundle: PreprocessBundle,
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    *,
    use_nbf: bool = True,
) -> DDGNTrainer:
    mcfg = cfg["model"]
    tcfg = cfg["train"]
    window = int(mcfg["window"])
    channels = int(mcfg["channels"])
    stack = int(mcfg.get("stack_cells", 8))
    model = DDGNTOC(
        window=window,
        channels=channels,
        beta_L=bundle.beta_L,
        beta_U=bundle.beta_U,
        stack_cells=stack,
    ).to(device)
    state_dim = window * 8
    sac = SACAgent(
        state_dim,
        112,
        hidden=int(mcfg.get("sac_hidden", 256)),
        gamma=float(tcfg.get("sac_gamma", 0.99)),
        tau=float(tcfg.get("sac_tau", 0.01)),
        lr=float(tcfg.get("sac_lr", 1e-3)),
        buffer_size=int(tcfg.get("sac_buffer", 200_000)),
        target_entropy=float(tcfg.get("target_entropy", -5.0)),
    ).to(device)

    train_cfg = TrainConfig(
        epochs=int(tcfg.get("epochs", 120)),
        window=window,
        traj_lr=float(tcfg.get("traj_lr", 3e-4)),
        traj_momentum=float(tcfg.get("traj_momentum", 0.9)),
        sac_batch=int(tcfg.get("sac_batch", 256)),
        sac_updates_per_epoch=int(tcfg.get("sac_updates_per_epoch", 200)),
        sac_warmup=int(tcfg.get("sac_warmup_random", 5000)),
        grad_clip=float(tcfg.get("grad_clip", 5.0)),
        teacher_forcing_frac=float(tcfg.get("teacher_forcing_frac", 0.3)),
    )

    trainer = DDGNTrainer(model, sac, device=device, cfg=train_cfg, bundle=bundle)
    logs_t = torch.tensor(logs_a, device=device, dtype=torch.float32)
    toc_t = torch.tensor(toc_norm_a, device=device, dtype=torch.float32)
    hist = []
    for ep in range(train_cfg.epochs):
        stats = trainer.train_epoch(logs_t, toc_t, epoch=ep, use_nbf=use_nbf)
        stats["epoch"] = ep
        hist.append(stats)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "sac_actor": sac.actor.state_dict(),
            "sac_q": sac.q.state_dict(),
            "use_nbf": use_nbf,
        },
        out_dir / "checkpoint_ddgn.pt",
    )
    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    return trainer
