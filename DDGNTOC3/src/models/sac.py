from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(sizes: list[int], act=nn.ReLU, output_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or output_act:
            layers.append(act())
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp([state_dim, hidden, hidden], act=nn.ReLU, output_act=True)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.act_dim = act_dim

    def forward(self, state: torch.Tensor):
        h = self.net(state)
        mu = torch.nan_to_num(self.mu(h), nan=0.0, posinf=0.0, neginf=0.0)
        log_std = torch.clamp(self.log_std(h), -20, 2)
        return mu, log_std

    def sample(self, state: torch.Tensor):
        mu, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample()
        logp = normal.log_prob(x_t).sum(-1, keepdim=True)
        return x_t, logp


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = mlp([state_dim + act_dim, hidden, hidden, 1], act=nn.ReLU, output_act=False)
        self.q2 = mlp([state_dim + act_dim, hidden, hidden, 1], act=nn.ReLU, output_act=False)

    def forward(self, s: torch.Tensor, a: torch.Tensor):
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def qmin(self, s: torch.Tensor, a: torch.Tensor):
        q1, q2 = self.forward(s, a)
        return torch.min(q1, q2)


class SACAgent(nn.Module):
    """SAC for 112-dim structural logits (pre-softmax); DDGNTOC.pack_logits applies softmax per edge."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        *,
        hidden: int = 256,
        gamma: float = 0.99,
        tau: float = 0.01,
        lr: float = 1e-3,
        buffer_size: int = 200_000,
        target_entropy: float | None = None,
    ):
        super().__init__()
        self.gamma = gamma
        self.tau = tau
        self.act_dim = act_dim
        self.target_entropy = target_entropy if target_entropy is not None else -float(act_dim)

        self.actor = GaussianActor(state_dim, act_dim, hidden)
        self.q = QNetwork(state_dim, act_dim, hidden)
        self.q_targ = QNetwork(state_dim, act_dim, hidden)
        self.q_targ.load_state_dict(self.q.state_dict())

        self.log_alpha = nn.Parameter(torch.zeros(1))

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer: deque[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = deque(maxlen=buffer_size)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if state.dim() == 1:
            state = state.unsqueeze(0)
        mu, log_std = self.actor(state)
        if deterministic:
            return mu.squeeze(0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        return dist.rsample().squeeze(0)

    def push(self, s, a, r, s2, done: bool):
        self.buffer.append(
            (
                np.asarray(s, dtype=np.float32),
                np.asarray(a, dtype=np.float32),
                float(r),
                np.asarray(s2, dtype=np.float32),
                bool(done),
            )
        )

    def update(self, batch_size: int, device: torch.device):
        if len(self.buffer) < batch_size:
            return {}
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        s = torch.tensor(np.stack([b[0] for b in batch]), device=device, dtype=torch.float32)
        a = torch.tensor(np.stack([b[1] for b in batch]), device=device, dtype=torch.float32)
        r = torch.tensor([b[2] for b in batch], device=device, dtype=torch.float32)
        s2 = torch.tensor(np.stack([b[3] for b in batch]), device=device, dtype=torch.float32)
        d = torch.tensor([b[4] for b in batch], device=device, dtype=torch.float32)

        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            q_t = self.q_targ.qmin(s2, a2) - self.alpha * logp2.squeeze(-1)
            target = r + (1.0 - d) * self.gamma * q_t

        q1, q2 = self.q(s, a)
        loss_q = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.q_opt.zero_grad()
        loss_q.backward()
        self.q_opt.step()

        a_pi, logp = self.actor.sample(s)
        q_pi = self.q.qmin(s, a_pi) - self.alpha.detach() * logp.squeeze(-1)
        loss_pi = (-q_pi).mean()
        self.actor_opt.zero_grad()
        loss_pi.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.squeeze(-1) + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_targ.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        return {
            "loss_q": float(loss_q.detach().cpu()),
            "loss_pi": float(loss_pi.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }
