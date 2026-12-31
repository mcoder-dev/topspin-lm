"""Imitation warm-start: collect states from TopspinNano, distil into TopspinLM."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .court import VecCourt


@torch.no_grad()
def collect_states(teacher, n_samples=150_000, difficulty=0.0, seed=11, n_env=16):
    """Run the teacher and record what it saw + its action preferences."""
    env = VecCourt(n=n_env, difficulty=difficulty, seed=seed)
    obs = torch.as_tensor(env.obs())
    X, Lg = [], []
    for _ in range(n_samples // n_env):
        logits, _ = teacher(obs)
        a = logits.argmax(-1)
        X.append(obs.numpy().copy()); Lg.append(logits.numpy().copy())
        obs_np, r, te, tr, info = env.step(a.numpy())
        obs = torch.as_tensor(obs_np)
    return np.concatenate(X), np.concatenate(Lg)


def distill(student, X, logits, epochs=3, mb=256, lr=1e-3, log=print):
    """Supervised imitation of the teacher's action distribution (KL)."""
    X = torch.as_tensor(X); T = torch.as_tensor(logits)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0.0; nb = 0
        for i in range(0, len(X), mb):
            j = perm[i:i + mb]
            logits_s, _ = student(X[j])
            loss = F.kl_div(F.log_softmax(logits_s, -1), F.softmax(T[j], -1), reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / nb)
        log(f"  distill epoch {ep+1}/{epochs}  KL = {losses[-1]:.4f}")
    return losses
