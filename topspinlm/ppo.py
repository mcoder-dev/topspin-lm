"""Evaluation and PPO training for Topspin Court agents."""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .court import VecCourt, OBS_DIM


@torch.no_grad()
def evaluate(model, difficulty=0.0, n_ep=128, n_env=32, seed=777):
    """Greedy evaluation on a held-out serve set (different seed from training)."""
    env = VecCourt(n=n_env, difficulty=difficulty, seed=seed)
    obs = torch.as_tensor(env.obs())
    eps = []
    while len(eps) < n_ep:
        logits, _ = model(obs)
        a = logits.argmax(-1)
        obs_np, r, te, tr, info = env.step(a.numpy())
        obs = torch.as_tensor(obs_np)
        if info["episode"]:
            eps += info["episode"][1]
    eps = eps[:n_ep]
    return {"valid": float(np.mean([e["valid"] for e in eps])),
            "hit": float(np.mean([e["hit"] for e in eps])),
            "ret": float(np.mean([e["ret"] for e in eps]))}


def train_ppo(model, total_steps, difficulty=0.0, seed=0,
              n_env=16, n_steps=128,
              lr=1e-3, epochs=4, mb=256,
              gamma=0.99, lam=0.95, clip=0.2, ent=0.01, vf=0.5,
              eval_every=25, eval_episodes=128, log=print):
    """PPO trainer. Returns history = [dict(step, valid, hit, ret), ...]."""
    env = VecCourt(n=n_env, difficulty=difficulty, seed=seed)
    obs = torch.as_tensor(env.obs())
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    n_updates = max(1, total_steps // (n_env * n_steps))
    B = dict(obs=torch.zeros(n_steps, n_env, OBS_DIM),
             act=torch.zeros(n_steps, n_env, dtype=torch.long),
             logp=torch.zeros(n_steps, n_env),
             rew=torch.zeros(n_steps, n_env),
             done=torch.zeros(n_steps, n_env),
             val=torch.zeros(n_steps, n_env))
    history, ep_win = [], deque(maxlen=200)
    t0 = time.time()

    for upd in range(1, n_updates + 1):
        for g in opt.param_groups:                       # linear LR anneal
            g["lr"] = lr * max(0.0, 1.0 - (upd - 1) / n_updates)

        # ---------- rollout
        for t in range(n_steps):
            with torch.no_grad():
                logits, value = model(obs)
            dist = Categorical(logits=logits)
            a = dist.sample()
            B["obs"][t], B["act"][t] = obs, a
            B["logp"][t], B["val"][t] = dist.log_prob(a), value
            obs_np, rew, term, trunc, info = env.step(a.numpy())
            B["rew"][t] = torch.as_tensor(rew)
            B["done"][t] = torch.as_tensor(term)          # bootstrap only on real terminals
            if info["episode"]:
                ep_win += info["episode"][1]
            obs = torch.as_tensor(obs_np)

        # ---------- GAE
        adv = torch.zeros(n_steps, n_env)
        last = torch.zeros(n_env)
        with torch.no_grad():
            _, v_next = model(obs)
        for t in reversed(range(n_steps)):
            nnt = 1.0 - B["done"][t]
            nv = v_next if t == n_steps - 1 else B["val"][t + 1]
            delta = B["rew"][t] + gamma * nv * nnt - B["val"][t]
            last = delta + gamma * lam * nnt * last
            adv[t] = last
        ret = adv + B["val"]

        # ---------- PPO update
        b_obs, b_act, b_logp = B["obs"].reshape(-1, OBS_DIM), B["act"].reshape(-1), B["logp"].reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        n = b_obs.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                j = perm[i:i + mb]
                logits, v = model(b_obs[j])
                d = Categorical(logits=logits)
                ratio = (d.log_prob(b_act[j]) - b_logp[j]).exp()
                pg = -torch.min(ratio * b_adv[j],
                                torch.clamp(ratio, 1 - clip, 1 + clip) * b_adv[j]).mean()
                loss = pg + vf * ((v - b_ret[j]) ** 2).mean() - ent * d.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        # ---------- eval + log
        if upd % eval_every == 0 or upd == n_updates:
            ev = evaluate(model, difficulty=difficulty, n_ep=eval_episodes)
            history.append(dict(step=upd * n_env * n_steps, **ev))
            wv = float(np.mean([e["valid"] for e in ep_win])) if ep_win else 0.0
            log(f"step {upd*n_env*n_steps:>9,} | window {wv:5.1%} | "
                f"EVAL valid {ev['valid']:5.1%}  hit {ev['hit']:5.1%} | "
                f"{upd*n_env*n_steps/(time.time()-t0):5.0f} sps")
    return history
