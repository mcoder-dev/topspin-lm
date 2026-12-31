"""Figures: learning curve, spin-coloured trajectory, attention map, contact sheet."""
from __future__ import annotations

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from .court import VecCourt, X_RACKET

TOK_NAMES = ["bx", "by", "bz", "vx", "vy", "vz", "wx", "wy", "wz",
             "ry", "rz", "rvy", "rvz", "bounce", "dy", "dz", "tc", "QUERY"]


def plot_learning_curve(history_nano, history_lm, path, title="Learning curve — TopspinLM",
                        labels=None):
    labels = labels or ("TopspinNano", "TopspinLM  (distill -> PPO)")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for name, hist, c in [(labels[0], history_nano, "tab:blue"),
                          (labels[1], history_lm, "tab:red")]:
        if hist:
            ax.plot([h["step"] for h in hist], [100 * h["valid"] for h in hist],
                    marker="o", ms=3, lw=1.8, color=c, label=name)
    ax.set_xlabel("environment steps"); ax.set_ylabel("return rate on held-out serves (%)")
    ax.set_title(title); ax.grid(alpha=.3); ax.legend(); ax.set_ylim(-2, 100)
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return path


@torch.no_grad()
def rollout_trace(model, seed=4242, max_steps=400):
    env = VecCourt(n=1, difficulty=0.0, seed=seed)
    obs = torch.as_tensor(env.obs())
    tr = dict(x=[], y=[], z=[], wy=[], ry=[], rz=[], hit=[])
    for t in range(max_steps):
        tr["x"].append(float(env.x[0])); tr["y"].append(float(env.y[0]))
        tr["z"].append(float(env.z[0])); tr["wy"].append(float(env.wy[0]))
        tr["ry"].append(float(env.ry[0])); tr["rz"].append(float(env.rz[0]))
        a = model(obs)[0].argmax(-1)
        obs_np, r, te, trc, info = env.step(a.numpy())
        tr["hit"].append(bool(info["ev"]["hit"][0]))
        obs = torch.as_tensor(obs_np)
        if te[0]:
            break
    return tr


def plot_trajectory(tr, path):
    x, y, z, wy = np.array(tr["x"]), np.array(tr["y"]), np.array(tr["z"]), np.array(tr["wy"])
    hits = np.where(np.array(tr["hit"]))[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    ax = axes[0]
    ax.add_patch(plt.Rectangle((0, -0.7625), 2.74, 1.525, fill=False, ec="k", lw=1.5))
    ax.plot([1.37, 1.37], [-0.7625, 0.7625], "k--", lw=1)
    sc = ax.scatter(x, y, c=wy, cmap="coolwarm", s=14, zorder=3)
    ax.scatter([X_RACKET] * len(hits), np.array(tr["ry"])[hits], marker="*", s=140,
               color="red", zorder=5, label="hits")
    ax.set_xlim(-0.05, 3.0); ax.set_ylim(-0.9, 0.9)
    ax.set_xlabel("x — along the table (m)"); ax.set_ylabel("y — across (m)")
    ax.set_title("Top view — the ball goes side to side"); ax.legend(loc="lower left")
    plt.colorbar(sc, ax=ax, label="spin wy (rad/s)")

    ax = axes[1]
    ax.plot([0, 2.74], [0, 0], "k-", lw=2)
    ax.plot([1.37, 1.37], [0, 0.1525], "k-", lw=3)
    ax.plot([0, 2.74], [-0.76, -0.76], color="grey", lw=1)
    sc2 = ax.scatter(x, z, c=wy, cmap="coolwarm", s=14)
    ax.set_xlim(-0.05, 3.0); ax.set_ylim(-0.8, 1.0)
    ax.set_xlabel("x — along the table (m)"); ax.set_ylabel("z — height (m)")
    ax.set_title("Side view — arcs, bounces, the net")
    plt.colorbar(sc2, ax=ax, label="spin wy (rad/s)")
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return path


@torch.no_grad()
def attention_probe(model, seed=9100):
    env = VecCourt(n=1, difficulty=0.0, seed=seed)
    obs = torch.as_tensor(env.obs()); chosen = obs.clone()
    for t in range(600):
        if env.x[0] > 2.55 and env.vx[0] > 0:      # ball about to reach the racket plane
            chosen = obs.clone(); break
        a = model(obs)[0].argmax(-1)
        obs_np, r, te, tr, info = env.step(a.numpy())
        obs = torch.as_tensor(obs_np)
        if te[0]:
            break
    logits, v, atts = model(chosen, return_attn=True)
    att = atts[-1][0].mean(0)[-1]                  # last layer, mean over heads, query row
    return att.cpu().numpy()


def plot_attention(att, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(range(len(TOK_NAMES)), att, color=["tab:red" if i == len(TOK_NAMES) - 1 else "tab:blue"
                                              for i in range(len(TOK_NAMES))])
    ax.set_xticks(range(len(TOK_NAMES))); ax.set_xticklabels(TOK_NAMES, rotation=45, ha="right")
    ax.set_ylabel("attention weight")
    ax.set_title("TopspinLM — the QUERY token's attention over the 17 state tokens")
    plt.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return path


def contact_sheet(frames, path, n=8):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    tiles = [np.asarray(Image.fromarray(frames[i]).resize((320, 180))) for i in idx]
    cols = 4
    rows = int(np.ceil(n / cols))
    sheet = np.zeros((180 * rows, 320 * cols, 3), dtype=np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * 180:(r + 1) * 180, c * 320:(c + 1) * 320] = t
    Image.fromarray(sheet).save(path)
    return path
