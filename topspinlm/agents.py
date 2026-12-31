"""TopspinLM agents — TopspinNano (MLP) and TopspinLM (tiny causal transformer)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .court import OBS_DIM, N_FEAT, HIST, N_ACTIONS

N_TOKENS = N_FEAT * HIST   # 17 tokens per observation (17 numbers x 1 frame)
N_BINS = 128               # each number is quantised into 128 "words"


def _ortho(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class TopspinNano(nn.Module):
    """MLP policy on the 17-dim observation vector. 71,942 params."""

    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        _ortho(self.actor, 0.01)
        _ortho(self.critic, 1.0)

    def forward(self, obs):
        h = self.body(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.d, self.h = d, n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, return_attn=False):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, T, self.h, D // self.h).transpose(1, 2)
        k = k.view(B, T, self.h, D // self.h).transpose(1, 2)
        v = v.view(B, T, self.h, D // self.h).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, D)
        out = self.proj(out)
        if return_attn:
            return out, att
        return out, None


class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, return_attn=False):
        a, att = self.attn(self.ln1(x), return_attn)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, att


class TopspinLM(nn.Module):
    """A miniature causal language model over tokenised game states. 350,406 params.

    Each of the 17 observation numbers is quantised into 128 bins -> an integer "word".
    The model reads the 17-word sequence, then a learned QUERY token answers "what move?".
    """

    def __init__(self, n_tokens=N_TOKENS, n_bins=N_BINS, d=96, n_layers=3,
                 n_heads=4, n_actions=N_ACTIONS):
        super().__init__()
        self.n_bins = n_bins
        self.embed = nn.Embedding(n_bins, d)
        self.pos = nn.Parameter(torch.zeros(n_tokens + 1, d))   # +1: query token
        nn.init.normal_(self.pos, std=0.02)
        self.query = nn.Parameter(torch.zeros(1, 1, d))         # "what should I do?" token
        nn.init.normal_(self.query, std=0.02)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.actor = nn.Linear(d, n_actions)
        self.critic = nn.Linear(d, 1)
        _ortho(self.actor, 0.01)
        _ortho(self.critic, 1.0)

    def tokenize(self, obs):
        # obs ~ roughly in [-1.5, 1.5] -> clip to [0,1] -> bins
        x = (obs.clamp(-2.0, 2.0) + 2.0) / 4.0
        return (x * (self.n_bins - 1)).long()

    def forward(self, obs, return_attn=False):
        tok = self.tokenize(obs)
        B = tok.shape[0]
        h = self.embed(tok) + self.pos[: tok.shape[1]]
        q = self.query.expand(B, 1, -1) + self.pos[tok.shape[1]:tok.shape[1] + 1]
        h = torch.cat([h, q], dim=1)          # append the query token at the end
        atts = []
        for blk in self.blocks:
            h, att = blk(h, return_attn)
            if return_attn:
                atts.append(att)
        h = self.ln_f(h)
        readout = h[:, -1]          # the query token answers: what move?
        out = (self.actor(readout), self.critic(readout).squeeze(-1))
        if return_attn:
            return out[0], out[1], atts
        return out


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def act(model, obs, deterministic=False):
    logits, v = model(obs)
    if deterministic:
        return logits.argmax(-1), None, v
    dist = Categorical(logits=logits)
    a = dist.sample()
    return a, dist.log_prob(a), v
