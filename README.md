<!-- LOGO -->
<h1>
<p align="center">
  <img src="/assets/topspinlm.png" alt="TopspinLM logo" width="256">
  <br>TopspinLM
</p>
</h1>

A tiny model learns to play table tennis.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mcoder-dev/topspin-lm/blob/main/notebooks/TopspinLM_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![params < 10M](https://img.shields.io/badge/params-350%2C406%20(max)-blue)

**Can a sub-10M-parameter model learn to play 3-D table tennis — from scratch, on a CPU, in one Colab notebook?**

![random → TopspinNano → TopspinLM](results/progress.gif)

*Zero to hero: a random paddle (0% returns) → **TopspinNano** (MLP, PPO) → **TopspinLM** (a tiny transformer, distilled from Nano and polished with PPO).*

---

## The result

| Brain | What it is | Params | Training | Return rate | Touched ball |
|---|---|---:|---|---:|---:|
| 🎲 random paddle | — | 0 | — | 0.0% | 2.5% |
| **TopspinNano** | MLP `17 → 256 → 256 → 5 + V` | **71,942** | PPO, 1.2M env steps | **89.8%** | 100% |
| **TopspinLM** ⭐ | 3-layer causal transformer, `d=96`, 4 heads + QUERY token | **350,406** | distil 150k states → PPO 400k steps | **88.7%** | 98.0% |

*Return rate = share of **held-out** serves legally returned to the opponent's half (256 serves, greedy policy).*

The whole model is **3.5%** of the 10M-parameter budget. Everything runs on CPU in ~20–30 minutes; `QUICK = True` gives a ~3-minute pipeline test.

### 🎮 Play it right now — [`play.html`](play.html)

Open **`play.html`** in any browser (it is fully self-contained, ~2.2 MB, no server, no internet). Both trained models are embedded in the file and run in pure JavaScript.

| Mode | Who controls your racket | What happens |
|---|---|---|
| 🎮 **You play** | you — move the mouse over the court; the racket follows, faster flicks add spin | the ball is served to you, you return it to any part of the far side, and the far-side bot tries to hit it back |
| 🧠 **TopspinLM plays** | TopspinLM (350,406 params, runs token-by-token in JS) | watch the transformer read its 17 tokens and return serve after serve |
| ⚡ **TopspinNano plays** | TopspinNano (71,942 params, a tiny MLP in JS) | the simpler MLP does the same |

The page shows score, current rally, best rally and **serves returned** (e.g. `23/24 (96%)`), so the model's real return rate is visible live. The physics is a line-by-line JS port of Topspin Court (gravity, drag, Magnus, friction bounces, net, floor), and the far-side bot returns **fresh serve-like balls** so every rally ball stays in the distribution the models were trained on.

To rebuild it after changing the template or weights: `python tools/build_play_html.py` (embeds `results/topspinnano.pt` and `results/topspinlm.pt` as base64 float32).

---

## What is Topspin Court?

Topspin Court is our own ~250-line **numpy** table-tennis simulator. It is a *2-D-of-3-D* arcade court, not a robotics-grade physics engine — but the ball really flies, bounces, spins and falls off the table:

| Thing | Value |
|---|---|
| Table | 2.74 m × 1.525 m, 0.76 m off the floor (ITTF numbers) |
| Net | at the middle, 15.25 cm high |
| Ball | 40 mm, 2.7 g |
| Forces | gravity, quadratic air drag, **Magnus force from spin** |
| Bounces | restitution 0.88 + friction (spin ↔ speed exchange) |
| Racket | a disc you move **left / right / up / down** at a fixed plane behind the baseline |
| Serve | launched from the far side; every serve is **physics-validated** (must bounce once on our half and reach our racket) |

**Actions (5):** `stay · left · right · up · down` (racket speed 2.6 m/s).

**Observation (17 numbers):** ball position, velocity and spin · racket position and velocity · bounce count · three "coach" features (`Δy`, `Δz` = predicted intercept − racket, and time-to-arrival). The physics is fully deterministic; the coach features are just cheap ballistics, and they are why learning is fast.

**Rewards (per point):**

| Event | Reward |
|---|---:|
| Return lands legally on the opponent's half | **+1.0** (+0.2 if deep) |
| Touch the ball | +0.15 |
| Net / out after your hit | −0.25 |
| Miss the ball | −1.0 |
| Every step | −0.001 |

A racket moving **up** at contact imparts topspin (the ball dips), **down** gives backspin (it floats), sideways gives sidespin.

---

## The two brains

### TopspinNano — 71,942 params
A plain MLP (`17 → 256 → 256 → 256`) with an actor head and a critic head. Trained from scratch with PPO.

### TopspinLM — 350,406 params
A miniature **causal language model**:

1. Each of the 17 state numbers is clipped and **quantised into 128 "words"** → one game state is a **sentence of 17 tokens**.
2. A 3-layer, 4-head causal transformer reads the sentence.
3. A learned **QUERY token** is appended at the end; its output embedding is read by the actor/critic heads to answer *"what should I do?"*.

That is the whole "language model plays table tennis" idea: next-token prediction, where the next token is a stroke.

**Why distillation?** A transformer trained with pure RL crawls at first (we measured ~8% touches after 250k steps). So we use a coach:

```
TopspinNano (PPO, 1.2M steps) ──► record 150k states + action logits
                                      │
                                      ▼  KL distillation (3 epochs)
                                 TopspinLM  (~58% returns)
                                      │
                                      ▼  PPO fine-tune (400k steps, lr 3e-4)
                                 TopspinLM  (88.7% returns)
```

*Watch first, play second.*

---

## What you get

| Artifact | What it shows |
|---|---|
| `results/learning_curve.png` | return rate vs. environment steps — Nano and LM |
| `results/video_random.mp4` · `video_nano.mp4` · `video_lm.mp4` | 60 fps clips of each player |
| `results/progress.gif` | the zero-to-hero montage |
| `results/trajectory.png` | one point in top view + side view, coloured by spin |
| `results/attention.png` | what the QUERY token attends to before it swings |
| `results/contact_sheet.png` | 8 frames from the LM video |
| `results/results.md` · `results/topspinlm_results.zip` | final table + everything zipped |
| `results/topspinnano.pt` · `topspinlm.pt` | trained weights |
| `play.html` | the interactive browser game (weights embedded, pure JS) |

![Learning curve](results/learning_curve.png)
![Trajectory](results/trajectory.png)

---

## Run it

### Option A — one click (recommended)
Open [`notebooks/TopspinLM_Colab.ipynb`](notebooks/TopspinLM_Colab.ipynb) in Google Colab and *Run all*. No GPU needed. Set `USE_DRIVE = True` to keep outputs in your Drive.

### Option B — local

```bash
git clone https://github.com/mcoder-dev/topspin-lm
cd topspin-lm
pip install -e ".[dev]"
pytest                              # 11 tests: physics, serves, parameter budget, attention
```

The notebook is the canonical end-to-end run. The same pieces are importable as a package:

```python
import torch
from topspinlm import TopspinNano, TopspinLM, VecCourt

nano = TopspinNano()
nano.load_state_dict(torch.load("results/topspinnano.pt", map_location="cpu"))
nano.eval()

env = VecCourt(n=1, difficulty=0.0, seed=123)
obs = torch.as_tensor(env.obs())
for _ in range(300):
    action = nano(obs)[0].argmax(-1)
    obs, reward, done, _, info = env.step(action.numpy())
    if done[0]:
        print("episode:", info["episode"][1])
        break
```

---

## Repo map

```
topspin-lm/
├── README.md
├── LICENSE                      MIT
├── play.html                    self-contained browser demo (models embedded, pure JS)
├── pyproject.toml
├── topspinlm/
│   ├── court.py                 Topspin Court simulator (numpy)
│   ├── render.py                640×360 perspective renderer (PIL)
│   ├── agents.py                TopspinNano + TopspinLM
│   ├── ppo.py                   evaluate() + train_ppo()
│   ├── distill.py               collect_states() + distill()
│   ├── plots.py                 learning curve, trajectory, attention, contact sheet
│   └── report.py                results.md + zip
├── notebooks/
│   └── TopspinLM_Colab.ipynb    the full pipeline, one click
├── tools/
│   ├── build_play_html.py       rebuilds play.html from the template + weights
│   └── play_template.html       HTML/CSS/JS of the browser demo (physics + JS inference)
├── results/                     videos, gif, figures, results.md, weights
├── docs/PLAN.md                 the original plan / design notes
└── tests/
    ├── test_court.py            bounce, spin, serves, episodes
    └── test_models.py           shapes, budget, attention mask
```

---

## Roadmap

| Version | Ship | Status |
|---|---|---|
| v0.1 | simulator + renderer + Nano + PPO, ~90% on held-out serves | ✅ |
| v0.2 | TopspinLM (distill + PPO), attention map | ✅ |
| v0.3 | public repo + README with GIF, "Open in Colab" works | ✅ |
| v0.4 | interactive `play.html` browser demo (model vs bot, pure JS) | ✅ |
| v1.0 | harder serves (`difficulty 0.5 → 1.0`), rally-trained policy | 🔜 |

**v1.0 ideas:** train a curriculum 0.0 → 0.5 → 1.0 (heavier spin, faster serves), train the policy inside the rally loop against the returning bot so rallies last 10+ shots, and add a small spin-conditioned policy for serve placement.

---

## Honest limits

- This is an **arcade simulation**, not a robot and not a physics benchmark: no aerodynamics calibration, no racket surface model, no body.
- The task is **serve return**, not a full rally: in training each point ends when our return lands (or doesn't). The browser demo adds a far-side bot that returns serve-like balls, so rallies of several shots happen there, but the model was not trained for multi-shot rallies — expect long rallies to end on model errors.
- `play.html` uses the validated checkpoints (`results/topspinnano.pt`, `results/topspinlm.pt`); its JS port of the physics and both networks was checked against the PyTorch outputs (max logit difference `< 4e-6`, identical actions).
- The "coach" features (`Δy`, `Δz`, `tc`) are a hand-engineered ballistics prior. Without them learning is much slower, with them the 17-number state is enough to reach ~90%.
- Return rates are measured on the same distribution of gentle serves (`difficulty=0.0`); they are not comparable across difficulties.

---

## Sources & inspirations

- DeepMind robot table tennis (2024): <https://deepmind.google/research/publications/107741/> · arXiv:2408.03906
- PACE — humanoid RL table tennis, ICRA 2026: <https://github.com/purdue-tracelab/PACE-ICRA2026>
- Isaac Lab UR10 table tennis: <https://github.com/leonardung/Isaaclab-TableTennisRobot>
- Table-tennis physics reference (drag / Magnus / friction): <https://github.com/dryanguasr/TableTennis>
- Spin & trajectory from broadcast video: <https://arxiv.org/abs/2504.19863>
- OpenTTGames dataset: <https://lab.osai.ai/>
- PongArena — tiny networks playing Pong: <https://jonaslindblom.github.io/pongarena/findings/>
- Karpathy — Deep RL: Pong from Pixels: <http://karpathy.github.io/2016/05/31/rl/>
- Decision Transformer (Atari Pong): <https://github.com/tsmatz/decision-transformer>
- chipformer: <https://github.com/divagr18/chipformer>
- toy-wm (Pong world model): <https://github.com/wendlerc/toy-wm>

MIT licensed. Built from scratch — simulator, renderer, brains, trainer, figures.
