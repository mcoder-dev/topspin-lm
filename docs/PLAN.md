# 🏓 TopspinLM — Plan v2 · real table tennis (ball flies, bounces, spins, falls)

> **What this is:** our own original repo — a tiny (<10M params) model that learns to play **table tennis**:
> the ball flies across a 3-D table, bounces, spins, can fall off — and a racket you move must hit it back.
> Built from scratch, trained in **one Google Colab notebook**, with learning curves, simulation videos and figures.
>
> **Status:** physics + training **validated locally** ✅ · Colab notebook **written & tested** (`TopspinLM_Colab.ipynb`) ✅

---

## 0) TL;DR

| Question | Answer |
|---|---|
| What is the game? | **Topspin Court** — our own 3-D table-tennis sim. Ball goes **side to side** (y), up/down (z), bounces on the table, **spins** (Magnus), **falls** if missed. |
| What does the agent do? | Moves a **racket** (left / right / up / down) to meet the ball at the right place & moment, and hits it **back over the net** onto the opponent's half. |
| What model? | **TopspinNano** (MLP, **71,942** params) and **TopspinLM** (mini transformer / "language model", **350,406** params). Both ≤ 8% of the 10M budget. |
| How is it trained? | PPO (reinforcement learning) for Nano → **distil into TopspinLM** → PPO fine-tune. |
| Does it work? | Yes — validation run: **Nano 89.8%** and **LM 88.7%** of held-out serves returned legally (from 0% for a random paddle). |
| How long? | `QUICK=True`: ~3 min · full: **~20–30 min on a free Colab CPU** (no GPU needed). |
| What comes out? | Learning curve · 3 mp4 videos · `progress.gif` · spin-coloured ball-trajectory plots · attention map · contact sheet · `results.md`. |

---

## 1) What changed vs the old (Pong) idea

| Old plan | New plan ✅ |
|---|---|
| Atari Pong (2-D, paddle up/down) | **Real table tennis**: 2.74 m table, 15.25 cm net, 3-D ball flight |
| Ball moves straight | Ball **goes to the sides** (across the table), arcs, bounces, **falls** |
| No spin | **Spin physics**: racket moving up → topspin (ball dips), down → backspin (floats), sideways → sidespin |
| Externally downloaded game | **Our own simulator** `Topspin Court` — ~250 lines of numpy, zero dependencies |
| "Just Pong again" | Original: an online table-tennis physics sim + tiny LM agent + full learning-story pipeline |

---

## 2) Research — the short version

| Finding | Source | What it means for us |
|---|---|---|
| Table tennis is a real AI frontier: DeepMind's robot reached "solidly amateur" level (won 45% of 29 matches vs humans, 100% vs beginners) | [DeepMind 2024](https://deepmind.google/research/publications/107741/) · arXiv:2408.03906 | The task is legit & exciting |
| 2025–26 robotics RL: humanoid table tennis (ICRA 2026), UR10 in Isaac Lab | [PACE](https://github.com/purdue-tracelab/PACE-ICRA2026) · [IsaacLab TT](https://github.com/leonardung/Isaaclab-TableTennisRobot) | Existing RL is heavy robotics sim — **no light "train in a Colab" version exists** |
| Open physics sims exist (drag, Magnus, table friction, racket impact) | [dryanguasr/TableTennis](https://github.com/dryanguasr/TableTennis) | We reuse their physics constants, write our own light 2-D-of-3-D sim |
| Real table-tennis vision datasets exist (ball detection, spin from video) | [OpenTTGames](https://lab.osai.ai/) · arXiv:2504.19863 | Analysis, not playing — different niche |
| Tiny nets can play paddle games: 50,819-param net got 72% of rally points in PongArena; Karpathy's 1.3M-param MLP learned Pong from pixels | [PongArena](https://jonaslindblom.github.io/pongarena/findings/) · [Karpathy](http://karpathy.github.io/2016/05/31/rl/) | <10M params is plenty |
| "LM plays the game" is a beloved idea: Decision Transformer, chipformer (a transformer that literally *runs* CHIP-8 Pong), diffusion world models | [tsmatz/decision-transformer](https://github.com/tsmatz/decision-transformer) · [chipformer](https://github.com/divagr18/chipformer) · [toy-wm](https://github.com/wendlerc/toy-wm) | Our "TopspinLM" name & concept fit right in |
| **Name check:** `github.com/TopspinLM` = 404, PyPI `topspinlm` = 404 → **free** | checked | Claim it on day 1 |

---

## 3) The world: 🏓 Topspin Court (our simulator)

### 3.1 Geometry (real ITTF numbers)

| Thing | Value |
|---|---|
| Table | 2.74 m long × 1.525 m wide, 0.76 m off the floor |
| Net | at x = 1.37 m, 15.25 cm high |
| Ball | 40 mm diameter, 2.7 g |
| Our racket | a 8.5 cm-radius disc in the plane x = 2.88, moves across (y) and up/down (z) |
| Floor | z = −0.76 (the ball can — and will — fall) |

### 3.2 Physics (per step, 4 sub-steps of 1/240 s)

| Force / event | Model |
|---|---|
| Gravity | `a = −9.81 m/s²` |
| Drag | `a = −0.128·|v|·v` (air density, C_d 0.45) |
| **Magnus (spin)** | `a = 0.004·(ω × v)` — topspin dips, backspin floats, sidespin curves |
| Table bounce | restitution 0.88 + friction: spin ↔ speed exchange (a bouncing ball kicks) |
| Net | crossing at x=1.37 below 15.25 cm = net fault |
| Racket hit | ball reverses with **E = 0.8**; tangential speed transferred; racket moving **up → topspin**, **down → backspin**, sideways → sidespin |
| Serve | launcher from far side with random y/pace/spin — every serve is **physics-validated**: it must bounce once on our half and reach our racket plane |

### 3.3 Actions & observations

| | |
|---|---|
| **Actions (5)** | `stay · left (−y) · right (+y) · up (+z) · down (−z)` — racket speed 2.6 m/s |
| **Observation (17 numbers)** | ball x,y,z · vx,vy,vz · spin wx,wy,wz · racket ry,rz · racket rvy,rvz · bounce count · **Δy, Δz = (predicted intercept − racket)** · **tc = time to arrival** |
| Free "coach" features | Δy, Δz, tc are a cheap ballistic prediction — they're why learning is fast |

### 3.4 Reward (per point)

| Event | Reward |
|---|---|
| ✅ Return lands on the opponent's half | **+1.0** (+0.2 if deep) |
| 🏓 Touch the ball (hit) | +0.15 |
| 🕸️ Net / out after a hit | −0.25 |
| ❌ Miss (ball passes the racket plane, or falls) | −1.0 |
| ⏱️ per step | −0.001 |

**Score = "return rate"**: % of served balls legally returned — measured on **held-out serves** (a different serve library than training).

---

## 4) The two brains

| Brain | What it sees | Architecture | Params |
|---|---|---|---|
| **TopspinNano** | 17 numbers | MLP 17→256→256 → 5 actions + value | **71,942** |
| **TopspinLM** ⭐ | the same 17 numbers, **quantised into 17 tokens** (vocab 128) | 3-layer causal transformer, d=96, 4 heads + a learned **QUERY token** → 5 actions + value | **350,406** |

**TopspinLM in one sentence:** a game state becomes a *sentence of 17 words*; the transformer reads the sentence; a query token at the end answers "what move?" — next-token prediction, where the next token is a table-tennis stroke.

---

## 5) Training recipe (validated)

```
random paddle ──► 0% return rate                       (measured)

1) TopspinNano   ← PPO from scratch,  1.0–1.2M env steps   ──► 89.8% ✅
2) TopspinLM     ← distil from Nano (100–150k states, 3 epochs)   → ~50–60%
                 ← PPO fine-tune (200–400k steps)                  ──► 88.7% ✅
```

**Measured validation run** (this sandbox, CPU):

| Brain | Params | Training | Return rate (held-out) | Touched ball |
|---|---|---|---|---|
| random paddle | 0 | — | **0.0%** | 2.5% |
| TopspinNano | 71,942 | PPO 1.0M steps | **89.8%** | 100% |
| TopspinLM | 350,406 | distill 100k × 3 epochs + PPO 200k | **88.7%** | 98.0% |

Why distil? A transformer trained by pure RL crawls at first (we tested: 8% touch after 250k steps).
Imitation gives it a warm start; PPO polishes it. *Watch first, play second.*

---

## 6) What the notebook outputs

| Artifact | What it is |
|---|---|
| `learning_curve.png` | return rate vs env steps — Nano (blue) and LM (red) |
| `video_random.mp4` / `video_nano.mp4` / `video_lm.mp4` | 60 fps clips: random paddle → Nano → LM |
| `progress.gif` | the "zero-to-hero" montage (random → Nano → LM) |
| `trajectory.png` | one rally in **top view** (ball going side to side) + **side view** (arcs, net, bounce), coloured by spin |
| `attention.png` | TopspinLM: the QUERY token's attention over the 17 state tokens |
| `contact_sheet.png` | 8 frames from the LM video |
| `results.md` + `topspinlm_results.zip` | final table + everything zipped |
| `topspinnano.pt`, `topspinlm.pt` | the trained weights |

---

## 7) The Colab notebook (`TopspinLM_Colab.ipynb`) — cell map

| # | Cell | What happens | Time (full run) |
|---|---|---|---|
| 1 | Setup | pip imageio, imports, seeds | ~20 s |
| 2 | Config | `QUICK`, `USE_DRIVE`, step budgets | — |
| 3 | **Topspin Court** | the full simulator (numpy) | — |
| 4 | Sanity check | random paddle → ~0% return rate | ~5 s |
| 5 | Renderer | perspective camera; shows a test frame | ~5 s |
| 6 | Brains | TopspinNano + TopspinLM; prints param table; asserts < 10M | — |
| 7 | PPO | `evaluate()` + `train_ppo()` | — |
| 8 | Starting line | untrained Nano → 0% | ~5 s |
| 9 | **Train Nano** | PPO, 1.2M steps, prints EVAL every 20 updates | ~5 min |
| 10 | **TopspinLM** | collect → distill → PPO fine-tune | ~12–18 min |
| 11 | **Videos** | 3 mp4s + progress.gif, shown inline | ~30 s |
| 12 | **Figures** | learning curve, trajectory, attention, contact sheet | ~20 s |
| 13 | Report | results.md + zip | ~5 s |

`QUICK=True` → ~3 min pipeline test (scores much lower — it's only to see it run).
Everything runs on CPU. Set `USE_DRIVE=True` to save to Google Drive.

---

## 8) Repo plan (same code, as a GitHub repo)

```
TopspinLM/
├── README.md              ← progress.gif at the top, results table, "open in Colab" badge
├── LICENSE                ← MIT
├── pyproject.toml
├── topspinlm/
│   ├── court.py           ← ⭐ Topspin Court (numpy simulator)
│   ├── render.py          ← 640×360 perspective renderer
│   ├── agents.py          ← TopspinNano, TopspinLM
│   ├── ppo.py             ← train_ppo + evaluate
│   ├── distill.py         ← Nano → LM distillation
│   ├── plots.py           ← curves, trajectory, attention, contact sheet
│   └── report.py          ← results.md writer
├── notebooks/
│   └── TopspinLM_Colab.ipynb   ← ✅ this deliverable
├── results/               ← videos, gifs, pngs, results.md
├── docs/PLAN.md           ← this plan
└── tests/
    ├── test_court.py      ← bounce / net / spin sanity
    └── test_models.py     ← shapes + "params < 10M" assertion
```

### Roadmap

| Version | Ship | Done = |
|---|---|---|
| **v0.1** ✅ | sim + renderer + Nano + PPO | return rate ~90% on held-out serves |
| **v0.2** ✅ | TopspinLM (distill + PPO) | LM ≈ Nano; attention map |
| **v0.3** | repo upload + README with GIF | "Open in Colab" works |
| **v1.0** | harder serves (`difficulty 0.5 → 1.0`), rally mode (scripted opponent returns!) | rally length 10+ |

---

## 9) Risks & known limits

| Risk | Status / fix |
|---|---|
| Physics bugs (tunneling, bad bounces) | sub-steps 1/240 s, swept plane checks, serve validation — **checked in tests** |
| Task too hard to learn | coach features (Δy, Δz, tc) + shaping → **Nano learns in ~1M steps** |
| Transformer trains poorly from scratch | fixed by **distil-from-Nano then PPO** (validated) |
| Colab disconnects | optional `USE_DRIVE=True`; every stage saves a `.pt` checkpoint |
| It's a toy, not a robot | yes — README says so: *2-D-of-3-D arcade physics, no robots* |

---

## 10) Sources

- DeepMind robot table tennis (2024): https://deepmind.google/research/publications/107741/ · arXiv:2408.03906
- PACE — humanoid RL table tennis, ICRA 2026: https://github.com/purdue-tracelab/PACE-ICRA2026
- Isaac Lab UR10 table tennis: https://github.com/leonardung/Isaaclab-TableTennisRobot
- Table-tennis physics reference (drag / Magnus / friction): https://github.com/dryanguasr/TableTennis
- Spin & trajectory from broadcast video: https://arxiv.org/abs/2504.19863
- OpenTTGames dataset: https://lab.osai.ai/
- PongArena — tiny networks playing Pong: https://jonaslindblom.github.io/pongarena/findings/
- Karpathy — Deep RL: Pong from Pixels: http://karpathy.github.io/2016/05/31/rl/
- Decision Transformer (Atari Pong): https://github.com/tsmatz/decision-transformer
- chipformer: https://github.com/divagr18/chipformer
- toy-wm (Pong world model): https://github.com/wendlerc/toy-wm
