# TopspinLM ? results

| model | params | env steps | return rate | touched ball | mean reward |
|---|---:|---:|---:|---:|---:|
| TopspinNano (MLP, PPO) | 71,942 | 1,200,000 | 89.8% | 100.0% | 0.75 |
| TopspinLM (transformer, distill+PPO) | 350,406 | 400,000 | 88.7% | 98.0% | 0.72 |

Serves evaluated: 256 held-out serves (difficulty=0.0).
Return rate = share of serves legally returned to the opponent's half.
