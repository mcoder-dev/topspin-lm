"""Write results.md and zip the output folder."""
from __future__ import annotations

import shutil


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(rows, path, difficulty=0.0, n_eval=256):
    """rows: list of (name, params, env_steps, eval_dict)."""
    lines = ["# TopspinLM — results", "",
             "| model | params | env steps | return rate | touched ball | mean reward |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, p, s, e in rows:
        lines.append(f"| {name} | {p:,} | {s:,} | {pct(e['valid'])} | {pct(e['hit'])} | {e['ret']:.2f} |")
    lines += ["", f"Serves evaluated: {n_eval} held-out serves (difficulty={difficulty}).",
              "Return rate = share of serves legally returned to the opponent's half."]
    report = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    return report


def zip_folder(folder, archive_base):
    return shutil.make_archive(archive_base, "zip", folder)
