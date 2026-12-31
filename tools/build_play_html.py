"""Build play.html â€” a single self-contained interactive TopspinLM demo.

Embeds trained weights (TopspinNano + TopspinLM) as base64 float32 and a pure-JS
port of Topspin Court, the renderer and both policies. No server, no dependencies.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def pack_state_dict(sd, keys):
    tensors = []
    chunks = []
    for k in keys:
        t = sd[k].detach().cpu().numpy().astype("<f4")
        tensors.append([k, list(t.shape)])
        chunks.append(t.ravel())
    flat = np.concatenate(chunks)
    return {"tensors": tensors, "b64": base64.b64encode(flat.tobytes()).decode("ascii")}


def nano_model(sd):
    keys = ["body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
            "actor.weight", "actor.bias"]
    return pack_state_dict(sd, keys)


def lm_model(sd):
    keys = ["embed.weight", "pos", "query"]
    for i in range(3):
        p = f"blocks.{i}."
        keys += [p + "ln1.weight", p + "ln1.bias",
                 p + "attn.qkv.weight", p + "attn.qkv.bias",
                 p + "attn.proj.weight", p + "attn.proj.bias",
                 p + "ln2.weight", p + "ln2.bias",
                 p + "mlp.0.weight", p + "mlp.0.bias",
                 p + "mlp.2.weight", p + "mlp.2.bias"]
    keys += ["ln_f.weight", "ln_f.bias", "actor.weight", "actor.bias"]
    return pack_state_dict(sd, keys)


def main():
    nano_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "topspinnano.pt"
    lm_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "topspinlm.pt"
    if not nano_path.exists():
        nano_path = ROOT / "dev" / "nano.pt"
    if not lm_path.exists():
        lm_path = ROOT / "dev" / "lm_ft.pt"
    nano_sd = torch.load(nano_path, map_location="cpu", weights_only=True)
    lm_sd = torch.load(lm_path, map_location="cpu", weights_only=True)
    models = {"nano": nano_model(nano_sd), "lm": lm_model(lm_sd)}
    blob = json.dumps(models, separators=(",", ":"))
    template = (Path(__file__).resolve().parent / "play_template.html").read_text(encoding="utf-8")
    html = template.replace("__MODELS_JSON__", blob)
    out = ROOT / "play.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out, "size", len(html) // 1024, "KB")
    print("nano from", nano_path, "| lm from", lm_path)


if __name__ == "__main__":
    main()

