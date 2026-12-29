"""A small real GPU job for testing the queue: trains a little network on made-up numbers, with checkpoints.

    python gpuq_smoke.py OUT_DIR [--seconds 180] [--mib 1500]
It writes OUT_DIR/ckpt.pt (every 10 s and when asked to stop), OUT_DIR/starts.jsonl (one line per start) and, at the end, OUT_DIR/done.json.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from gpuq_job import STOPPED, progress, should_stop

a = argparse.ArgumentParser()
a.add_argument("out", type=Path)
a.add_argument("--seconds", type=float, default=180)
a.add_argument("--mib", type=int, default=1500)
a = a.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available(), "no GPU"
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(256, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 1)).cuda()
opt = torch.optim.AdamW(net.parameters(), 1e-4)
target = torch.randn(256, 1, device="cuda")
ballast = torch.zeros(a.mib * 2**18, device="cuda")              # holds memory, so that freeing it is visible
step, trained = 0, 0.0
ckpt = a.out / "ckpt.pt"
if ckpt.exists():
    c = torch.load(ckpt, map_location="cuda", weights_only=True)
    net.load_state_dict(c["net"])
    opt.load_state_dict(c["opt"])
    step, trained = c["step"], c["trained"]
with open(a.out / "starts.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"from_step": step, "at": time.strftime("%H:%M:%S"), "pid": os.getpid()}) + "\n")


def save():
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "trained": trained}, str(ckpt) + ".tmp")
    os.replace(str(ckpt) + ".tmp", ckpt)


last = saved = time.time()
while trained < a.seconds:
    g = torch.Generator("cuda").manual_seed(step)                # the data depend on the step only, so a resumed run sees the same
    x = torch.randn(4096, 256, device="cuda", generator=g)
    loss = ((net(x) - x @ target / 16) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    step += 1
    if step % 100 == 0:
        value, now = loss.item(), time.time()
        trained, last = trained + now - last, now
        progress(f"step {step}, loss {value:.4f}, {trained:.0f} of {a.seconds:.0f} s")
        if now - saved > 10:
            save()
            saved = now
    if should_stop():
        save()
        progress(f"saved at step {step}, stopping")
        sys.exit(STOPPED)
save()
(a.out / "done.json").write_text(json.dumps({"steps": step, "loss": loss.item(), "peak_mib": torch.cuda.max_memory_allocated() // 2**20}), encoding="utf-8")
progress(f"done at step {step}")
