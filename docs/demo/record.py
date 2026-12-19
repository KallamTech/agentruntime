"""Runs the demo for real and writes what the terminal showed, with timings, to session.json."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).parent
python = sys.argv[1]
ts = python == "ts"
question = "Charge the 120 EUR deposit and send a receipt"
events = []
start = time.monotonic()


def emit(kind, text=""):
    events.append({"t": round(time.monotonic() - start, 2), "kind": kind, "text": text})


def run(args, kill_after_charge=False):
    shown = ("npx tsx agent.ts " if ts else "python agent.py ") + (
        f'"{args[0]}"' if not args[0].startswith("--") else args[0]
    )
    emit("cmd", shown)
    proc = subprocess.Popen(
        ["node_modules/.bin/tsx", "agent.ts", *args]
        if ts
        else [python, "-u", str(here / "agent.py"), *args],
        cwd=here.parent / "demo-ts" if ts else here,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        start_new_session=True,
    )
    charged = False
    for line in proc.stdout:
        emit("out", line.rstrip("\n"))
        if "charged" in line and ("charge_card" in line or "chargeCard" in line):
            charged = True
        elif kill_after_charge and charged and "thinking" in line:
            time.sleep(0.7)
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            emit("killed", f"zsh: killed     {shown}")
            return
    proc.wait()


run([question], kill_after_charge=True)
time.sleep(1.0)
run(["--recover"])
(here / ("session-ts.json" if ts else "session.json")).write_text(
    json.dumps(events, indent=1, ensure_ascii=False)
)
print(json.dumps(events, indent=1, ensure_ascii=False))
