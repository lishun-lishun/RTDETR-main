"""Ablation of the full model on DUT, five seeds: only what is missing is trained.

  python ScaleLoop_Suite/tools/ablation.py check     what is there, what is missing, which cards are free; starts nothing
  python ScaleLoop_Suite/tools/ablation.py smoke     every structure for two epochs on a few images (a few minutes)
  python ScaleLoop_Suite/tools/ablation.py start     train in the background, one run after the other on every place
  python ScaleLoop_Suite/tools/ablation.py status    table, progress, expected end
  python ScaleLoop_Suite/tools/ablation.py stop      stop the relay and its runs; `start` goes on after the last checkpoints

  --gpus 4,5,6,7         two runs per card; --gpus 4:1,5:2 gives every card its own number
A card on which somebody else's program uses memory is left out; --used 8000 allows that many MiB.
Finished runs are left alone, interrupted ones go on. New runs are saved in runs/ScaleLoop/round_main. The work is done by relay.py; its queue
is replaced by the one of this table, an older queue is kept next to it.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ScaleLoop_Suite.tools import relay as rl  # noqa: E402

ARMS = {"B": "native R18", "A1NG": "1 backbone", "A2": "2 neck", "A3": "3 decoder", "A12NG": "1 + 2", "FNG": "1 + 2 + 3"}  # all without the detail gain
SEEDS = (8, 9, 10, 6, 7)  # in this order: the seeds of which most is there come first
TOKENS = [f"{a}_s{s}" for s in SEEDS for a in ("A1NG", "FNG", "A12NG", "A2", "A3", "B")]


def table(out):
    print("| | " + " | ".join(f"seed {s}" for s in sorted(SEEDS)) + " |\n|---|" + "---|" * len(SEEDS))
    count = 0
    for arm, what in ARMS.items():
        cells = []
        for s in sorted(SEEDS):
            r = rl.Run(f"{arm}_s{s}", out)
            state = "running" if rl.locked(r.project, r.name) else r.state()
            count += state == "finished"
            cells.append({"finished": "finished", "new": "missing", "empty": "missing"}.get(state, f"{state} {r.epoch()}/{rl.EPOCHS}"))
        print(f"| {arm} ({what}) | " + " | ".join(cells) + " |")
    print(f"{count} of {len(TOKENS)} finished\n")


def own(pid, out):
    try:
        return str(out).encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def free_cards(slots, out, limit):
    """The cards without a foreign program."""
    found, good = rl.cards(), {}
    for g, n in slots.items():
        if g not in found:
            raise SystemExit(f"GPU {g} not found by nvidia-smi; there are {', '.join(found) or 'none'}")
        apps = subprocess.run(["nvidia-smi", "-i", g, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        mine = sum(int(m) for p, m in (x.split(",") for x in apps.splitlines() if x.count(",") == 1) if m.strip().isdecimal() and own(p.strip(), out))
        used = found[g][2] - found[g][1] - mine
        if used > limit:
            print(f"GPU {g}: left out, other programs use {used} MiB")
        else:
            good[g] = n
    return good


def prepare(relay):
    """The queue of the relay is this table. Runs that were added to it later stay."""
    file = relay.folder / "queue.txt"
    if file.is_file():
        if set(TOKENS) <= {r.token for r in relay.queue()}:
            return
        old = file.with_name(f"queue_before_{time.strftime('%m%d_%H%M%S')}.txt")
        file.replace(old)
        print(f"the old queue is now {old}")
    relay.write_queue(TOKENS)
    relay.said.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("check", "smoke", "start", "status", "stop"))
    p.add_argument("--gpus", default="4,5,6,7")
    p.add_argument("--used", type=int, default=1000, help="MiB that other programs may use on a card")
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "runs", help="the folder with ScaleLoop/ and BalanceConv/")
    a = p.parse_args()
    out, slots = a.out.resolve(), rl.places(a.gpus)
    if not slots:
        p.error("--gpus is a list such as 4,5,6 or 4:1,5:2")
    running = rl.locked(out / "ScaleLoop/relay", "relay")
    if a.do == "stop":
        return rl.stop(rl.Relay(out), True)
    table(out)
    if a.do == "status" or running:
        print("The relay is running" if running else "The relay is NOT running")
        rl.overview(rl.Relay(out))
        if running and a.do != "status":
            raise SystemExit("\nA relay is already at work, nothing was changed. If it is an old one, end it first: ablation.py stop")
        return
    slots = free_cards(slots, out, a.used)
    if a.do == "check":
        missing = [r for r in (rl.Run(t, out) for t in TOKENS) if r.state() != "finished"]
        return print(f"free cards: {rl.show(slots) or 'none'}\nwould train {len(missing)}: " + " ".join(r.token for r in missing))
    if not slots:
        raise SystemExit("No free card, nothing was started")
    relay = rl.Relay(out, list(slots), slots, a.data.resolve())
    prepare(relay)
    rl.check(relay)
    (rl.smoke if a.do == "smoke" else rl.background)(relay)


if __name__ == "__main__":
    main()
