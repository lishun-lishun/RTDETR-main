"""Table of screen.py logs: every arm against the same-weight control with the same training augmentation. usage: pairs.py <dir with json files>"""
import sys, json; from pathlib import Path
R = {p.stem: json.loads(p.read_text())["log"] for p in sorted(Path(sys.argv[1]).glob("*.json"))}
arms = list(dict.fromkeys(k.split("_", 1)[1] for k in R)); arms.sort(key=lambda a: (len(a), a))
for a in arms:
    d = []
    for w in ("E0", "B1"):
        k, c = f"{w}_{a}", f"{w}_{a.split('_')[0]}"
        if k not in R: continue
        x, r = R[k][-1], R[c][-1]; b = [x["bins"][z] - r["bins"][z] for z in x["bins"]]; d.append([x[m] - r[m] for m in ("ap50", "ap75", "ap")])
        print(f"{a:<36}{w}  start {R[k][0]['ap']:6.2f} end {x['ap50']:6.2f} {x['ap75']:6.2f} {x['ap']:6.2f}   vs control {d[-1][0]:+.2f} {d[-1][1]:+.2f} {d[-1][2]:+.2f}   <16/16-64/>=64 " + " ".join(f"{v:+.2f}" for v in b))
    if len(d) == 2 and "_" in a: print(f"{'':<36}mean AP50/AP75/AP50:95 " + " ".join(f"{(u + v) / 2:+.2f}" for u, v in zip(*d)))
