"""Does a 60-epoch paired gain predict the 150/200-epoch gain? Uses existing val curves only."""
import csv, glob, os
import numpy as np
def load(p):
    r = list(csv.DictReader(open(p))); r = [{k.strip(): v.strip() for k, v in x.items()} for x in r]
    k = [c for c in r[0] if "mAP50-95" in c][0]
    return np.array([100 * float(x[k]) for x in r])
best = lambda a, n: a[:n].max()
def row(name, c, t):
    n = min(len(c), len(t)); out = [best(t, 60) - best(c, 60) if n >= 60 else np.nan]
    out += [best(t, m) - best(c, m) if n >= m else np.nan for m in (100, 150, 200)]
    print(f"{name:<34}" + " ".join(f"{x:+6.2f}" for x in out), f" n={n}"); return out
O = "runs/One/"; D = "runs/DEMO/"; R = []
print(f"{'best-so-far delta':<34}" + " ".join(f"{x:>6}" for x in ("e60", "e100", "e150", "e200")))
for s in (0, 1):
    for a in ("onewarp", "native"): R.append(row(f"PSD-B s{s} {a}", load(f"{O}B_Baseline_s{s}_{a}_e200.csv"), load(f"{O}P_PSD_s{s}_{a}_e200.csv")))
    R.append(row(f"OneWarp-native s{s} (B pair)", load(f"{O}B_Baseline_s{s}_native_e200.csv"), load(f"{O}B_Baseline_s{s}_onewarp_e200.csv")))
W = {k: load(glob.glob(f"{O}{k}_*.csv")[0]) for k in ("W0", "W1", "W2", "W3")}
R += [row("OneWarp-native s0 (W pair)", W["W0"], W["W2"]), row("OneWarp-native s1 (W pair)", W["W1"], W["W3"])]
for g, base in ((D + "Final_UAV_R18/", "R18"), (D + "Final_UAV_R18_DualStream/", "F000_Baseline_R18")):
    c = load(f"{g}{base}/results.csv")
    for p in sorted(glob.glob(g + "*/results.csv")):
        n = os.path.basename(os.path.dirname(p))
        if n != base: R.append(row(n, c, load(p)))
A = np.array(R); ok = ~np.isnan(A[:, 2])
print("\ncorr(e60, e150) =", round(np.corrcoef(A[ok, 0], A[ok, 2])[0, 1], 2), " n =", ok.sum(), "  sd of change e60->e150:", round((A[ok, 2] - A[ok, 0]).std(ddof=1), 2))
ok = ~np.isnan(A[:, 3]); print("corr(e60, e200) =", round(np.corrcoef(A[ok, 0], A[ok, 3])[0, 1], 2), " n =", ok.sum(), "  sd of change e60->e200:", round((A[ok, 3] - A[ok, 0]).std(ddof=1), 2))
print("\nreplicates of the SAME configuration (pure noise), delta of best-so-far:")
z = []
for s, a, w in ((0, "native", "W0"), (1, "native", "W1"), (0, "onewarp", "W2"), (1, "onewarp", "W3")): z.append(row(f"B s{s} {a} - {w}", W[w], load(f"{O}B_Baseline_s{s}_{a}_e200.csv")))
z = np.array(z); print("rms paired noise:", np.sqrt((z ** 2).mean(0)).round(2))
