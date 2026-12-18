"""Contact sheets: missed targets (green) and background detections (red), 96 px windows of the 640 input, 3x."""
import sys
import numpy as np, cv2
z = np.load(sys.argv[1]); names = z["names"]
def sheet(rows, col, out):
    T = []
    for r in rows:
        im = cv2.resize(cv2.imread(str(names[int(r[0])])), (640, 640)); cx, cy, w, h = r[1:5] * 640
        p = cv2.copyMakeBorder(im, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=(114,) * 3); x, y = int(cx), int(cy)
        c = cv2.resize(p[y:y + 96, x:x + 96], (192, 192), interpolation=cv2.INTER_NEAREST)
        a = 2 * (np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]) - [x - 48, y - 48] * 2)
        cv2.rectangle(c, tuple(int(v) - 3 for v in a[:2]), tuple(int(v) + 3 for v in a[2:]), col, 1)
        cv2.putText(c, f"{np.sqrt(w * h):.0f}px s{r[5]:.2f}", (4, 14), 0, .45, (0, 255, 255), 1); T.append(c)
    T += [np.zeros_like(T[0])] * (-len(T) % 8); cv2.imwrite(out, np.vstack([np.hstack(T[i:i + 8]) for i in range(0, len(T), 8)]))
fn, fp = z["E0_fn"], z["E0_fp"]; low = fn[fn[:, 6] >= .5]; loc = fn[fn[:, 6] < .5]
pick = lambda a, n: a[np.linspace(0, len(a) - 1, n).astype(int)]
fp = fp[np.argsort(-fp[:, 5])]; _, u = np.unique(fp[:, 0] // 5, return_index=True); fp = fp[np.sort(u)][:40]
sheet(pick(low, 24), (0, 255, 0), sys.argv[2] + "/fn_low.png"); sheet(pick(loc, 16), (0, 255, 0), sys.argv[2] + "/fn_loc.png"); sheet(fp, (0, 0, 255), sys.argv[2] + "/fp.png")
