"""Qualitative comparison of personalized reels (R2, reviewers 1 and 8).

(a) For one target athlete per event, the clips assigned to the athlete by each of the 16
    configurations, on the video timeline and against the annotated attempts. The athletes are
    chosen reproducibly: among the athletes with at least four attempts for whom the best
    configuration reaches F >= 0.75, the one whose ranking of the 16 configurations (per-athlete
    F-score) agrees best with the overall ranking of Table 3 (Spearman correlation).
(b) For one of them, the close-up of the target nearest to each attempt (a frame at which
    TransFace identifies the target), with the athlete that each recognizer finds most similar
    to that frame (TransFace with updated and ArcFace with original targets).
Written to the paper's Images/ folder; the selection is saved to revision/outputs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy.stats import spearmanr

import pvs_eval as E

OUT = Path("/home/mrt/Projects/PVS-paper/paper-IVC/Images/PVS - reel comparison.pdf")
C_OWN, C_OTHER, C_NONE, C_GT, C_GTO = "#1b9e77", "#d95f02", "#9a9a9a", "#222222", "#d9d9d9"
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans"})
# the 16 configurations in the order of Table 3 (IDs 1-16)
CFG = [(s, m, me, u) for s in ["SportCLIP", "QD-DETR"] for m in ["arcface", "transface"] for me in ["SEQ", "INS"] for u in [False, True]]
KEY = lambda c: f"{c[0]}|{c[1]}|{c[2]}|{'upd' if c[3] else 'orig'}"
BEST = ("QD-DETR", "transface", "SEQ", True)
EVENT_NAME = {"highjump": "High jump", "javelin": "Javelin", "longjump": "Long jump", "polevault": "Pole vault"}


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def f1(tp, fp, fn):
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def surname(a):
    return a.capitalize()


# ---------- per-athlete results of the 16 configurations and choice of the examples
grid = json.load(open(E.OUT_DIR / "main_grid.json"))
overall = np.array([grid[c[0]][KEY(c).split("|", 1)[1]]["overall"][2] for c in CFG])
runs = {v: {c: E.run_pvs(v, *c) for c in CFG} for v in E.VIDEOS}
per = {}
for v in E.VIDEOS:
    gt = E.load_gt(v)
    for a in sorted({g["athlete"] for g in gt}):
        own = [g for g in gt if g["athlete"] == a]
        res = []
        for c in CFG:
            segs, labs = runs[v][c]
            clips = [s for s, l in zip(segs, labs) if l == a]
            res.append(E.match(clips, [a] * len(clips), own, 0.3)[:3])
        per[(v, a)] = (len(own), res)
chosen = {}
for ev in E.EVENTS:
    cand = []
    for (v, a), (n, res) in per.items():
        fs = np.array([f1(*r) for r in res])
        if E.event_of(v) == ev and n >= 4 and fs[CFG.index(BEST)] >= 0.75:
            cand.append((spearmanr(fs, overall).correlation, n, v, a))
    rho, n, v, a = max(cand)
    chosen[ev] = {"video": v, "athlete": a, "attempts": n, "spearman": float(rho),
                  "results": {KEY(c): list(r) for c, r in zip(CFG, per[(v, a)][1])}}
    print(f"{ev:10s} {v:17s} {a:12s} n={n} rho={rho:.2f} best={per[(v, a)][1][CFG.index(BEST)]}")
DETAIL = "javelin"

# ---------- (b) frames that drive the assignment of each attempt of the detail athlete
v, a = chosen[DETAIL]["video"], chosen[DETAIL]["athlete"]
DA = a
gt = E.load_gt(v)
own = [g for g in gt if g["athlete"] == a]
ts, cur_tf = E.load_curves(v, True)   # TransFace with updated targets (best configuration)
_, cur_af = E.load_curves(v, False)   # ArcFace with original targets
names = sorted(cur_tf)
R_tf = np.stack([cur_tf[x]["transface"] for x in names])
R_af = np.stack([cur_af[x]["arcface"] for x in names])
S_tf = E.smooth(cur_tf[a]["transface"], 200)
cap = cv2.VideoCapture(str(E.DATA_DIR / f"{v}.mp4"))


def grab(te):
    cap.set(cv2.CAP_PROP_POS_MSEC, te * 1000)
    ok, img = cap.read()
    assert ok
    return img


detail = []
for g in own:
    # close-up of the target nearest to the attempt: face-bearing frames within 10 s before the
    # attempt and its duration, at which TransFace identifies the target (the target is the most
    # similar athlete and the rescaled similarity reaches tau_sim = 0.6); among them, the one with
    # the highest smoothed evidence, refined to the sharpest of the most similar frames around it
    m = (ts >= g["start"] - 10.0) & (ts <= g["end"]) & (R_tf.argmax(0) == names.index(a)) & (R_tf[names.index(a)] >= 0.6)
    assert m.any(), g
    tc = ts[m][S_tf[m].argmax()]
    near = np.where(m & (np.abs(ts - tc) <= 1.0))[0]
    top = near[np.argsort(-R_tf[names.index(a), near])[:5]]
    sharp = [cv2.Laplacian(cv2.cvtColor(grab(ts[k]), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for k in top]
    k = int(top[int(np.argmax(sharp))])
    img = grab(ts[k])
    h, w = img.shape[:2]
    img = cv2.cvtColor(cv2.resize(img[:, int(0.22 * w):int(0.78 * w)], (240, 216), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    detail.append({"attempt_start": g["start"], "frame_time": float(ts[k]), "transface": names[int(R_tf[:, k].argmax())],
                   "arcface": names[int(R_af[:, k].argmax())], "img": img})
chosen["detail"] = {"event": DETAIL, "frames": [{k: d[k] for k in ["attempt_start", "frame_time", "transface", "arcface"]} for d in detail]}
E.save_json(chosen, "reel_comparison_examples.json")

# ---------- figure
fig = plt.figure(figsize=(7.1, 5.9))
color = {"own": C_OWN, "other": C_OTHER, "none": C_NONE}
rows = ["Annotated"] + [str(i + 1) for i in range(16)]
group = {0: "SportCLIP\nArcFace", 4: "SportCLIP\nTransFace", 8: "QD-DETR\nArcFace", 12: "QD-DETR\nTransFace"}
cfg_label = lambda c: f"{c[2]} {'Upd' if c[3] else 'Orig'}"
L0, W0, H0, GAPX = 0.175, 0.355, 0.30, 0.05
for p, ev in enumerate(E.EVENTS):
    v, a = chosen[ev]["video"], chosen[ev]["athlete"]
    gt = E.load_gt(v)
    own = [g for g in gt if g["athlete"] == a]
    others = [g for g in gt if g["athlete"] != a]
    dur = E.video_meta(v)["duration"] / 60
    x0 = L0 + (p % 2) * (W0 + GAPX)
    ax = fig.add_axes([x0, 0.665 - (p // 2) * 0.33, W0, 0.275])
    n = len(rows)
    for g in others:
        ax.add_patch(Rectangle((g["start"] / 60, n - 1 - 0.38), (g["end"] - g["start"]) / 60, 0.76, color=C_GTO, lw=0))
    for g in own:
        ax.add_patch(Rectangle((g["start"] / 60, n - 1 - 0.38), (g["end"] - g["start"]) / 60, 0.76, color=C_GT, lw=0))
    for r, c in enumerate(CFG):
        y = n - 2 - r
        segs, labs = runs[v][c]
        clips = [s for s, l in zip(segs, labs) if l == a]
        matched = {i for i, _, _ in E.match(clips, [a] * len(clips), own, 0.3)[3]}
        for i, cl in enumerate(clips):
            k = "own" if i in matched else ("other" if any(overlap(cl, (g["start"], g["end"])) > 0 for g in others) else "none")
            ax.add_patch(Rectangle((cl[0] / 60, y - 0.38), max(cl[1] - cl[0], 8) / 60, 0.76, color=color[k], lw=0))
        tp, fp, fn = chosen[ev]["results"][KEY(c)]
        ax.text(dur * 1.01, y, f"{tp}/{fp}/{fn}", ha="left", va="center", fontsize=5.3, color="#333333")
        if r % 4 == 0 and r > 0:
            ax.axhline(y + 0.5, color="#bbbbbb", lw=0.4)
    ax.set_xlim(0, dur)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels((["Annotated" if i == 0 else f"{i} {cfg_label(CFG[i - 1])}" for i in range(n)][::-1]) if p % 2 == 0 else [], fontsize=5.2)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", labelsize=5.5, length=2, pad=1)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"{EVENT_NAME[ev]}: {surname(a)} ({chosen[ev]['attempts']} attempts)", fontsize=6.5, pad=2)
    ax.text(dur * 1.01, n - 1, "TP/FP/FN", ha="left", va="center", fontsize=5.0, color="#333333")
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for r0, lab in group.items():
        if p % 2 == 0:
            ax.text(-0.30, n - 2 - r0 - 1.5, lab, transform=tr, ha="center", va="center", fontsize=5.2, color="#444444")
    ax.set_xlabel("Video time (min)", fontsize=5.5, labelpad=1)
fig.text(0.005, 0.975, "(a)", fontsize=8, fontweight="bold")
fig.legend(handles=[Patch(color=C_GT, label="Target's attempts"), Patch(color=C_GTO, label="Other athletes' attempts"),
                    Patch(color=C_OWN, label="Clip of a target's attempt"), Patch(color=C_OTHER, label="Clip of another athlete"),
                    Patch(color=C_NONE, label="Clip without an attempt")],
           loc="center", bbox_to_anchor=(0.53, 0.285), ncol=5, frameon=False, fontsize=6, handlelength=1.0, columnspacing=0.9, handletextpad=0.4)
# (b)
fig.text(0.005, 0.245, "(b)", fontsize=8, fontweight="bold")
fig.text(0.04, 0.245, f"{EVENT_NAME[DETAIL]}: close-up of {surname(DA)} nearest to each of her attempts, and the athlete that each recognizer finds most similar to it",
         fontsize=6.5, va="center")
nd = len(detail)
gap = 0.006
tw = (0.985 - 0.04 - (nd - 1) * gap) / nd
th = tw * 7.1 / 5.9 * 216 / 240
for i, d in enumerate(detail):
    axi = fig.add_axes([0.04 + i * (tw + gap), 0.07, tw, th])
    axi.imshow(d["img"])
    axi.set_xticks([])
    axi.set_yticks([])
    for s in axi.spines.values():
        s.set_linewidth(0.4)
    mm, ss = divmod(int(round(d["frame_time"])), 60)
    axi.set_title(f"{mm}:{ss:02d}", fontsize=5.3, pad=1)
    ok_tf, ok_af = d["transface"] == DA, d["arcface"] == DA
    axi.text(0.5, -0.09, f"TransFace: {surname(d['transface'] or 'none')}", transform=axi.transAxes, ha="center", va="top", fontsize=5.4,
             color=C_OWN if ok_tf else C_OTHER, fontweight="bold")
    axi.text(0.5, -0.30, f"ArcFace: {surname(d['arcface'] or 'none')}", transform=axi.transAxes, ha="center", va="top", fontsize=5.4,
             color=C_OWN if ok_af else C_OTHER, fontweight="bold")
fig.savefig(OUT, dpi=250)
print("written", OUT)
