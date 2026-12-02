"""Qualitative comparison of personalized reels (R2, reviewer 8).

For one target athlete of one broadcast, the reels produced by PVS with three combinations of
summarizer and recognizer are shown (a) on the video timeline against the athlete's annotated
attempts and (b) by the frame that most resembles the target within the window used by the
sequential rule (lookback and clip), outlined according to what the clip shows.
Written to the paper's Images/ folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

import pvs_eval as E

VIDEO, TARGET, NAME = "javelin_video2", "frydrych", "Frydrych"
OUT = Path("/home/mrt/Projects/PVS-paper/paper-IVC/Images/PVS - reel comparison.pdf")
CONFIGS = [("QD-DETR + TransFace", ("QD-DETR", "transface", "SEQ", True)),
           ("SportCLIP + TransFace", ("SportCLIP", "transface", "SEQ", True)),
           ("QD-DETR + ArcFace", ("QD-DETR", "arcface", "SEQ", False))]
C_OWN, C_OTHER, C_NONE, C_GT = "#1b9e77", "#d95f02", "#9a9a9a", "#222222"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


gt = E.load_gt(VIDEO)
own = [g for g in gt if g["athlete"] == TARGET]
others = [g for g in gt if g["athlete"] != TARGET]
duration = E.video_meta(VIDEO)["duration"]
cap = cv2.VideoCapture(str(E.DATA_DIR / f"{VIDEO}.mp4"))


def frame_at(t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    assert ok, t
    h, w = img.shape[:2]
    img = img[:, int(0.2 * w):int(0.8 * w)]  # central crop: close-ups are centered
    return cv2.cvtColor(cv2.resize(img, (240, 216), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def evidence_time(clip, updated, model):
    """Time of the frame most similar to the target in [start - lookback, end]."""
    ts, curves = E.load_curves(VIDEO, updated)
    s = curves[TARGET][model]
    m = (ts >= clip[0] - 5.0) & (ts <= clip[1])
    return float(ts[m][s[m].argmax()]) if m.any() else (clip[0] + clip[1]) / 2


reels = []
for label, cfg in CONFIGS:
    segs, labs = E.run_pvs(VIDEO, *cfg)
    clips = [s for s, l in zip(segs, labs) if l == TARGET]
    matched = {i for i, _, _ in E.match(clips, [TARGET] * len(clips), own, 0.3)[3]}
    kinds = []
    for i, c in enumerate(clips):
        if i in matched:
            kinds.append("own")
        elif any(overlap(c, (g["start"], g["end"])) > 0 for g in others):
            kinds.append("other")
        else:
            kinds.append("none")
    times = [evidence_time(c, cfg[3], cfg[1]) for c in clips]
    reels.append((label, clips, kinds, times))
    print(f"{label:24s} clips {len(clips):2d}  correct {kinds.count('own')}  other athletes {kinds.count('other')}  no attempt {kinds.count('none')}")
color = {"own": C_OWN, "other": C_OTHER, "none": C_NONE}

fig = plt.figure(figsize=(7.1, 3.9))
L = 0.205  # left margin for the row labels
# (a) timelines
ax = fig.add_axes([L, 0.70, 0.985 - L, 0.27])
rows = [f"Annotated attempts\n({NAME})"] + [lab for lab, _, _, _ in reels]
for r, name in enumerate(rows):
    y = len(rows) - 1 - r
    ax.text(-0.012 * duration / 60, y, name, ha="right", va="center", fontsize=7)
    if r == 0:
        for g in others:
            ax.add_patch(Rectangle((g["start"] / 60, y - 0.3), (g["end"] - g["start"]) / 60, 0.6, color="#d9d9d9", lw=0))
        for g in own:
            ax.add_patch(Rectangle((g["start"] / 60, y - 0.3), (g["end"] - g["start"]) / 60, 0.6, color=C_GT, lw=0))
    else:
        _, clips, kinds, _ = reels[r - 1]
        for c, k in zip(clips, kinds):
            ax.add_patch(Rectangle((c[0] / 60, y - 0.3), max(c[1] - c[0], 6) / 60, 0.6, color=color[k], lw=0))
ax.set_xlim(0, duration / 60)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_yticks([])
ax.set_xlabel("Video time (min)", labelpad=1)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
fig.text(0.005, 0.965, "(a)", fontsize=8, fontweight="bold")
ax.legend(handles=[Patch(color=C_GT, label=f"{NAME}'s attempts"), Patch(color="#d9d9d9", label="Other athletes' attempts"),
                   Patch(color=C_OWN, label="Clip of a correct attempt"), Patch(color=C_OTHER, label="Clip of another athlete"),
                   Patch(color=C_NONE, label="Clip without an attempt")],
          loc="upper center", bbox_to_anchor=(0.43, -0.36), ncol=5, frameon=False, fontsize=6.2, handlelength=1.0, columnspacing=0.8, handletextpad=0.4)

# (b) one thumbnail per clip
fig.text(0.005, 0.50, "(b)", fontsize=8, fontweight="bold")
gap = 0.003
tw = (0.985 - L - 10 * gap) / 11
th = tw * 7.1 / 3.9 * 216 / 240
for r, (label, clips, kinds, times) in enumerate(reels):
    y0 = 0.36 - r * (th + 0.035)
    fig.text(L - 0.012, y0 + th / 2, label, ha="right", va="center", fontsize=7)
    for i, (c, k, te) in enumerate(zip(clips, kinds, times)):
        axi = fig.add_axes([L + i * (tw + gap), y0, tw, th])
        axi.imshow(frame_at(te))
        axi.set_xticks([])
        axi.set_yticks([])
        for s in axi.spines.values():
            s.set_edgecolor(color[k])
            s.set_linewidth(2.2)
        m, s_ = divmod(int(round(c[0])), 60)
        axi.set_title(f"{m}:{s_:02d}", fontsize=5.5, pad=1)
fig.savefig(OUT, dpi=250)
print("written", OUT)
