"""Qualitative comparison of personalized reels (R2, reviewers 1 and 8).

(a) For one target athlete per event, the clips assigned to the athlete by each of the 16
    configurations, on the video timeline and against the annotated attempts.
(b) For the same athletes, a broadcast close-up near one of their attempts that TransFace
    identifies correctly and ArcFace attributes to another athlete, and close-ups of the target and of the other athlete
    taken from their own annotated attempts, with the rescaled similarity of the close-up to the
    reference of each of them under TransFace (updated targets) and ArcFace (original targets).
Faces are cropped from the broadcast; the reference photographs are not reproduced.
Written to the paper's Images/ folder; the examples are saved to revision/outputs.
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

import pvs_eval as E

OUT = Path("/home/mrt/Projects/PVS-paper/paper-IVC/Images/PVS - reel comparison.pdf")
CACHE = Path("/mnt/Data/mrt/PVS_revision_cache")
C_OWN, C_OTHER, C_NONE, C_GT, C_GTO = "#1b9e77", "#d95f02", "#9a9a9a", "#222222", "#d9d9d9"
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans"})
CFG = [(s, m, me, u) for s in ["SportCLIP", "QD-DETR"] for m in ["arcface", "transface"] for me in ["SEQ", "INS"] for u in [False, True]]
KEY = lambda c: f"{c[0]}|{c[1]}|{c[2]}|{'upd' if c[3] else 'orig'}"
BEST = ("QD-DETR", "transface", "SEQ", True)
EXAMPLES = [("highjump_video4", "doroshchuk"), ("javelin_video2", "frydrych"), ("longjump_video2", "balde"), ("polevault_video1", "lisek")]
EVENT_NAME = {"highjump": "High jump", "javelin": "Javelin", "longjump": "Long jump", "polevault": "Pole vault"}


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def cap_name(a):
    return a[:1].upper() + a[1:]


def face_scores(video):
    """Rescaled similarity of every detected face to the reference of every target of the video."""
    targets = sorted(p.name for p in (E.PVS_DIR / "target_faces_updated" / video).iterdir() if p.is_dir())
    out = {}
    for model, ref in [("transface", "updated_target_transface_embedding.npy"), ("arcface", "target_arcface_embedding.npy")]:
        d = np.load(CACHE / f"{video}_{model}.npz")
        emb = d["emb"].astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        R = np.stack([np.load(E.PVS_DIR / "target_faces_updated" / video / t / ref).ravel() for t in targets]).astype(np.float32)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        out[model] = (d["keys"], d["frame"], (1 + R @ emb.T) / 2)
    return targets, out


QUALITY = {}


def crops(video):
    """Boxes of the detected faces and a quality score: detection confidence x size x frontality."""
    boxes = {}
    for det in json.load(open(E.PVS_DIR / "cropped_faces" / video / "detections.json")):
        c, lm = det["coordinates"], det["landmarks"]
        k = f"frame_{det['frame_number']:06d}_face_{det['face_id']}"
        boxes[k] = (c["x1"], c["y1"], c["x2"], c["y2"])
        eye = np.array(lm["left_eye"]) - np.array(lm["right_eye"])
        d = max(np.linalg.norm(eye), 1e-6)
        mid = (np.array(lm["left_eye"]) + np.array(lm["right_eye"])) / 2
        frontal = max(0.0, 1.0 - abs(lm["nose"][0] - mid[0]) / d)
        size = min(1.0, (c["x2"] - c["x1"]) * (c["y2"] - c["y1"]) / 140.0 ** 2)
        QUALITY[k] = det["confidence"] * size * frontal
    return boxes


def face_image(cap, frame, box, size=150):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, img = cap.read()
    assert ok
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, 1.5 * max(x2 - x1, y2 - y1)
    h, w = img.shape[:2]
    a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    crop = img[b:int(min(h, cy + s / 2)), a:int(min(w, cx + s / 2))]
    return cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def best_face(mask, S_tf, ti, boxes, keys, frames, cap, extra=None):
    """Among the faces that TransFace identifies as target ti with high similarity, the one with the
    best detection quality (confident, large and frontal)."""
    sel = mask & (S_tf.argmax(0) == ti) & (S_tf[ti] >= 0.7)
    if extra is not None:
        sel &= extra
    idx = np.where(sel)[0]
    if len(idx) == 0:
        return None
    return int(idx[np.argmax([QUALITY[keys[i]] for i in idx])])


# ---------- (b) examples of ArcFace confusions
examples = []
for v, a in EXAMPLES:
    gt = E.load_gt(v)
    fps = E.video_meta(v)["fps"]
    targets, sc = face_scores(v)
    keys, frames, S_tf = sc["transface"]
    _, frames_af, S_af = sc["arcface"]
    assert (frames == frames_af).all()
    boxes = crops(v)
    t_face = frames / fps
    ai = targets.index(a)
    cap = cv2.VideoCapture(str(E.DATA_DIR / f"{v}.mp4"))
    found = None
    for g in [x for x in gt if x["athlete"] == a]:  # close-ups near the target's attempts that ArcFace attributes to another athlete
        m = (t_face >= g["start"] - 10.0) & (t_face <= g["end"])
        for bi in set(S_af[:, m].argmax(0).tolist()) - {ai}:
            q = best_face(m, S_tf, ai, boxes, keys, frames, cap, extra=S_af.argmax(0) == bi)
            if q is None:
                continue
            quality = QUALITY[keys[q]]
            if found is None or quality > found[3]:
                found = (g, targets[bi], q, quality)
    assert found, (v, a)
    g, b, q, _ = found
    bi = targets.index(b)

    def in_attempts(who, exclude_query):
        m = np.zeros(len(t_face), bool)
        for x in gt:
            if x["athlete"] == who:
                m |= (t_face >= x["start"] - 10.0) & (t_face <= x["end"])
        if exclude_query:
            m &= np.abs(t_face - t_face[q]) > 60
        return m

    ga = best_face(in_attempts(a, True), S_tf, ai, boxes, keys, frames, cap, extra=S_af.argmax(0) == ai)
    gb = best_face(in_attempts(b, False), S_tf, bi, boxes, keys, frames, cap, extra=S_af.argmax(0) == bi)
    assert ga is not None and gb is not None, (v, a, b)
    examples.append({"video": v, "athlete": a, "confused_with": b, "attempt_start": g["start"], "frames": [int(frames[k]) for k in (q, ga, gb)],
                     "tf": [float(S_tf[ai, q]), float(S_tf[bi, q])], "af": [float(S_af[ai, q]), float(S_af[bi, q])],
                     "imgs": [face_image(cap, frames[k], boxes[keys[k]]) for k in (q, ga, gb)]})
    print(f"{v:17s} {a:11s} -> ArcFace {b:12s} TF {S_tf[ai, q]:.2f}/{S_tf[bi, q]:.2f}  AF {S_af[ai, q]:.2f}/{S_af[bi, q]:.2f}")

# ---------- (a) timelines of the 16 configurations
summary = {}
fig = plt.figure(figsize=(7.1, 6.4))
color = {"own": C_OWN, "other": C_OTHER, "none": C_NONE}
n = 17
group = {0: "SportCLIP\nArcFace", 4: "SportCLIP\nTransFace", 8: "QD-DETR\nArcFace", 12: "QD-DETR\nTransFace"}
L0, W0, GAPX = 0.175, 0.355, 0.05
for p, (v, a) in enumerate(EXAMPLES):
    gt = E.load_gt(v)
    own = [g for g in gt if g["athlete"] == a]
    others = [g for g in gt if g["athlete"] != a]
    dur = E.video_meta(v)["duration"] / 60
    ax = fig.add_axes([L0 + (p % 2) * (W0 + GAPX), 0.705 - (p // 2) * 0.305, W0, 0.255])
    for g in others:
        ax.add_patch(Rectangle((g["start"] / 60, n - 1 - 0.38), (g["end"] - g["start"]) / 60, 0.76, color=C_GTO, lw=0))
    for g in own:
        ax.add_patch(Rectangle((g["start"] / 60, n - 1 - 0.38), (g["end"] - g["start"]) / 60, 0.76, color=C_GT, lw=0))
    summary[v] = {"athlete": a, "attempts": len(own), "results": {}}
    for r, c in enumerate(CFG):
        y = n - 2 - r
        segs, labs = E.run_pvs(v, *c)
        clips = [s for s, l in zip(segs, labs) if l == a]
        tp, fp, fn, pairs = E.match(clips, [a] * len(clips), own, 0.3)
        matched = {i for i, _, _ in pairs}
        for i, cl in enumerate(clips):
            k = "own" if i in matched else ("other" if any(overlap(cl, (g["start"], g["end"])) > 0 for g in others) else "none")
            ax.add_patch(Rectangle((cl[0] / 60, y - 0.38), max(cl[1] - cl[0], 8) / 60, 0.76, color=color[k], lw=0))
        summary[v]["results"][KEY(c)] = [tp, fp, fn]
        ax.text(dur * 1.01, y, f"{tp}/{fp}/{fn}", ha="left", va="center", fontsize=5.3, color="#333333")
        if r % 4 == 0 and r > 0:
            ax.axhline(y + 0.5, color="#bbbbbb", lw=0.4)
    ax.set_xlim(0, dur)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    labels = ["Annotated"] + [f"{i + 1} {c[2]} {'Upd' if c[3] else 'Orig'}" for i, c in enumerate(CFG)]
    ax.set_yticklabels(labels[::-1] if p % 2 == 0 else [], fontsize=5.2)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", labelsize=5.5, length=2, pad=1)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title(f"{EVENT_NAME[E.event_of(v)]}: {cap_name(a)} ({len(own)} attempts)", fontsize=6.5, pad=2)
    ax.text(dur * 1.01, n - 1, "TP/FP/FN", ha="left", va="center", fontsize=5.0, color="#333333")
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    if p % 2 == 0:
        for r0, lab in group.items():
            ax.text(-0.30, n - 2 - r0 - 1.5, lab, transform=tr, ha="center", va="center", fontsize=5.2, color="#444444")
    ax.set_xlabel("Video time (min)", fontsize=5.5, labelpad=1)
fig.text(0.005, 0.975, "(a)", fontsize=8, fontweight="bold")
fig.legend(handles=[Patch(color=C_GT, label="Target's attempts"), Patch(color=C_GTO, label="Other athletes' attempts"),
                    Patch(color=C_OWN, label="Clip of a target's attempt"), Patch(color=C_OTHER, label="Clip of another athlete"),
                    Patch(color=C_NONE, label="Clip without an attempt")],
           loc="center", bbox_to_anchor=(0.53, 0.335), ncol=5, frameon=False, fontsize=6, handlelength=1.0, columnspacing=0.9, handletextpad=0.4)

# ---------- (b) four blocks of three faces
fig.text(0.005, 0.300, "(b)", fontsize=8, fontweight="bold")
bw, gapb = 0.235, 0.012
fw = (bw - 2 * 0.004) / 3
fh = fw * 7.1 / 6.4
for e, ex in enumerate(examples):
    x0 = 0.015 + e * (bw + gapb)
    y0 = 0.115
    fig.text(x0 + bw / 2, y0 + fh + 0.052, f"{EVENT_NAME[E.event_of(ex['video'])]}: {cap_name(ex['athlete'])}", ha="center", fontsize=6.3, fontweight="bold")
    for j, (img, lab) in enumerate(zip(ex["imgs"], ["Close-up near\nthe attempt", cap_name(ex["athlete"]), cap_name(ex["confused_with"])])):
        axf = fig.add_axes([x0 + j * (fw + 0.004), y0, fw, fh])
        axf.imshow(img)
        axf.set_xticks([])
        axf.set_yticks([])
        for s in axf.spines.values():
            s.set_linewidth(0.4 if j == 0 else 1.6)
            s.set_edgecolor("#333333" if j == 0 else (C_OWN if j == 1 else C_OTHER))
        axf.set_title(lab, fontsize=5.6, pad=1.5)
    for r, (model, s) in enumerate([("TransFace", ex["tf"]), ("ArcFace", ex["af"])]):
        y = y0 - 0.020 - r * 0.022
        fig.text(x0 + fw, y, f"{model}:", ha="right", fontsize=5.5, color="#333333")
        for j in (1, 2):
            win = s[j - 1] == max(s)
            fig.text(x0 + j * (fw + 0.004) + fw / 2, y, f"{s[j - 1]:.2f}", ha="center", fontsize=5.8,
                     fontweight="bold" if win else "normal", color=(C_OWN if j == 1 else C_OTHER) if win else "#555555")
fig.savefig(OUT, dpi=250)
E.save_json({"timelines": summary, "confusions": [{k: x for k, x in ex.items() if k != "imgs"} for ex in examples]}, "reel_comparison_examples.json")
print("written", OUT)
