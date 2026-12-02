"""Where does the non-highlight and other-athlete time of the reels come from? (R2, reviewer 1)

For the main configurations, the reel time of every target is split into
  * own highlights (purity),
  * uncertainty bands (the 15/30-frame tolerance around every highlight),
  * non-highlight footage within NEAR seconds of one of the target's own highlights
    (preparation before the attempt or reaction after it),
  * remaining non-highlight footage,
  * highlights of other athletes, separated into time inside clips that also overlap one of
    the target's own highlights (a clip that spans two consecutive attempts) and time inside
    clips that do not overlap any own highlight (misassigned clips).
Shares pool the targets of each video and are averaged over videos, as in reel_quality.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pvs_eval as E
from reel_quality import overlap

CONFIGS = [("QD-DETR", "transface", "SEQ", True), ("SportCLIP", "transface", "SEQ", True),
           ("QD-DETR", "transface", "INS", True), ("SportCLIP", "transface", "INS", True)]
NEARS = [5.0, 10.0]


def breakdown(video, segments, labels, near):
    gt = E.load_gt(video)
    timeline = E.load_timeline(video)
    nhl = [(s, e) for kind, s, e in timeline if kind == "NHL"]
    un = [(s, e) for kind, s, e in timeline if kind == "UN"]
    acc = dict(reel=0.0, own=0.0, un=0.0, near=0.0, far=0.0, other_shared=0.0, other_misassigned=0.0)
    for athlete in sorted({g["athlete"] for g in gt}):
        own = [(g["start"], g["end"]) for g in gt if g["athlete"] == athlete]
        other = [(g["start"], g["end"]) for g in gt if g["athlete"] != athlete]
        halo = [(s - near, e + near) for s, e in own]
        for c, lab in zip(segments, labels):
            if lab != athlete:
                continue
            acc["reel"] += c[1] - c[0]
            acc["own"] += sum(overlap(c, g) for g in own)
            acc["un"] += sum(overlap(c, g) for g in un)
            for s, e in nhl:  # split each non-highlight piece of the clip into near/far parts
                a, b = max(c[0], s), min(c[1], e)
                if b <= a:
                    continue
                pts = sorted({a, b} | {x for h in halo for x in h if a < x < b})
                for x0, x1 in zip(pts[:-1], pts[1:]):
                    mid = (x0 + x1) / 2
                    acc["near" if any(h0 <= mid <= h1 for h0, h1 in halo) else "far"] += x1 - x0
            o = sum(overlap(c, g) for g in other)
            acc["other_shared" if any(overlap(c, g) > 0 for g in own) else "other_misassigned"] += o
    r = max(acc.pop("reel"), 1e-9)
    return {k: v / r for k, v in acc.items()}


if __name__ == "__main__":
    out = {}
    for src, model, method, upd in CONFIGS:
        key = f"{src}|{model}|{method}|{'upd' if upd else 'orig'}"
        runs = {v: E.run_pvs(v, src, model, method, upd) for v in E.VIDEOS}
        out[key] = {}
        for near in NEARS:
            per = {v: breakdown(v, *runs[v], near) for v in E.VIDEOS}
            out[key][str(near)] = {k: float(np.mean([per[v][k] for v in E.VIDEOS])) for k in per[E.VIDEOS[0]]}
            print(f"{key:30s} near {near:4.1f}s " + " ".join(f"{k} {100 * x:.1f}" for k, x in out[key][str(near)].items()), flush=True)
    E.save_json(out, "reel_breakdown.json")
