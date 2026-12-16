"""
Compare a vision-language model and a diffusion teacher on matching questions.

For each item we have:
  - mllm_pred  in {yes, no}
  - sd_pred    in {yes, no}
  - gold       in {yes, no}

We bucket each item into a 2x2 cell:

                | SD correct  | SD wrong
  --------------+-------------+-----------
   MLLM correct |     A       |    B
   MLLM wrong   |     C       |    D

Cell C counts cases where the teacher could correct a model error.
Its fraction is an upper bound for a selector that can only choose between
the two answers. The table does not measure the gain of a trained selector.

Inputs: two JSONL prediction files, each with `image_id`, `question`, `pred`,
`gold` (optional `axis`). We join on (image_id, question).

Outputs:
  - prints the 2x2 table, marginals, McNemar p-value
  - dumps a per-item joined JSONL to outputs/<tag>/joined.jsonl
  - dumps a CSV summary
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import output_path  # noqa: E402


def load_predictions(path: Path) -> Dict[Tuple[int, str], dict]:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (int(r["image_id"]), r["question"])
            out[key] = r
    return out


def mcnemar_p_value(b: int, c: int) -> float:
    """Exact binomial McNemar test (two-sided) on discordant counts (b, c).
    Implemented inline so we don't drag in scipy.
    """
    n = b + c
    if n == 0:
        return 1.0
    x = min(b, c)
    # binomial cdf at x with n, p=0.5 -> two-sided -> *2
    from math import comb
    cdf = 0.0
    for k in range(0, x + 1):
        cdf += comb(n, k) * (0.5 ** n)
    p = min(1.0, 2.0 * cdf)
    return p


def image_clustered_bootstrap(
    rows: list,
    stat_fn,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple:
    """Bootstrap a statistic with resampling at the IMAGE level (not the
    question level), because questions from the same image are correlated
    (questions from the same image are correlated; effective N ~ #images,
    not #questions).

    rows: list of dicts each having at least 'image_id' and whatever stat_fn needs.
    stat_fn: callable(list_of_rows) -> float.
    Returns (point_estimate, lo95, hi95).
    """
    import random as _random
    rng = _random.Random(seed)

    # group rows by image
    by_img: dict = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    img_ids = list(by_img.keys())
    n_img = len(img_ids)
    if n_img == 0:
        return float("nan"), float("nan"), float("nan")

    point = stat_fn(rows)
    boots = []
    for _ in range(n_boot):
        sampled_rows = []
        for _i in range(n_img):
            img = img_ids[rng.randrange(n_img)]
            sampled_rows.extend(by_img[img])
        boots.append(stat_fn(sampled_rows))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1] if len(boots) > 1 else boots[-1]
    return point, lo, hi


def _acc(rows, who):
    """Accuracy of predictor `who` ('mllm'|'sd') over rows."""
    if not rows:
        return float("nan")
    key = "mllm_correct" if who == "mllm" else "sd_correct"
    return sum(1 for r in rows if r[key]) / len(rows)


def _majority_baselines(rows) -> dict:
    """always-yes / always-no accuracy + yes/no acc split, to expose label bias."""
    n = len(rows)
    if n == 0:
        return {}
    golds = [r["gold"] for r in rows]
    n_yes = sum(1 for g in golds if g == "yes")
    n_no = n - n_yes
    return {
        "always_yes_acc": n_yes / n,
        "always_no_acc": n_no / n,
        "n_yes": n_yes,
        "n_no": n_no,
    }


def _acc_by_gold(rows, who) -> dict:
    """Split a predictor's accuracy by gold label (guards against yes-bias)."""
    key = "mllm_correct" if who == "mllm" else "sd_correct"
    yes_rows = [r for r in rows if r["gold"] == "yes"]
    no_rows = [r for r in rows if r["gold"] == "no"]
    return {
        "yes_acc": (sum(1 for r in yes_rows if r[key]) / len(yes_rows)) if yes_rows else float("nan"),
        "no_acc": (sum(1 for r in no_rows if r[key]) / len(no_rows)) if no_rows else float("nan"),
    }


def analyze(
    mllm_path: Path,
    sd_path: Path,
    out_tag: str = "pilot_2x2",
) -> dict:
    mllm = load_predictions(mllm_path)
    sd = load_predictions(sd_path)
    keys = sorted(set(mllm) & set(sd))
    if not keys:
        raise RuntimeError("no overlapping (image_id, question) keys; check inputs")

    A = B = C = D = 0
    by_axis = defaultdict(lambda: [0, 0, 0, 0])  # [A,B,C,D]
    rows = []
    for k in keys:
        m = mllm[k]
        s = sd[k]
        gold = m["gold"]
        if gold != s["gold"]:
            raise RuntimeError(f"gold mismatch for key={k}: mllm={gold} sd={s['gold']}")
        m_ok = m["pred"] == gold
        s_ok = s["pred"] == gold
        cell = "A" if m_ok and s_ok else "B" if m_ok else "C" if s_ok else "D"
        if cell == "A": A += 1
        elif cell == "B": B += 1
        elif cell == "C": C += 1
        else: D += 1
        axis = m.get("axis", "?")
        idx = "ABCD".index(cell)
        by_axis[axis][idx] += 1
        rows.append({
            "image_id": k[0],
            "question": k[1],
            "axis": axis,
            "gold": gold,
            "mllm_pred": m["pred"],
            "sd_pred": s["pred"],
            "mllm_correct": m_ok,
            "sd_correct": s_ok,
            "cell": cell,
        })

    n = A + B + C + D

    # image-clustered bootstrap CIs for the headline accuracies + headroom
    n_images = len({r["image_id"] for r in rows})
    mllm_pt, mllm_lo, mllm_hi = image_clustered_bootstrap(rows, lambda rs: _acc(rs, "mllm"))
    sd_pt, sd_lo, sd_hi = image_clustered_bootstrap(rows, lambda rs: _acc(rs, "sd"))
    head_pt, head_lo, head_hi = image_clustered_bootstrap(
        rows, lambda rs: (sum(1 for r in rs if r["cell"] == "C") / len(rs)) if rs else float("nan")
    )

    summary = {
        "n": n,
        "n_images": n_images,
        "mllm_acc": (A + B) / max(n, 1),
        "sd_acc":   (A + C) / max(n, 1),
        "cells": {"A": A, "B": B, "C": C, "D": D},
        "headroom_C_frac": C / max(n, 1),
        "mcnemar_p": mcnemar_p_value(B, C),
        "clustered_bootstrap_ci95": {
            "note": "resampled at image level (effective N ~ #images, not #questions)",
            "mllm_acc": [mllm_lo, mllm_hi],
            "sd_acc": [sd_lo, sd_hi],
            "headroom_C_frac": [head_lo, head_hi],
        },
        "majority_baselines": _majority_baselines(rows),
        "mllm_acc_by_gold": _acc_by_gold(rows, "mllm"),
        "sd_acc_by_gold": _acc_by_gold(rows, "sd"),
        "per_axis": {
            ax: {
                "n": sum(v),
                "A": v[0], "B": v[1], "C": v[2], "D": v[3],
                "mllm_acc": (v[0] + v[1]) / max(sum(v), 1),
                "sd_acc":   (v[0] + v[2]) / max(sum(v), 1),
                "headroom_C_frac": v[2] / max(sum(v), 1),
            } for ax, v in by_axis.items()
        },
    }

    out_dir = output_path(out_tag, "summary.json").parent
    with open(output_path(out_tag, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(output_path(out_tag, "joined.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(output_path(out_tag, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        f.write(f"n,{n}\n")
        f.write(f"mllm_acc,{summary['mllm_acc']:.4f}\n")
        f.write(f"sd_acc,{summary['sd_acc']:.4f}\n")
        f.write(f"A_both_correct,{A}\n")
        f.write(f"B_mllm_only,{B}\n")
        f.write(f"C_sd_only,{C}\n")
        f.write(f"D_both_wrong,{D}\n")
        f.write(f"headroom_C_frac,{summary['headroom_C_frac']:.4f}\n")
        f.write(f"mcnemar_p,{summary['mcnemar_p']:.4g}\n")

    print(f"\n2x2 contingency on {n} items ({n_images} images)")
    print(f"                | SD correct ({A+C})  | SD wrong ({B+D})")
    print(f"  MLLM correct  |     A={A:5d}      |    B={B:5d}")
    print(f"  MLLM wrong    |     C={C:5d}      |    D={D:5d}")
    print(f"\nMLLM acc = {(A+B)/n:.4f}  [95% CI by image {mllm_lo:.4f}, {mllm_hi:.4f}]")
    print(f"SD   acc = {(A+C)/n:.4f}  [95% CI by image {sd_lo:.4f}, {sd_hi:.4f}]")
    print(f"Only SD correct (cell C) = {C/n:.4f}  ({C}/{n})  [CI {head_lo:.4f}, {head_hi:.4f}]")
    print(f"McNemar exact two-sided p = {summary['mcnemar_p']:.4g}")
    mb = summary["majority_baselines"]
    if mb:
        print(f"always-yes acc = {mb['always_yes_acc']:.4f}  always-no acc = {mb['always_no_acc']:.4f}")
    print(f"\nwrote {out_dir}")
    return summary


# ----- self-check ---------------------------------------------------------


def _self_check():
    # synthetic: 4 items, one in each cell
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        m_p = td / "mllm.jsonl"
        s_p = td / "sd.jsonl"
        items = [
            # both correct (A)
            (1, "q1", "yes", "yes", "yes"),
            # mllm only (B)
            (2, "q2", "yes", "no", "yes"),
            # sd only (C)
            (3, "q3", "no", "yes", "yes"),
            # both wrong (D)
            (4, "q4", "no", "no", "yes"),
        ]
        with open(m_p, "w") as f, open(s_p, "w") as g:
            for iid, q, mp, sp, gold in items:
                f.write(json.dumps({"image_id": iid, "question": q, "pred": mp, "gold": gold, "axis": "horizontal"}) + "\n")
                g.write(json.dumps({"image_id": iid, "question": q, "pred": sp, "gold": gold, "axis": "horizontal"}) + "\n")
        s = analyze(m_p, s_p, out_tag="_selftest")
        assert s["cells"] == {"A":1, "B":1, "C":1, "D":1}, s
        assert abs(s["mllm_acc"] - 0.5) < 1e-6, s
        assert abs(s["sd_acc"] - 0.5) < 1e-6, s
    # cleanup the test outputs we wrote
    import shutil
    sel = output_path("_selftest", "summary.json").parent
    if sel.exists():
        shutil.rmtree(sel, ignore_errors=True)
    # mcnemar p known cases
    assert mcnemar_p_value(0, 0) == 1.0
    assert 0.0 < mcnemar_p_value(1, 9) < 0.05  # 1 vs 9 should be sig
    print("Analysis checks passed on four synthetic examples. No model outputs were used.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Compare matching questions and bootstrap accuracy by image.",
        epilog="Pass both JSONL files to compare predictions. Each row needs image_id, question, gold and pred. "
               "Omitting either file runs only the built-in checks.",
    )
    ap.add_argument("--mllm", help="Vision-language model predictions (JSONL)")
    ap.add_argument("--sd", help="Diffusion teacher predictions (JSONL)")
    ap.add_argument("--tag", default="pilot_2x2",
                    help="Write joined rows and summaries under outputs/TAG (default %(default)s).")
    ap.add_argument("--selftest", action="store_true",
                    help="Use four synthetic examples instead of the supplied files.")
    args = ap.parse_args()
    if args.selftest or not (args.mllm and args.sd):
        _self_check()
    else:
        analyze(Path(args.mllm), Path(args.sd), out_tag=args.tag)
