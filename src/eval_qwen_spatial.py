"""
Run Qwen2.5-VL-3B over the full spatial_eval.jsonl, save predictions to JSONL.

Each output line:
    {
      "image_id", "file_name", "axis",
      "asked_relation", "true_relation",
      "question", "gold",
      "raw_answer",       # full decoded text
      "pred",             # 'yes' | 'no' | 'unparseable'
      "p_yes",            # prob mass on 'yes' tokens at first generated step
      "p_no",             #  ditto for 'no'
      "elapsed_s"
    }

Designed for resumability: skips items already in --out unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import output_path  # noqa: E402
from src.data_loader import load_spatial_eval, SpatialItem  # noqa: E402
from src.load_qwen import load_qwen, build_inputs  # noqa: E402


YES_NO_RE = ("yes", "no")


def _yes_no_token_ids(processor) -> tuple[list[int], list[int]]:
    """Return (yes_ids, no_ids) covering common variants the model might emit first."""
    tok = processor.tokenizer
    yes_variants = ["yes", "Yes", "YES", " yes", " Yes", " YES"]
    no_variants = ["no", "No", "NO", " no", " No", " NO"]

    def collect(words):
        ids = []
        for w in words:
            enc = tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        return list(dict.fromkeys(ids))

    return collect(yes_variants), collect(no_variants)


def parse_yes_no(text: str) -> str:
    t = text.strip().lower()
    if t.startswith("yes") or " yes" in f" {t}":
        return "yes"
    if t.startswith("no") or " no" in f" {t}":
        return "no"
    return "unparseable"


@torch.no_grad()
def run_one(bundle, item: SpatialItem, yes_ids, no_ids, max_image_side=768):
    inputs, _ = build_inputs(bundle, item.image_path, item.question, max_image_side=max_image_side)

    # 1) read first-step yes/no probabilities (greedy logits at step 1).
    out = bundle.model(**inputs, use_cache=True)
    logits = out.logits[:, -1, :]            # (1, vocab)
    probs = torch.softmax(logits.float(), dim=-1)[0]
    p_yes = float(probs[yes_ids].sum().item()) if yes_ids else float("nan")
    p_no = float(probs[no_ids].sum().item()) if no_ids else float("nan")

    # 2) deterministic short generation for the raw answer.
    gen = bundle.model.generate(
        **inputs, max_new_tokens=8, do_sample=False, temperature=1.0
    )
    in_len = inputs["input_ids"].shape[1]
    raw = bundle.processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0]
    pred = parse_yes_no(raw)
    if pred == "unparseable":
        # fall back to logit comparison
        pred = "yes" if p_yes >= p_no else "no"
    return raw.strip(), pred, p_yes, p_no


def main():
    ap = argparse.ArgumentParser(description="Run Qwen2.5-VL on yes/no questions, skipping entries already saved.")
    ap.add_argument("--mode", default="auto", choices=["auto", "bf16", "fp16", "int4"],
                    help="Model precision (default auto).")
    ap.add_argument("--out", default="qwen25vl_3b/spatial_eval_pred.jsonl",
                    help="Prediction file relative to outputs/ (default %(default)s).")
    ap.add_argument("--limit", type=int, default=0, help="Use the first N questions (default 0 for all).")
    ap.add_argument("--max_image_side", type=int, default=768,
                    help="Maximum image side in pixels (default 768).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Replace the existing prediction file instead of resuming.")
    ap.add_argument("--log_every", type=int, default=20,
                    help="Print progress every N new predictions (default 20).")
    args = ap.parse_args()

    out_p = output_path(args.out)
    done_keys: set[tuple[int, str]] = set()
    if out_p.exists() and not args.overwrite:
        with open(out_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                done_keys.add((r["image_id"], r["question"]))
        print(f"[resume] already have {len(done_keys)} predictions in {out_p}")

    items = load_spatial_eval(limit=args.limit if args.limit > 0 else None)
    print(f"[run] {len(items)} items total, {len(done_keys)} already done")

    bundle = load_qwen(mode=args.mode)
    yes_ids, no_ids = _yes_no_token_ids(bundle.processor)
    print(f"[run] yes_ids={yes_ids[:6]}... no_ids={no_ids[:6]}...")

    correct = 0
    n = 0
    t_start = time.time()
    mode = "a" if (out_p.exists() and not args.overwrite) else "w"
    with open(out_p, mode, encoding="utf-8") as fout:
        for i, it in enumerate(items):
            key = (it.image_id, it.question)
            if key in done_keys:
                continue
            t0 = time.time()
            try:
                raw, pred, p_yes, p_no = run_one(
                    bundle, it, yes_ids, no_ids, max_image_side=args.max_image_side
                )
            except Exception as e:
                print(f"[err] item {i} ({it.image_id}): {e}")
                continue
            elapsed = time.time() - t0
            row = {
                "image_id": it.image_id,
                "file_name": it.file_name,
                "axis": it.axis,
                "asked_relation": it.asked_relation,
                "true_relation": it.true_relation,
                "question": it.question,
                "gold": it.gold,
                "raw_answer": raw,
                "pred": pred,
                "p_yes": p_yes,
                "p_no": p_no,
                "elapsed_s": round(elapsed, 3),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if pred == it.gold:
                correct += 1
            if n % args.log_every == 0:
                rate = correct / max(n, 1)
                avg = (time.time() - t_start) / max(n, 1)
                eta_min = (len(items) - len(done_keys) - n) * avg / 60.0
                print(
                    f"  [{n}/{len(items)-len(done_keys)}] acc={rate:.3f} "
                    f"avg={avg:.2f}s eta~{eta_min:.1f}min"
                )

    print(f"[done] new={n} acc_partial={correct/max(n,1):.3f} -> {out_p}")
    bundle.free()


if __name__ == "__main__":
    main()
