# m15_rejudge_and_tier_check.py
"""Milestone 15:
  1. Re-judge the 5 previously dropped McNemar pairs from M13
     (v3-007 vs reranked; v3-032, v3-092, v3-096, v3-109 vs baseline)
     with M15's hardened, pinned gemini-3.1-flash-lite judge.
  2. Cross-tier judge agreement check: re-judge a seeded 50-item sample
     of eval_v3_agentic.json with a higher Gemini tier
     (gemini-3.5-flash) vs the stored gemini-3.1-flash-lite verdicts.

Writes m15_judge_audit.json. ASCII-only output.
"""

import json
import os
import random
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import eval as eval_mod  # noqa: E402
import rag_pipeline  # noqa: E402

DROPPED = [
    ("eval_v3_baseline.json", "v3-032"),
    ("eval_v3_baseline.json", "v3-092"),
    ("eval_v3_baseline.json", "v3-096"),
    ("eval_v3_baseline.json", "v3-109"),
    ("eval_v3_reranked.json", "v3-007"),
]
PINNED_JUDGE = "gemini-3.1-flash-lite"
HIGHER_TIER_CANDIDATES = ["gemini-3.5-flash-lite"]
OUT_PATH = os.path.join(BASE_DIR, "m15_judge_audit.json")


def _pick_second_judge():
    import gemini_client
    for m in HIGHER_TIER_CANDIDATES:
        try:
            r = gemini_client.gemini_generate(
                "Reply with OK", m, max_output_tokens=512, pin_model=True)
            if r.get("text"):
                print(f"[INFO] selected second judge: {m}", flush=True)
                return m
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] second judge candidate {m} unavailable: "
                  f"{_ascii(exc)[:100]}", flush=True)
    return HIGHER_TIER_CANDIDATES[-1]


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def main():
    entries = {e["id"]: e for e in json.load(open("eval_test_v3.json", encoding="utf-8"))}
    runs = {
        fn: {r["id"]: r for r in json.load(open(fn, encoding="utf-8"))["per_query"]}
        for fn in ("eval_v3_baseline.json", "eval_v3_reranked.json", "eval_v3_agentic.json")
    }
    rag_pipeline.load_index_if_exists()
    import config
    config.RERANK_ENABLED = True
    config.EXPANSION_ENABLED = True

    def get_ctx(entry, run_name):
        # Reconstruct approximate retrieval context for the stored run.
        old_r = config.RERANK_ENABLED
        old_e = config.EXPANSION_ENABLED
        try:
            if "baseline" in run_name:
                config.RERANK_ENABLED = False
                config.EXPANSION_ENABLED = False
            else:
                config.RERANK_ENABLED = True
                config.EXPANSION_ENABLED = True
            return rag_pipeline.hybrid_search(
                entry["question"], k=12, mode=config.DEFAULT_SEARCH_MODE)
        finally:
            config.RERANK_ENABLED = old_r
            config.EXPANSION_ENABLED = old_e

    # 1. Re-judge 5 dropped pairs
    print("=== 1. Re-judging 5 dropped McNemar pairs ===", flush=True)
    rejudged = []
    for run_fn, qid in DROPPED:
        entry = entries[qid]
        rec = runs[run_fn][qid]
        ctx = get_ctx(entry, run_fn)
        try:
            v = eval_mod.judge_answer(
                entry, ctx, rec["answer"], PINNED_JUDGE, pin_judge=True)
            row = {"run": run_fn, "id": qid, "ok": True,
                   "correctness": v.get("correctness"),
                   "faithfulness": v.get("faithfulness"),
                   "refused": v.get("refused"),
                   "judge_model": v.get("judge_model"),
                   "notes": v.get("notes")}
            print(f"  [OK] {run_fn} {qid}: corr={row['correctness']} "
                  f"faith={row['faithfulness']} model={row['judge_model']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            row = {"run": run_fn, "id": qid, "ok": False, "error": _ascii(exc)[:200]}
            print(f"  [ERR] {run_fn} {qid}: {_ascii(exc)[:140]}", flush=True)
        rejudged.append(row)

    # 2. 50-item cross-model/tier agreement check vs stored lite verdicts
    second_judge = _pick_second_judge()
    print(f"\n=== 2. Cross-model check: {second_judge} vs {PINNED_JUDGE} (n=50) ===",
          flush=True)
    ag_scored = [
        r for r in runs["eval_v3_agentic.json"].values()
        if not r.get("expect_refusal")
        and (r.get("judge") or {}).get("correctness") is not None
    ]
    rng = random.Random(42)
    sample = rng.sample(ag_scored, min(50, len(ag_scored)))
    tier_rows = []
    agree = 0
    compared = 0
    tp = fp = fn = tn = 0
    for idx, rec in enumerate(sample, start=1):
        qid = rec["id"]
        entry = entries[qid]
        old_c = int(bool(rec["judge"]["correctness"]))
        ctx = get_ctx(entry, "eval_v3_reranked.json")
        try:
            v = eval_mod.judge_answer(
                entry, ctx, rec["answer"], second_judge,
                pin_judge=True, max_retries=1)
            new_c = int(bool(v.get("correctness")))
            compared += 1
            if new_c == old_c:
                agree += 1
            if old_c == 1 and new_c == 1:
                tp += 1
            elif old_c == 1 and new_c == 0:
                fp += 1
            elif old_c == 0 and new_c == 1:
                fn += 1
            else:
                tn += 1
            tier_rows.append({"id": qid, "lite_corr": old_c, "flash_corr": new_c,
                              "agree": new_c == old_c,
                              "judge_model": v.get("judge_model"),
                              "notes": v.get("notes")})
            if idx % 10 == 0 or new_c != old_c:
                print(f"  [{idx}/50] {qid} lite={old_c} flash={new_c} "
                      f"agree={agree}/{compared}", flush=True)
        except Exception as exc:  # noqa: BLE001
            tier_rows.append({"id": qid, "lite_corr": old_c, "error": _ascii(exc)[:180]})
            print(f"  [{idx}/50] {qid} ERR: {_ascii(exc)[:100]}", flush=True)
            if idx >= 5 and compared == 0:
                print("  [STOP] higher tier unavailable on all first 5 items", flush=True)
                break

    out = {
        "dropped_rejudge": rejudged,
        "dropped_ok": sum(1 for r in rejudged if r.get("ok")),
        "tier_check": {
            "primary_judge": PINNED_JUDGE,
            "higher_tier_judge": second_judge,
            "compared": compared,
            "agree": agree,
            "agreement_pct": round(100.0 * agree / compared, 2) if compared else None,
            "confusion": {"lite1_flash1": tp, "lite1_flash0": fp,
                          "lite0_flash1": fn, "lite0_flash0": tn},
            "rows": tier_rows,
        },
    }
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), indent=2)
    print(f"\n[DONE] dropped_ok={out['dropped_ok']}/5  "
          f"tier_agree={agree}/{compared} "
          f"({out['tier_check']['agreement_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
