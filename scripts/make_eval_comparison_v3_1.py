# make_eval_comparison_v3_1.py
"""Build eval_comparison_v3_1.md from the 4 M18 sealed v3.1 runs:
  - baseline                 (hybrid RRF top-12 + history, rerank OFF)
  - reranked_history (E1)    (TinyBERT rerank + page expansion + history)
  - reranked_cleanup (E2)    (E1 + LLM query cleanup)
  - agentic_v3_1     (E3)    (M14+M17 fixed AgentPipeline)

Reports correctness, Hit@12 book, windowed Page Hit@12 (+/-1, +/-3, exact),
faithfulness, disclosure/refusal accuracy, truncation rate, p50/p95 latency,
LLM calls/query, tokens/query, Wilson 95% CIs, exact two-sided McNemar tests
(E3 vs E1, E3 vs E2, E3 vs baseline), and the pre-committed decision rule.
"""

import json
import math
import os
import sys

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)

ARMS = [
    ("baseline", "eval_v3_1_baseline.json"),
    ("reranked_history_E1", "eval_v3_1_reranked.json"),
    ("reranked_cleanup_E2", "eval_v3_1_reranked_cleanup.json"),
    ("agentic_E3", "eval_v3_1_agentic.json"),
]
OUT_MD = "eval_comparison_v3_1.md"


def _pct(v):
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def _ci(ci):
    return "" if not ci else f" ({100.0*ci[0]:.1f}-{100.0*ci[1]:.1f}%)"


def _mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p-value for p=0.5.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _pair_mcnemar(run_a, run_b):
    map_a = {r["id"]: r for r in run_a["per_query"] if not r.get("expect_refusal")}
    map_b = {r["id"]: r for r in run_b["per_query"] if not r.get("expect_refusal")}
    a_only = b_only = both = neither = dropped = 0
    for qid in sorted(set(map_a) & set(map_b)):
        ca = (map_a[qid].get("judge") or {}).get("correctness")
        cb = (map_b[qid].get("judge") or {}).get("correctness")
        if ca is None or cb is None:
            dropped += 1
            continue
        ia, ib = int(bool(ca)), int(bool(cb))
        if ia == 1 and ib == 1:
            both += 1
        elif ia == 1 and ib == 0:
            a_only += 1
        elif ia == 0 and ib == 1:
            b_only += 1
        else:
            neither += 1
    p = _mcnemar_exact(a_only, b_only)
    return {"a_only": a_only, "b_only": b_only, "both": both,
            "neither": neither, "dropped": dropped, "p_exact": p}


def main():
    runs = {}
    for name, fn in ARMS:
        if not os.path.isfile(fn):
            raise SystemExit(f"missing {fn}")
        runs[name] = json.load(open(fn, encoding="utf-8"))

    # Count false disclosures on answerable queries
    def false_disc(d):
        return sum(
            1 for r in d["per_query"]
            if not r.get("expect_refusal")
            and ((r.get("judge") or {}).get("disclosed_not_in_books")
                 or (r.get("judge") or {}).get("refused"))
        )

    lines = [
        "# Milestone 18 -- Clean 4-Way Benchmark on `eval_test_v3.1.json`",
        "",
        "Gemini-only (0 LM Studio fallback), pinned judge "
        "`gemini-3.1-flash-lite`, M14 streaming recovery, M15 history + "
        "windowed Page Hit + truncation tracking, M16 audited `v3.1` "
        "(150 queries: 128 answerable, 22 refusals), M17 disclosure guard "
        "+ prompt tweaks.",
        "",
        "## Headline comparison",
        "",
        "| Metric | baseline | E1: reranked+hist | E2: reranked+cleanup | E3: agentic (M17) |",
        "|---|---:|---:|---:|---:|",
    ]

    def row(label, fn):
        vals = [fn(runs[n]["summary"], runs[n]) for n, _ in ARMS]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    row("Correctness (non-refusal)",
        lambda s, _: _pct(s.get("correctness_mean")) + _ci(s.get("correctness_mean_ci95")))
    row("Hit@12 book", lambda s, _: _pct(s.get("hit_at_12")))
    row("Page Hit@12 w1 (+/-1, primary)", lambda s, _: _pct(s.get("page_hit_at_12_w1")))
    row("Page Hit@12 w3 (+/-3, primary)", lambda s, _: _pct(s.get("page_hit_at_12_w3")))
    row("Page Hit@12 exact", lambda s, _: _pct(s.get("page_hit_at_12")))
    row("Faithfulness mean", lambda s, _: _pct(s.get("faithfulness_mean")))
    row("Refusal / disclosure accuracy", lambda s, _: _pct(s.get("refusal_accuracy")))
    row("False disclosures (of 128)", lambda s, d: str(false_disc(d)))
    row("Truncation rate", lambda s, _: _pct(s.get("truncation_rate")))
    row("LM Studio fallback queries", lambda s, _: str(s.get("n_fallback_queries", 0)))
    row("Judge unavailable", lambda s, _: str(s.get("n_judge_unavailable", 0)))
    row("Latency p50 / p95 (s)",
        lambda s, _: f"{s.get('latency_p50_s') or 0:.2f} / {s.get('latency_p95_s') or 0:.2f}")
    row("LLM calls / query", lambda s, _: f"{s.get('llm_calls_mean') or 0:.2f}")
    row("Total tokens / query",
        lambda s, _: f"{int(((s.get('tokens_total') or {}).get('total_tokens') or 0) / max(s.get('n_queries') or 1, 1))}")

    lines += ["", "## Exact McNemar tests (correctness, E3 vs others)", "",
              "| Comparison | E3 only | Other only | Both | Dropped | Exact p |",
              "|---|---:|---:|---:|---:|---:|"]
    mc = {}
    for other in ("baseline", "reranked_history_E1", "reranked_cleanup_E2"):
        r = _pair_mcnemar(runs["agentic_E3"], runs[other])
        mc[other] = r
        lines.append(
            f"| E3 vs `{other}` | {r['a_only']} | {r['b_only']} | "
            f"{r['both']} | {r['dropped']} | {r['p_exact']:.4f} |"
        )

    e1_c = runs["reranked_history_E1"]["summary"].get("correctness_mean") or 0.0
    e2_c = runs["reranked_cleanup_E2"]["summary"].get("correctness_mean") or 0.0
    e3_c = runs["agentic_E3"]["summary"].get("correctness_mean") or 0.0
    p_e1 = mc["reranked_history_E1"]["p_exact"]
    p_e2 = mc["reranked_cleanup_E2"]["p_exact"]
    e3_wins_sig = (e3_c > e1_c and p_e1 < 0.05) and (e3_c > e2_c and p_e2 < 0.05)

    decision = (
        "**PROMOTE `agentic_E3` to default** (statistically significant "
        "correctness gain over both E1 and E2 at p < 0.05)."
        if e3_wins_sig else
        "**KEEP `reranked + history` (E1) as default** (or E2 if cleanup "
        "clearly helps); `agentic_E3` remains available via `--mode agentic` "
        "because its correctness delta over E1/E2 is NOT statistically "
        "significant at p < 0.05."
    )
    lines += ["", "## Default-config decision", "", decision, ""]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[ OK ] wrote {OUT_MD}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
