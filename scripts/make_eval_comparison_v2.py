# make_eval_comparison_v2.py
"""Milestone 9: build eval_comparison_v2.md from the sealed v2 benchmark.

Reads eval_v2_baseline.json (unfiltered hybrid RRF, rerank off),
eval_v2_m3.json (M3 reranker + page expansion) and
eval_v2_agentic.json (M8 AgentPipeline) and writes a markdown comparison
with Wilson 95% CIs and full per-category tables.

Usage:  python scripts/make_eval_comparison_v2.py
"""

import json
import math
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

RUNS = [
    ("baseline_v2", "eval_v2_baseline.json",
     "M2-style unfiltered hybrid RRF (rerank OFF)"),
    ("m3_reranked", "eval_v2_m3.json",
     "M3 cross-encoder rerank + page expansion"),
    ("v2_agentic", "eval_v2_agentic.json", "M8 AgentPipeline (pooled gating)"),
]

# Gate-relevant categories for the Milestone-9 A/B decision.
GATE_CATEGORIES = ["higher_from_lower_profile", "cross_grade", "cross_subject",
                   "multi_turn", "refusal"]


def _load(name):
    with open(os.path.join(BASE_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def _fmt(v, pct=False, nd=3):
    if v is None:
        return "n/a"
    if pct:
        return f"{v * 100:.1f}%"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _cat_metric(data, cat, field):
    rows = [r for r in data.get("per_query", []) if r.get("category") == cat]
    if not rows:
        return None
    if field == "correctness":
        vals = [(r.get("judge") or {}).get("correctness") for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    if field == "faithfulness":
        vals = [(r.get("judge") or {}).get("faithfulness") for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    if field == "refusal_accuracy":
        vals = [r.get("refusal_correct") for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None
    if field == "hit_at_5":
        vals = [r.get("hit_at_5") for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(1 for v in vals if v) / len(vals) if vals else None
    return None


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value for discordant pair counts.

    ``b`` = queries correct under system A but wrong under B;
    ``c`` = queries correct under B but wrong under A. Under the null the
    discordants split 50/50, so p = 2 * P(X <= min(b,c)) for
    X ~ Binomial(b+c, 0.5), capped at 1.0. Returns None when b + c == 0.
    """
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def _paired_correctness(d1, d2):
    """Join two run dicts on query id; return per-id correctness pairs
    (c1, c2) for non-refusal queries where both judges scored."""
    m2 = {r.get("id"): r for r in d2.get("per_query", [])}
    pairs = []
    for r1 in d1.get("per_query", []):
        if r1.get("expect_refusal"):
            continue
        r2 = m2.get(r1.get("id"))
        if r2 is None or r2.get("expect_refusal"):
            continue
        c1 = (r1.get("judge") or {}).get("correctness")
        c2 = (r2.get("judge") or {}).get("correctness")
        if c1 is None or c2 is None:
            continue
        pairs.append((bool(c1), bool(c2)))
    return pairs


def main():
    data = {tag: _load(fn) for tag, fn, _d in RUNS}

    # Dynamic category list from the sealed eval set order.
    cats = []
    for tag, _fn, _d in RUNS:
        for r in data[tag].get("per_query", []):
            c = r.get("category", "")
            if c and c not in cats:
                cats.append(c)

    lines = []
    # Report the judge/generator models actually recorded per query
    # (Gemini quota failover means the requested model may differ).
    def _models(tag, field):
        seen = []
        for r in data[tag].get("per_query", []):
            if field == "judge":
                m = (r.get("judge") or {}).get("judge_model")
            else:
                m = r.get("generator_model")
            if m and m not in seen:
                seen.append(m)
        return ", ".join(seen) if seen else "n/a"

    judge_models = "; ".join(
        f"{tag}={_models(tag, 'judge')}" for tag, _fn, _d in RUNS)
    gen_models = "; ".join(
        f"{tag}={_models(tag, 'gen')}" for tag, _fn, _d in RUNS)

    lines.append("# Eval Comparison v2 - Milestone 9 Sealed Benchmark")
    lines.append("")
    lines.append("Frozen held-out set: `eval_test_v2.json` (47 queries, "
                 "sealed; zero overlap with `eval_tune_v2.json`, zero Maths "
                 "answerable queries, 6 refusal queries). Requested "
                 "generator `gemini-3.5-flash-lite`, requested judge "
                 "`gemini-3.5-flash`; actual models used per run are listed "
                 "below (quota failover can downgrade to flash-lite). "
                 "No thresholds were tuned on this set.")
    lines.append("")
    lines.append(f"- Judge models: {judge_models}")
    lines.append(f"- Generator models: {gen_models}")
    lines.append("")
    lines.append("| Run | Pipeline |")
    lines.append("|---|---|")
    for tag, _fn, d in RUNS:
        lines.append(f"| `{tag}` | {d} |")
    lines.append("")

    def cell(tag, getter, pct=False, nd=3):
        v = getter(data[tag]["summary"])
        return "n/a" if v is None else _fmt(v, pct=pct, nd=nd)

    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| Metric | baseline_v2 | m3_reranked | v2_agentic |")
    lines.append("|---|---|---|---|")
    rows = [
        ("Hit@5 (non-refusal)", lambda s: s.get("hit_at_5"), True),
        ("Hit@10 (non-refusal)", lambda s: s.get("hit_at_10"), True),
        ("Page Hit@5 (non-refusal)", lambda s: s.get("page_hit_at_5"), True),
        ("Page Hit@10 (non-refusal)", lambda s: s.get("page_hit_at_10"), True),
        ("Faithfulness (mean)", lambda s: s.get("faithfulness_mean"), True),
        ("Correctness (mean)", lambda s: s.get("correctness_mean"), True),
        ("Refusal accuracy", lambda s: s.get("refusal_accuracy"), True),
        ("p50 TTFT (s, answer stream)", lambda s: s.get("ttft_p50_s"), False),
        ("p50 e2e TTFT (s, incl. routing)",
         lambda s: s.get("e2e_ttft_p50_s"), False),
        ("p95 total latency (s)", lambda s: s.get("latency_p95_s"), False),
        ("p50 total latency (s)", lambda s: s.get("latency_p50_s"), False),
        ("LLM calls / query (mean)", lambda s: s.get("llm_calls_mean"), False),
        ("LLM calls (total)", lambda s: s.get("llm_calls_total"), False),
        ("Total tokens",
         lambda s: (s.get("tokens_total") or {}).get("total_tokens"), False),
        ("LM Studio fallback queries",
         lambda s: s.get("n_fallback_queries"), False),
    ]
    for label, getter, pct in rows:
        lines.append("| " + label + " | " + " | ".join(
            cell(tag, getter, pct=pct) for tag, _fn, _d in RUNS) + " |")
    lines.append("")
    lines.append("Notes: TTFT/LLM-call/token metrics are populated only by "
                 "the agentic run; the RAG runs make a single non-streamed "
                 "generation call. `baseline_v2` ran with "
                 "`RERANK_ENABLED=False` (unfiltered hybrid RRF).")
    lines.append("")

    # ── Wilson 95% CIs ───────────────────────────────────────────────
    lines.append("## Proportion metrics - Wilson 95% CI")
    lines.append("")
    lines.append("Cells show `value [lo-hi]` (Wilson score 95% CI).")
    lines.append("")
    lines.append("| Metric | baseline_v2 | m3_reranked | v2_agentic |")
    lines.append("|---|---|---|---|")

    def ci_cell(tag, key):
        s = data[tag]["summary"]
        v = s.get(key)
        ci = s.get(key + "_ci95")
        if v is None:
            return "n/a"
        base = _fmt(v, pct=True)
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and \
                ci[0] is not None:
            return f"{base} [{ci[0] * 100:.1f}-{ci[1] * 100:.1f}]"
        return base

    for key, label in [
        ("hit_at_5", "Hit@5 (non-refusal)"),
        ("hit_at_10", "Hit@10 (non-refusal)"),
        ("page_hit_at_5", "Page Hit@5 (non-refusal)"),
        ("page_hit_at_10", "Page Hit@10 (non-refusal)"),
        ("faithfulness_mean", "Faithfulness (claim-pooled)"),
        ("correctness_mean", "Correctness (mean)"),
        ("refusal_accuracy", "Refusal accuracy"),
    ]:
        lines.append("| " + label + " | " + " | ".join(
            ci_cell(tag, key) for tag, _fn, _d in RUNS) + " |")
    lines.append("")

    # ── McNemar exact paired test (correctness, non-refusal queries) ──
    lines.append("## Paired significance - McNemar exact test")
    lines.append("")
    lines.append("Discordant pairs on per-query judge correctness "
                 "(non-refusal queries): `b` = agentic correct / other "
                 "wrong, `c` = other correct / agentic wrong. p is the "
                 "exact two-sided binomial p-value under p=0.5.")
    lines.append("")
    lines.append("| Comparison | n pairs | b | c | McNemar p |")
    lines.append("|---|---|---|---|---|")
    for other_tag in ("baseline_v2", "m3_reranked"):
        pairs = _paired_correctness(data["v2_agentic"], data[other_tag])
        b = sum(1 for a, o in pairs if a and not o)
        c = sum(1 for a, o in pairs if o and not a)
        p = mcnemar_exact(b, c)
        lines.append("| v2_agentic vs {} | {} | {} | {} | {} |".format(
            other_tag, len(pairs), b, c,
            "n/a" if p is None else f"{p:.4f}"))
    lines.append("")

    # ── per-category breakdown ────────────────────────────────────────
    lines.append("## Per-category breakdown")
    lines.append("")
    for metric, mlabel in [("hit_at_5", "Hit@5"),
                           ("correctness", "Correctness (judge)"),
                           ("faithfulness", "Faithfulness (judge)")]:
        lines.append(f"### {mlabel}")
        lines.append("")
        lines.append("| Category | baseline_v2 | m3_reranked | v2_agentic |")
        lines.append("|---|---|---|---|")
        for cat in cats:
            vals = []
            for tag, _fn, _d in RUNS:
                v = _cat_metric(data[tag], cat, metric)
                vals.append(_fmt(v, pct=True) if v is not None else "n/a")
            lines.append(f"| {cat} | " + " | ".join(vals) + " |")
        lines.append("")

    lines.append("### Refusal accuracy (refusal category)")
    lines.append("")
    lines.append("| Category | baseline_v2 | m3_reranked | v2_agentic |")
    lines.append("|---|---|---|---|")
    vals = [_fmt(_cat_metric(data[tag], "refusal", "refusal_accuracy"),
                 pct=True) for tag, _fn, _d in RUNS]
    lines.append("| refusal | " + " | ".join(vals) + " |")
    lines.append("")

    # ── gate deltas ───────────────────────────────────────────────────
    lines.append("## Gate deltas (v2_agentic vs baselines)")
    lines.append("")
    ag = data["v2_agentic"]

    def area_score(d, cat):
        if cat == "refusal":
            return _cat_metric(d, cat, "refusal_accuracy")
        return _cat_metric(d, cat, "correctness")

    checks = []
    for cat in GATE_CATEGORIES:
        va = area_score(ag, cat)
        vb = area_score(data["baseline_v2"], cat)
        vm = area_score(data["m3_reranked"], cat)
        best = max((x for x in (vb, vm) if x is not None), default=None)
        status = "n/a"
        if va is not None and best is not None:
            if best >= 1.0:
                status = "PASS (perfect maintained)" if va >= 1.0 else "FAIL"
            else:
                status = "PASS" if va > best else "FAIL"
        checks.append((cat, vb, vm, va, status))

    s3_hit = _cat_metric(data["m3_reranked"], "single_book", "hit_at_5")
    sa_hit = _cat_metric(ag, "single_book", "hit_at_5")
    checks.append(("single_book Hit@5 (vs m3_reranked)", None, s3_hit,
                   sa_hit,
                   "PASS" if (sa_hit is not None and s3_hit is not None
                              and sa_hit >= s3_hit) else "FAIL"))

    lines.append("| Area | baseline_v2 | m3_reranked | v2_agentic | Gate |")
    lines.append("|---|---|---|---|---|")
    for cat, vb, vm, va, status in checks:
        lines.append("| {} | {} | {} | {} | {} |".format(
            cat, _fmt(vb, pct=True), _fmt(vm, pct=True),
            _fmt(va, pct=True), status))
    lines.append("")
    s = ag["summary"]
    lines.append(f"- p50 TTFT (answer stream): {_fmt(s.get('ttft_p50_s'))}s "
                 "(gate < 4.0s)")
    lines.append(f"- p95 total latency: {_fmt(s.get('latency_p95_s'))}s "
                 "(gate < 10.0s)")
    lines.append(f"- fallback-contaminated queries: "
                 f"{s.get('n_fallback_queries', 'n/a')}")
    lines.append("")

    out_path = os.path.join(BASE_DIR, "eval_comparison_v2.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
