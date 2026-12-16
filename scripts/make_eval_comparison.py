# make_eval_comparison.py
"""Milestone 5: build eval_comparison.md from the frozen benchmark runs.

Reads eval_baseline_v2.json (M2), eval_m3.json (M3) and eval_m5.json (M5
agentic) and writes a markdown comparison across retrieval, answer-quality,
latency and cost metrics. Metrics that a run did not measure (TTFT, LLM
call counts, token cost for the pre-agentic pipelines) are shown as n/a.

Usage:  python scripts/make_eval_comparison.py
"""

import json
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

RUNS = [
    ("baseline_v2", "eval_baseline_v2.json", "M2 baseline (hybrid RRF)"),
    ("m3_reranked", "eval_m3.json", "M3 cross-encoder rerank + expansion"),
    ("m5_agentic", "eval_m5.json", "M5 agentic (Gemini router + sufficiency)"),
]

CATEGORIES = ["single_book", "formula", "cross_grade", "cross_subject",
              "follow_up", "refusal"]


def _load(name):
    path = os.path.join(BASE_DIR, name)
    with open(path, encoding="utf-8") as f:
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
    """Per-category correctness/hit metric computed from per_query rows."""
    rows = [r for r in data.get("per_query", []) if r.get("category") == cat]
    if not rows:
        return None
    if field == "correctness":
        vals = [(r.get("judge") or {}).get("correctness")
                for r in rows]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    if field == "faithfulness":
        vals = [(r.get("judge") or {}).get("faithfulness")
                for r in rows]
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


def main():
    data = {tag: _load(fn) for tag, fn, _desc in RUNS}
    desc = {tag: d for tag, _fn, d in RUNS}

    lines = []
    lines.append("# Eval Comparison — Milestone 5 A/B Benchmark")
    lines.append("")
    lines.append("Frozen held-out set: `eval_test.json` (30 queries: "
                 "8 single_book, 5 formula, 5 cross_grade, 5 cross_subject, "
                 "4 follow_up, 3 refusal). Judge model fixed at "
                 "`gemini-3.1-flash-lite` for every run.")
    lines.append("")
    lines.append("| Run | Pipeline |")
    lines.append("|---|---|")
    for tag, _fn, d in RUNS:
        lines.append(f"| `{tag}` | {d} |")
    lines.append("")

    def cell(tag, getter, pct=False, nd=3):
        s = data[tag]["summary"]
        v = getter(s)
        if v is None:
            return "n/a"
        return _fmt(v, pct=pct, nd=nd)

    # ── headline metrics ──────────────────────────────────────────────
    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| Metric | baseline_v2 | m3_reranked | m5_agentic |")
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
        ("Total tokens (all calls)",
         lambda s: (s.get("tokens_total") or {}).get("total_tokens"), False),
        ("LM Studio fallback queries",
         lambda s: s.get("n_fallback_queries"), False),
    ]
    for label, getter, pct in rows:
        lines.append("| " + label + " | " + " | ".join(
            cell(tag, getter, pct=pct) for tag, _fn, _d in RUNS) + " |")
    lines.append("")
    lines.append("Notes: TTFT/LLM-call/token metrics exist only for the "
                 "agentic run (pre-M5 pipelines made a single non-streamed "
                 "generation call). `e2e TTFT` additionally includes Gemini "
                 "routing + filtered retrieval + sufficiency checks.")
    lines.append("")

    # ── Wilson 95% CIs for proportion metrics (Milestone 6) ──────────
    # eval.py (M6+) stores each proportion metric's Wilson 95% CI under
    # "<metric>_ci95" in the summary. Older run files lack the key -> n/a.
    lines.append("## Proportion metrics — Wilson 95% CI")
    lines.append("")
    lines.append("Cells show `value [lo-hi]` (Wilson score 95% CI). "
                 "Faithfulness CI is pooled over atomic claims; all others "
                 "are binomial over queries.")
    lines.append("")
    lines.append("| Metric | baseline_v2 | m3_reranked | m5_agentic |")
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

    # ── per-category breakdown ────────────────────────────────────────
    lines.append("## Per-category breakdown")
    lines.append("")
    for metric, mlabel in [("hit_at_5", "Hit@5"),
                           ("correctness", "Correctness (judge)"),
                           ("faithfulness", "Faithfulness (judge)")]:
        lines.append(f"### {mlabel}")
        lines.append("")
        lines.append("| Category | baseline_v2 | m3_reranked | m5_agentic |")
        lines.append("|---|---|---|---|")
        for cat in CATEGORIES:
            vals = []
            for tag, _fn, _d in RUNS:
                v = _cat_metric(data[tag], cat, metric)
                vals.append(_fmt(v, pct=True) if v is not None else "n/a")
            lines.append(f"| {cat} | " + " | ".join(vals) + " |")
        lines.append("")

    # refusal accuracy per run is already a headline row; per-category
    # refusal lives under 'refusal' via refusal_accuracy metric.
    lines.append("### Refusal accuracy (refusal category)")
    lines.append("")
    lines.append("| Category | baseline_v2 | m3_reranked | m5_agentic |")
    lines.append("|---|---|---|---|")
    vals = [_fmt(_cat_metric(data[tag], "refusal", "refusal_accuracy"),
                 pct=True) for tag, _fn, _d in RUNS]
    lines.append("| refusal | " + " | ".join(vals) + " |")
    lines.append("")

    # ── gate deltas ───────────────────────────────────────────────────
    lines.append("## Gate deltas (m5_agentic vs baselines)")
    lines.append("")
    m5 = data["m5_agentic"]
    s5 = m5["summary"]
    checks = []

    def area_score(d, cat):
        if cat == "refusal":
            return _cat_metric(d, cat, "refusal_accuracy")
        return _cat_metric(d, cat, "correctness")

    for cat in ("cross_grade", "follow_up", "refusal"):
        v5 = area_score(m5, cat)
        vb = area_score(data["baseline_v2"], cat)
        vm = area_score(data["m3_reranked"], cat)
        best = max(x for x in (vb, vm) if x is not None)
        status = "n/a"
        if v5 is not None:
            if best >= 1.0:
                status = "PASS (perfect maintained)" if v5 >= 1.0 else "FAIL"
            else:
                status = "PASS" if v5 > best else "FAIL"
        checks.append((cat, vb, vm, v5, status))
    sb5 = data["baseline_v2"]["summary"].get("hit_at_5")
    sm3 = data["m3_reranked"]["summary"].get("hit_at_5")
    s5_hit = _cat_metric(m5, "single_book", "hit_at_5")
    s3_hit = _cat_metric(data["m3_reranked"], "single_book", "hit_at_5")
    checks.append(("single_book Hit@5 (vs m3)", None, s3_hit, s5_hit,
                   "PASS" if (s5_hit is not None and s3_hit is not None
                              and s5_hit >= s3_hit) else "FAIL"))

    lines.append("| Area | baseline_v2 | m3_reranked | m5_agentic | Gate |")
    lines.append("|---|---|---|---|---|")
    for cat, vb, vm, v5, status in checks:
        lines.append("| {} | {} | {} | {} | {} |".format(
            cat, _fmt(vb, pct=True), _fmt(vm, pct=True),
            _fmt(v5, pct=True), status))
    lines.append("")
    lines.append(f"- p50 TTFT (answer stream): {_fmt(s5.get('ttft_p50_s'))}s "
                 "(gate < 4.0s)")
    lines.append(f"- p95 total latency: {_fmt(s5.get('latency_p95_s'))}s "
                 "(gate < 10.0s)")
    lines.append(f"- fallback-contaminated queries: "
                 f"{s5.get('n_fallback_queries', 'n/a')}")
    lines.append("")

    out_path = os.path.join(BASE_DIR, "eval_comparison.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
