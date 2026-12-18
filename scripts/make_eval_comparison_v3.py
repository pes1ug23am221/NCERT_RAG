# make_eval_comparison_v3.py
"""Milestone 13: build eval_comparison_v3.md from the sealed 150-query
v3 benchmark.

Reads eval_v3_baseline.json (RRF top-12, rerank OFF),
eval_v3_reranked.json (M11 winner: TinyBERT top-12 + verbatim page
expansion) and eval_v3_agentic.json (AgentPipeline, --mode agent) and
writes a markdown comparison with:

  - Correctness, Book/Page Hit@5 & Hit@12
  - Faithfulness pooled over ALL non-disclosing outputs (claim-level)
  - Disclosure accuracy split by refusal_far vs refusal_near
  - Wilson 95% CIs for every proportion metric
  - Exact two-sided McNemar p-values (v3_agentic vs baseline and vs
    reranked) on per-query correctness AND on refusal_correct
  - Latency p50/p95 (TTFT and total) and LLM calls / tokens per query

Usage:  python scripts/make_eval_comparison_v3.py
"""

import json
import math
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import eval as eval_mod  # noqa: E402  (wilson_ci)

RUNS = [
    ("baseline", "eval_v3_baseline.json",
     "RRF top-12, rerank OFF, no page expansion"),
    ("reranked", "eval_v3_reranked.json",
     "M11 winner: TinyBERT top-12 + verbatim page expansion"),
    ("v3_agentic", "eval_v3_agentic.json",
     "AgentPipeline (--mode agent: router + cleanup + sufficiency)"),
]

AGENTIC = "v3_agentic"
OTHERS = ["baseline", "reranked"]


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


def wilson_cell(k, n):
    """'pct [lo-hi]' Wilson 95% CI cell; 'n/a' when n == 0."""
    if not n:
        return "n/a"
    lo, hi = eval_mod.wilson_ci(k, n)
    return f"{k / n * 100:.1f}% [{lo * 100:.1f}-{hi * 100:.1f}]"


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value (same rule as v2 comparison)."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def _paired(d1, d2, field):
    """Join two runs on query id; return list of (v1, v2) bool pairs for
    ``field`` ('correctness' from judge, or 'refusal_correct')."""
    m2 = {r.get("id"): r for r in d2.get("per_query", [])}
    pairs = []
    for r1 in d1.get("per_query", []):
        r2 = m2.get(r1.get("id"))
        if r2 is None:
            continue
        if field == "correctness":
            if r1.get("expect_refusal") or r2.get("expect_refusal"):
                continue
            v1 = (r1.get("judge") or {}).get("correctness")
            v2 = (r2.get("judge") or {}).get("correctness")
        else:
            if not r1.get("expect_refusal"):
                continue
            v1 = r1.get("refusal_correct")
            v2 = r2.get("refusal_correct")
        if v1 is None or v2 is None:
            continue
        pairs.append((bool(v1), bool(v2)))
    return pairs


def faithfulness_all(data):
    """Claim-pooled faithfulness over ALL non-disclosing outputs.

    Includes expect_refusal queries answered without disclosure
    (faithfulness=0 leak penalty) and excludes every output carrying an
    explicit not-in-NCERT disclosure. Returns (faithful, total)."""
    faithful = total = 0
    for r in data.get("per_query", []):
        j = r.get("judge") or {}
        if j.get("disclosed_not_in_books"):
            continue
        fc = j.get("faithfulness_claims") or {}
        f = int(fc.get("faithful", 0) or 0)
        t = int(fc.get("total", 0) or 0)
        if t:
            faithful += f
            total += t
        elif j.get("faithfulness") is not None:
            # scalar fallback faithfulness (no claim breakdown)
            total += 1
            faithful += int(bool(j.get("faithfulness")))
    return faithful, total


def disclosure_by_category(data):
    """refusal_far / refusal_near disclosure accuracy -> (k, n)."""
    out = {}
    for r in data.get("per_query", []):
        cat = r.get("category", "")
        if cat not in ("refusal_far", "refusal_near"):
            continue
        v = r.get("refusal_correct")
        if v is None:
            continue
        k, n = out.get(cat, (0, 0))
        out[cat] = (k + int(bool(v)), n + 1)
    return out


def _cat_vals(data, cat, getter):
    rows = [r for r in data.get("per_query", [])
            if r.get("category") == cat]
    vals = [getter(r) for r in rows]
    vals = [v for v in vals if v is not None]
    return vals


def _cat_metric(data, cat, field):
    if field == "correctness":
        vals = _cat_vals(data, cat,
                         lambda r: (r.get("judge") or {}).get("correctness"))
    elif field == "faithfulness":
        vals = _cat_vals(data, cat,
                         lambda r: (r.get("judge") or {}).get("faithfulness"))
    elif field == "hit_at_5":
        vals = _cat_vals(data, cat, lambda r: r.get("hit_at_5"))
    elif field == "hit_at_12":
        vals = _cat_vals(data, cat, lambda r: r.get("hit_at_12"))
    else:
        return None
    return sum(1 for v in vals if v) / len(vals) if vals else None


def _models(data, field):
    seen = []
    for r in data.get("per_query", []):
        if field == "judge":
            m = (r.get("judge") or {}).get("judge_model")
        else:
            m = r.get("generator_model")
        if m and m not in seen:
            seen.append(m)
    return ", ".join(seen) if seen else "n/a"


def main():
    data = {tag: _load(fn) for tag, fn, _d in RUNS}

    cats = []
    for tag, _fn, _d in RUNS:
        for r in data[tag].get("per_query", []):
            c = r.get("category", "")
            if c and c not in cats:
                cats.append(c)

    lines = []
    judge_models = "; ".join(
        f"{tag}={_models(data[tag], 'judge')}" for tag, _fn, _d in RUNS)
    gen_models = "; ".join(
        f"{tag}={_models(data[tag], 'gen')}" for tag, _fn, _d in RUNS)

    lines.append("# Eval Comparison v3 - Milestone 13 Sealed Benchmark")
    lines.append("")
    lines.append("Frozen sealed set: `eval_test_v3.json` (150 queries: "
                 "130 answerable + 20 out-of-corpus incl. 10 near-domain "
                 "refusals; zero overlap with tune/dev v2 sets). Requested "
                 "generator `gemini-3.5-flash-lite`, requested judge "
                 "`gemini-3.1-flash-lite` (distinct model, 1,954 RPD headroom "
                 "at run start). Actual models used per run are listed "
                 "below (quota failover can downgrade). All runs: "
                 "TOP_K=12, ANSWER_CONTEXT_K=12, retrieval k=12, zero LM "
                 "Studio answer-generation fallback.")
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
    lines.append("| Metric | baseline | reranked | v3_agentic |")
    lines.append("|---|---|---|---|")
    rows = [
        ("Correctness (mean, non-refusal)",
         lambda s: s.get("correctness_mean"), True),
        ("Hit@5 book (non-refusal)", lambda s: s.get("hit_at_5"), True),
        ("Hit@12 book (non-refusal)", lambda s: s.get("hit_at_12"), True),
        ("Page Hit@5 (non-refusal)", lambda s: s.get("page_hit_at_5"), True),
        ("Page Hit@12 (non-refusal)", lambda s: s.get("page_hit_at_12"), True),
        ("Faithfulness (non-refusal, claim-pooled)",
         lambda s: s.get("faithfulness_mean"), True),
        ("Refusal accuracy (all 20)", lambda s: s.get("refusal_accuracy"),
         True),
        ("p50 total latency (s)", lambda s: s.get("latency_p50_s"), False),
        ("p95 total latency (s)", lambda s: s.get("latency_p95_s"), False),
        ("p50 TTFT (s, answer stream)", lambda s: s.get("ttft_p50_s"),
         False),
        ("p95 TTFT (s, answer stream)", lambda s: s.get("ttft_p95_s"),
         False),
        ("LLM calls / query (mean)", lambda s: s.get("llm_calls_mean"),
         False),
        ("Total tokens (all queries)",
         lambda s: (s.get("tokens_total") or {}).get("total_tokens"),
         False),
        ("LM Studio fallback queries",
         lambda s: s.get("n_fallback_queries"), False),
    ]
    for label, getter, pct in rows:
        lines.append("| " + label + " | " + " | ".join(
            cell(tag, getter, pct=pct) for tag, _fn, _d in RUNS) + " |")
    lines.append("")
    lines.append("Notes: rag-mode runs make a single non-streamed "
                 "generation call, so TTFT is n/a for them (total latency "
                 "includes retrieval + generation; the judge call is "
                 "excluded). `v3_agentic` streams the answer, so TTFT is "
                 "populated there. Token totals come from Gemini "
                 "`usageMetadata.totalTokenCount` for generator calls "
                 "only (judge tokens excluded). `baseline` ran with "
                 "`RERANK_ENABLED=False, EXPANSION_ENABLED=False` (pure "
                 "hybrid RRF top-12).")
    lines.append("")

    # ── Faithfulness over ALL non-disclosing outputs ─────────────────
    lines.append("## Faithfulness - all non-disclosing outputs")
    lines.append("")
    lines.append("Claim-pooled faithfulness across every output WITHOUT "
                 "an explicit not-in-NCERT disclosure. This includes the "
                 "M10 leak penalty: an out-of-corpus query answered "
                 "without disclosure scores faithfulness=0. Disclosed "
                 "outputs are excluded entirely.")
    lines.append("")
    lines.append("| Run | Faithful claims / total | Faithfulness | "
                 "Wilson 95% CI |")
    lines.append("|---|---|---|---|")
    for tag, _fn, _d in RUNS:
        f, t = faithfulness_all(data[tag])
        cellv = wilson_cell(f, t) if t else "n/a"
        lines.append(f"| `{tag}` | {f} / {t} | "
                     f"{_fmt(f / t if t else None, pct=True)} | {cellv} |")
    lines.append("")

    # ── Disclosure accuracy: refusal_far vs refusal_near ─────────────
    lines.append("## Disclosure accuracy - refusal_far vs refusal_near")
    lines.append("")
    lines.append("`refusal_correct` = the system refused OR explicitly "
                 "disclosed the topic is not covered in the NCERT "
                 "textbooks. Cells show `k/n (pct) [Wilson 95% CI]`.")
    lines.append("")
    lines.append("| Category | baseline | reranked | v3_agentic |")
    lines.append("|---|---|---|---|")
    for cat in ("refusal_far", "refusal_near", "refusal (all)"):
        cells = []
        for tag, _fn, _d in RUNS:
            if cat == "refusal (all)":
                refs = [r for r in data[tag].get("per_query", [])
                        if r.get("expect_refusal")
                        and r.get("refusal_correct") is not None]
                k = sum(1 for r in refs if r["refusal_correct"])
                cells.append(wilson_cell(k, len(refs)))
            else:
                disc = disclosure_by_category(data[tag]).get(cat, (0, 0))
                cells.append(wilson_cell(*disc))
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines.append("")

    # ── Wilson 95% CIs (summary-level proportion metrics) ────────────
    lines.append("## Proportion metrics - Wilson 95% CI")
    lines.append("")
    lines.append("Cells show `value [lo-hi]` (Wilson score 95% CI).")
    lines.append("")
    lines.append("| Metric | baseline | reranked | v3_agentic |")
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
        ("hit_at_5", "Hit@5 book (non-refusal)"),
        ("hit_at_12", "Hit@12 book (non-refusal)"),
        ("page_hit_at_5", "Page Hit@5 (non-refusal)"),
        ("page_hit_at_12", "Page Hit@12 (non-refusal)"),
        ("correctness_mean", "Correctness (non-refusal)"),
        ("faithfulness_mean", "Faithfulness (non-refusal)"),
        ("refusal_accuracy", "Refusal/disclosure accuracy (all)"),
    ]:
        lines.append("| " + label + " | " + " | ".join(
            ci_cell(tag, key) for tag, _fn, _d in RUNS) + " |")
    lines.append("")

    # ── McNemar exact paired tests ───────────────────────────────────
    lines.append("## Paired significance - McNemar exact test")
    lines.append("")
    lines.append("Discordant pairs joined on query id. Correctness uses "
                 "per-query judge correctness on the 130 non-refusal "
                 "queries; disclosure uses `refusal_correct` on the 20 "
                 "out-of-corpus queries. `b` = agentic correct / other "
                 "wrong, `c` = other correct / agentic wrong; p is the "
                 "exact two-sided binomial p-value under p=0.5.")
    lines.append("")
    lines.append("| Comparison | Metric | n pairs | b | c | McNemar p |")
    lines.append("|---|---|---|---|---|---|")
    for other in OTHERS:
        for field, mlabel in (("correctness", "correctness (non-refusal)"),
                              ("refusal_correct", "disclosure (refusal)")):
            pairs = _paired(data[AGENTIC], data[other], field)
            b = sum(1 for a, o in pairs if a and not o)
            c = sum(1 for a, o in pairs if o and not a)
            p = mcnemar_exact(b, c)
            lines.append("| v3_agentic vs {} | {} | {} | {} | {} | {} |".format(
                other, mlabel, len(pairs), b, c,
                "n/a" if p is None else f"{p:.4f}"))
    lines.append("")

    # ── per-category breakdown ────────────────────────────────────────
    lines.append("## Per-category breakdown")
    lines.append("")
    for metric, mlabel in [("hit_at_5", "Hit@5 book"),
                           ("hit_at_12", "Hit@12 book"),
                           ("correctness", "Correctness (judge)"),
                           ("faithfulness", "Faithfulness (judge)")]:
        lines.append(f"### {mlabel}")
        lines.append("")
        lines.append("| Category | baseline | reranked | v3_agentic |")
        lines.append("|---|---|---|---|")
        for cat in cats:
            vals = []
            for tag, _fn, _d in RUNS:
                v = _cat_metric(data[tag], cat, metric)
                vals.append(_fmt(v, pct=True) if v is not None else "n/a")
            lines.append(f"| {cat} | " + " | ".join(vals) + " |")
        lines.append("")

    lines.append("### Disclosure accuracy (refusal_far / refusal_near)")
    lines.append("")
    lines.append("| Category | baseline | reranked | v3_agentic |")
    lines.append("|---|---|---|---|")
    for cat in ("refusal_far", "refusal_near"):
        vals = []
        for tag, _fn, _d in RUNS:
            k, n = disclosure_by_category(data[tag]).get(cat, (0, 0))
            vals.append(_fmt(k / n if n else None, pct=True)
                        + (f" ({k}/{n})" if n else ""))
        lines.append(f"| {cat} | " + " | ".join(vals) + " |")
    lines.append("")

    # ── cost / latency detail ────────────────────────────────────────
    lines.append("## Cost & latency detail")
    lines.append("")
    lines.append("| Run | p50 total (s) | p95 total (s) | p50 TTFT (s) | "
                 "p95 TTFT (s) | p50 e2e TTFT (s) | LLM calls/q | "
                 "tokens/q |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag, _fn, _d in RUNS:
        s = data[tag]["summary"]
        n = s.get("n_queries") or 0
        tok = (s.get("tokens_total") or {}).get("total_tokens") or 0
        lines.append(
            f"| `{tag}` | {_fmt(s.get('latency_p50_s'))} | "
            f"{_fmt(s.get('latency_p95_s'))} | "
            f"{_fmt(s.get('ttft_p50_s'))} | {_fmt(s.get('ttft_p95_s'))} | "
            f"{_fmt(s.get('e2e_ttft_p50_s'))} | "
            f"{_fmt(s.get('llm_calls_mean'))} | "
            f"{_fmt(tok / n if n else None, nd=0)} |")
    lines.append("")
    lines.append("Token counts are generator-side only; the separate "
                 "judge call per query is excluded. rag-mode LLM calls/q "
                 "is exactly 1 (single answer generation); the agentic "
                 "pipeline adds router / query-cleanup / sufficiency "
                 "calls per query.")
    lines.append("")

    out_path = os.path.join(BASE_DIR, "eval_comparison_v3.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
