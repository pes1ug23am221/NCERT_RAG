# verify_m14.py
"""Milestone 14 verification gate - LLM transport reliability + Gemini-only.

Checks:
  1. Static config guards: ALLOW_LOCAL_LLM_FALLBACK is False and
     RAG_BACKEND == "gemini".
  2. Mocked unit test suite (all suites except the live-API negative
     control test) passes with 0 failures.
  3. Live Gemini-only probe (LM Studio /chat/completions blocked at
     urllib AND function level; /embeddings remains allowed for FAISS):
       a) 20 questions from the fresh test (12 known-problem v3 items +
          6 new items) + 10 extra enumeration/long-answer questions
          = 30 queries through AgentPipeline (streaming + M14 recovery).
       b) 2-turn follow-up through rag_pipeline.rag_query() (reranked +
          history, Gemini).
     Pass criteria:
       - 0 lm_studio backends anywhere.
       - Every returned answer has finish_reason == "STOP".
       - 0 non-refusal answers under 100 chars.
       - Any unrecoverable Gemini outage is raised as an explicit error
         (never returned as a partial answer).
  4. SHA-256 of faiss_store/index.faiss, bm25_search/bm25_index.json,
     and data/embeddings.npy UNCHANGED vs the Milestone-0 baseline.
  5. Stray 'nul' file absent.

Usage:
    .venv/Scripts/python.exe scripts/verify_m14.py
    .venv/Scripts/python.exe scripts/verify_m14.py --skip-live

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.dont_write_bytecode = True

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
    "data/embeddings.npy":
        "b855082c1face9fcbcc05284b43395eca37e8783cba9bb09693f3e06ee31abd5",
}

OUT_PATH = os.path.join(BASE_DIR, "m14_live_probe.json")

UNIT_MODULES = [
    "tests.test_transport_m14",
    "tests.test_agent_m4a",
    "tests.test_agent_m4b",
    "tests.test_eval_v2",
    "tests.test_fast_path_m7",
    "tests.test_filters",
    "tests.test_gating_m8",
    "tests.test_reranker_m3",
    "tests.test_v3_pipeline_m11",
]

EXTRA_ENUM_QUERIES = [
    {"id": "enum_01", "turns": ["List the five kingdoms in Whittaker's classification and briefly describe each."]},
    {"id": "enum_02", "turns": ["What are the main functions of the Reserve Bank of India?"]},
    {"id": "enum_03", "turns": ["List the key differences between metals and non-metals with examples."]},
    {"id": "enum_04", "turns": ["What are the major causes of the Revolt of 1857?"]},
    {"id": "enum_05", "turns": ["Name the different layers of the Earth's atmosphere and describe each."]},
    {"id": "enum_06", "turns": ["What are the main functions of blood in the human body?"]},
    {"id": "enum_07", "turns": ["Explain the four stages of the cell cycle / mitosis briefly."]},
    {"id": "enum_08", "turns": ["List the main organs of the human digestive system and their roles."]},
    {"id": "enum_09", "turns": ["What are the Directive Principles of State Policy and give examples?"]},
    {"id": "enum_10", "turns": ["List the main types of chemical reactions with one example each."]},
]

NEW_QUERIES = [
    {"id": "new_hinglish", "turns": ["photosynthesis kya hota hai aur kaha hota hai plant me?"]},
    {"id": "new_typo", "turns": ["wat is the diffrence betwen mitosis and meosis"]},
    {"id": "new_followup", "turns": ["Who was Mahatma Gandhi and what was the Non-Cooperation Movement?", "Why did he call it off?"]},
    {"id": "new_offtopic", "turns": ["What is the best smartphone to buy in 2026?"]},
    {"id": "new_grade6", "grade": "6", "subject": "Science", "turns": ["What are the different types of motion?"]},
    {"id": "new_enum_long", "turns": ["List all the fundamental rights in the Indian Constitution and explain each briefly."]},
]

KNOWN_V3_IDS = [
    "v3-076", "v3-080", "v3-045", "v3-057", "v3-062", "v3-105", "v3-107",
]

FAILURES = []


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}", flush=True)


def _warn(msg):
    print(f"[WARN] {_ascii(msg)}", flush=True)


def _fail(msg):
    FAILURES.append(msg)
    print(f"[FAIL] {_ascii(msg)}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_config():
    import config
    if config.ALLOW_LOCAL_LLM_FALLBACK is False:
        _ok("config.ALLOW_LOCAL_LLM_FALLBACK == False")
    else:
        _fail(f"config.ALLOW_LOCAL_LLM_FALLBACK is {config.ALLOW_LOCAL_LLM_FALLBACK!r} (expected False)")
    if config.RAG_BACKEND == "gemini":
        _ok("config.RAG_BACKEND == 'gemini'")
    else:
        _fail(f"config.RAG_BACKEND is {config.RAG_BACKEND!r} (expected 'gemini')")


def check_hashes():
    for rel, expected in M0_HASHES.items():
        if not os.path.isfile(rel):
            _fail(f"missing index file: {rel}")
            continue
        actual = sha256_file(rel)
        if actual == expected:
            _ok(f"SHA-256 unchanged: {rel} ({actual[:12]}...)")
        else:
            _fail(f"SHA-256 mismatch: {rel} actual={actual} expected={expected}")


def check_nul_absent():
    # On Windows os.path.exists("nul") is always True (reserved device name);
    # check the actual directory listing instead.
    if any(name.lower() == "nul" for name in os.listdir(".")):
        _fail("stray 'nul' file still exists")
    else:
        _ok("stray 'nul' file absent")


def check_unit_tests():
    cmd = [sys.executable, "-m", "unittest"] + UNIT_MODULES
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-10:]
    if proc.returncode == 0:
        _ok(f"unit tests passed in {dt:.1f}s: {tail[-1] if tail else ''}")
    else:
        _fail(f"unit tests failed (rc={proc.returncode}):")
        for ln in tail:
            print(f"       {_ascii(ln)}", flush=True)


def _build_cases():
    with open(os.path.join(BASE_DIR, "eval_test_v3.json"), "r", encoding="utf-8") as f:
        data = {x["id"]: x for x in json.load(f)}
    by_cat = {}
    for x in data.values():
        by_cat.setdefault(x["category"], []).append(x["id"])
    ids = list(KNOWN_V3_IDS)
    for cat in ("multi_turn", "refusal_near", "casual_robust", "arithmetic", "cross_subject"):
        ids.append(by_cat[cat][0])
    cases = []
    for i in ids:
        x = data[i]
        turns = [
            t.get("content") if isinstance(t, dict) else t
            for t in (x.get("history") or [])
            if (not isinstance(t, dict)) or t.get("role", "user") == "user"
        ]
        cases.append({
            "id": i,
            "turns": turns + [x["question"]],
            "expect_refusal": bool(x.get("expect_refusal")),
        })
    cases.extend(NEW_QUERIES)
    cases.extend(EXTRA_ENUM_QUERIES)
    return cases


def _install_local_chat_blocker():
    from agent import llm_client
    from generation import generate as gen_mod

    def _blocked(*a, **k):
        raise RuntimeError("M14 GATE BLOCK: local LM Studio chat was called")

    def _blocked_stream(*a, **k):
        raise RuntimeError("M14 GATE BLOCK: local LM Studio stream was called")
        yield  # pragma: no cover

    llm_client._lm_studio_generate = _blocked
    llm_client._lm_studio_chat = _blocked
    llm_client._stream_lm_studio = _blocked_stream
    gen_mod.generate_answer = _blocked

    orig_urlopen = urllib.request.urlopen

    def _guarded_urlopen(req, *a, **k):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "chat/completions" in url and ("127.0.0.1" in url or "localhost" in url):
            raise RuntimeError(f"M14 GATE BLOCK: socket call to local chat {url}")
        return orig_urlopen(req, *a, **k)

    urllib.request.urlopen = _guarded_urlopen


def run_live_probe():
    _install_local_chat_blocker()
    import agent_cli
    import rag_pipeline
    from agent import profile as profile_mod
    from agent.pipeline import AgentPipeline
    from agent.router import SessionMemory

    agent_cli.load_indices()
    pipe = AgentPipeline()
    cases = _build_cases()
    results = []
    n_ok = 0
    n_err = 0
    n_bad_finish = 0
    n_short = 0
    n_local = 0
    n_retried = 0
    n_gemma = 0

    print(f"\n[LIVE] Running {len(cases)} cases (Gemini-only, local chat blocked)...",
          flush=True)
    for c in cases:
        overrides = {k: c[k] for k in ("grade", "subject") if c.get(k)}
        prof = profile_mod.effective_profile(overrides)
        mem = SessionMemory()
        for i, q in enumerate(c["turns"]):
            rec = {"id": c["id"], "turn": i, "question": q,
                   "expect_refusal": bool(c.get("expect_refusal"))}
            t0 = time.time()
            try:
                out = pipe.ask(q, profile=prof, memory=mem, on_delta=None)
                tr = out.get("trace") or {}
                ans = out.get("answer") or ""
                calls = tr.get("llm_calls") or []
                ans_calls = [x for x in calls if x.get("tag") == "answer"]
                finish = ans_calls[-1].get("finish_reason") if ans_calls else None
                retried = any(x.get("retried") for x in ans_calls)
                backends = list(tr.get("backend_used") or [])
                models = [x.get("model") for x in calls if x.get("model")]
                rec.update({
                    "ok": True,
                    "len": len(ans),
                    "finish_reason": finish,
                    "retried": retried,
                    "stream_problem": ans_calls[-1].get("stream_problem") if ans_calls else None,
                    "backends": backends,
                    "models": models,
                    "refused": bool(out.get("refused")),
                    "tail": ans[-90:],
                })
                n_ok += 1
                if retried:
                    n_retried += 1
                if any(b != "gemini" for b in backends):
                    n_local += 1
                    _fail(f"{c['id']}[{i}] non-gemini backend: {backends}")
                if any(str(m).startswith("gemma") for m in models):
                    n_gemma += 1
                    _fail(f"{c['id']}[{i}] gemma model used: {models}")
                if ans_calls and finish != "STOP":
                    n_bad_finish += 1
                    _fail(f"{c['id']}[{i}] finish_reason={finish!r} (expected 'STOP')")
                if len(ans) < 100 and not rec["refused"] and not rec["expect_refusal"]:
                    n_short += 1
                    _fail(f"{c['id']}[{i}] suspiciously short answer ({len(ans)} chars): {_ascii(ans)}")
                status = "OK" if (not ans_calls or finish == "STOP") else f"BAD({finish})"
                if retried:
                    status += "+RETRIED"
                print(f"  [{status}] {c['id']}[{i}] {time.time()-t0:5.1f}s len={len(ans):4d} "
                      f"finish={finish} models={models}", flush=True)
            except Exception as exc:  # noqa: BLE001
                err_s = _ascii(exc)
                rec.update({"ok": False, "error": err_s})
                n_err += 1
                if "M14 GATE BLOCK" in err_s:
                    _fail(f"{c['id']}[{i}] LOCAL CHAT BLOCK TRIGGERED: {err_s}")
                else:
                    _warn(f"{c['id']}[{i}] explicit error (no partial returned): {err_s[:180]}")
            rec["seconds"] = round(time.time() - t0, 1)
            results.append(rec)

    # Also smoke-test rag_query() reranked + history (Gemini-only).
    print("\n[LIVE] Testing rag_pipeline.rag_query() (reranked + history, Gemini)...",
          flush=True)
    rr_results = []
    hist = []
    for q in ("Who was Mahatma Gandhi and what was the Non-Cooperation Movement?",
              "Why did he call it off?"):
        t0 = time.time()
        try:
            out = rag_pipeline.rag_query(q, history=list(hist),
                                         include_meta=True)
            ans = out.get("answer") or ""
            rec = {
                "question": q, "ok": True, "len": len(ans),
                "backend_used": out.get("backend_used"),
                "model": out.get("model"),
                "finish_reason": out.get("finish_reason"),
                "seconds": round(time.time() - t0, 1),
                "tail": ans[-90:],
            }
            if out.get("backend_used") != "gemini":
                n_local += 1
                _fail(f"rag_query non-gemini backend: {out.get('backend_used')}")
            if out.get("finish_reason") != "STOP":
                n_bad_finish += 1
                _fail(f"rag_query finish_reason={out.get('finish_reason')!r}")
            if len(ans) < 100:
                n_short += 1
                _fail(f"rag_query short answer ({len(ans)} chars)")
            print(f"  [OK] rag_query {rec['seconds']:5.1f}s len={len(ans):4d} "
                  f"finish={rec['finish_reason']} model={rec['model']}", flush=True)
            hist.append({"role": "user", "content": q})
            hist.append({"role": "assistant", "content": ans})
        except Exception as exc:  # noqa: BLE001
            rec = {"question": q, "ok": False, "error": _ascii(exc)}
            n_err += 1
            _warn(f"rag_query explicit error: {_ascii(exc)[:180]}")
        rr_results.append(rec)

    summary = {
        "agent_turns_total": len(results),
        "agent_ok": n_ok,
        "agent_explicit_errors": n_err,
        "bad_finish_reason": n_bad_finish,
        "short_non_refusal": n_short,
        "non_gemini_backends": n_local,
        "gemma_used": n_gemma,
        "stream_recoveries_retried": n_retried,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "agent": results, "rag_query": rr_results},
                  f, indent=2)
    print(f"\n[LIVE] Summary: {json.dumps(summary)}", flush=True)
    if n_ok == 0:
        _fail("0 live queries succeeded (complete outage?)")
    elif n_bad_finish == 0 and n_short == 0 and n_local == 0 and n_gemma == 0:
        _ok(f"live probe clean: {n_ok}/{len(results)} agent turns OK, "
            f"{n_retried} recovered via buffered retry, {n_err} explicit errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()

    print("=== Milestone 14 Verification Gate ===")
    check_config()
    check_nul_absent()
    check_hashes()
    check_unit_tests()
    if not args.skip_live:
        run_live_probe()
    else:
        _warn("live probe skipped (--skip-live)")

    print()
    if FAILURES:
        print(f"GATE RESULT: FAIL ({len(FAILURES)} failure(s))")
        return 1
    print("GATE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
