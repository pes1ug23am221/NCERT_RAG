# verify_m4a.py
"""Milestone 4a verification gate.

Checks:
  1. SHA-256 of faiss_store/index.faiss and bm25_search/bm25_index.json are
     UNCHANGED vs the Milestone-0 baseline.
  2. tests.test_agent_m4a passes (exit 0): mocked structured-JSON parsing,
     429 rotation, token-budget enforcement, LM Studio fallback flagging,
     and profile persistence.
  3. Gemini get_daily_stats() quota report is printed (state files are
     copied to a temp dir first so d:/abc is never written).
  4. No API keys appear in repo changes and d:/abc/ is byte-identical
     (file snapshot before/after the harness import).

All print() output is ASCII-only. Exits 0 on success, 1 on any failure.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # never write .pyc into d:/abc

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

ABC_DIR = r"d:\abc"
KEYS_PATH = os.path.join(ABC_DIR, ".gemini_keys")

FAILURES = []

M0_HASHES = {
    "faiss_store/index.faiss":
        "bc2574724caee6dbfe0f4cb8f75329469e1fddf107c7482b33228928660f3e5f",
    "bm25_search/bm25_index.json":
        "0d50c74c6792c8bc9cf603bb7cb6ec57ecc0c49c9d4ea547680a187da8b83f08",
}

KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def _ascii(s):
    return str(s).encode("ascii", errors="replace").decode("ascii")


def _ok(msg):
    print(f"[ OK ] {_ascii(msg)}")


def _fail(msg):
    print(f"[FAIL] {_ascii(msg)}")
    FAILURES.append(str(msg))


def _info(msg):
    print(f"[INFO] {_ascii(msg)}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_dir(root):
    snap = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            try:
                st = os.stat(p)
                snap[rel] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


# ── 1. Index hashes vs M0 ────────────────────────────────────────────────────

def check_hashes():
    print("\n=== 1. INDEX SHA-256 vs MILESTONE-0 BASELINE ===")
    for rel, expected in M0_HASHES.items():
        path = os.path.join(BASE_DIR, rel)
        if not os.path.isfile(path):
            _fail(f"missing file: {rel}")
            continue
        actual = _sha256(path)
        if actual == expected:
            _ok(f"{rel} sha256={actual} (unchanged vs M0)")
        else:
            _fail(f"{rel} sha256={actual} != M0 {expected}")


# ── 2. Unit tests ────────────────────────────────────────────────────────────

def check_unit_tests():
    print("\n=== 2. UNIT TESTS (tests.test_agent_m4a) ===")
    try:
        out = subprocess.run(
            [sys.executable, "-m", "unittest", "tests.test_agent_m4a", "-v"],
            capture_output=True, text=True, cwd=BASE_DIR, timeout=300,
        )
        tail = "\n".join((out.stdout + out.stderr).splitlines()[-10:])
        print("  " + tail.replace("\n", "\n  "))
        if out.returncode == 0 and "OK" in out.stderr + out.stdout:
            _ok("tests.test_agent_m4a: all tests passed")
        else:
            _fail(f"tests.test_agent_m4a exited {out.returncode}")
    except Exception as exc:
        _fail(f"could not run tests.test_agent_m4a: {exc}")


# ── 3. Gemini quota report (d:/abc never written) ────────────────────────────

def check_daily_stats():
    print("\n=== 3. GEMINI get_daily_stats() QUOTA REPORT ===")
    if not os.path.isfile(os.path.join(ABC_DIR, "gemini_harness.py")):
        _fail("missing d:/abc/gemini_harness.py")
        return None
    if not os.path.isfile(KEYS_PATH):
        _fail("missing d:/abc/.gemini_keys")
        return None

    snap_before = _snapshot_dir(ABC_DIR)

    with tempfile.TemporaryDirectory() as tmp:
        # Copy harness state + limits into a temp STATE_DIR so init_pool /
        # get_daily_stats never write into d:/abc.
        for name in os.listdir(ABC_DIR):
            if name.startswith(".gemini_rate_state_") or \
               name == ".gemini_model_limits.json":
                shutil.copy2(os.path.join(ABC_DIR, name),
                             os.path.join(tmp, name))
        os.environ["GEMINI_HARNESS_STATE_DIR"] = tmp
        try:
            with open(KEYS_PATH, "r", encoding="utf-8") as f:
                keys = [ln.strip() for ln in f if ln.strip()]
            _info(f".gemini_keys detected ({len(keys)} key(s); contents never printed)")

            if ABC_DIR not in sys.path:
                sys.path.insert(0, ABC_DIR)
            import gemini_harness  # noqa: E402

            gemini_harness.init_pool(keys, state_dir=tmp)
            stats = gemini_harness.get_daily_stats()
            print(json.dumps(stats, indent=2, sort_keys=True))
            remaining = stats.get("total_remaining", 0)
            used = stats.get("total_rpd_used", 0)
            limit = stats.get("total_rpd_limit", 0)
            if remaining > 0:
                _ok(f"quota remaining today: {remaining}/{limit} "
                   f"(used {used}); sufficient for M4b/M5 evals")
            else:
                _fail("zero Gemini quota remaining today")
            return stats
        except Exception as exc:
            _fail(f"gemini harness stats failed: {exc}")
            return None
        finally:
            os.environ.pop("GEMINI_HARNESS_STATE_DIR", None)
            snap_after = _snapshot_dir(ABC_DIR)
            if snap_after == snap_before:
                _ok("d:/abc unchanged (file snapshot identical before/after)")
            else:
                added = sorted(set(snap_after) - set(snap_before))
                removed = sorted(set(snap_before) - set(snap_after))
                changed = sorted(
                    k for k in snap_after.keys() & snap_before.keys()
                    if snap_after[k] != snap_before[k])
                _fail(f"d:/abc modified: added={added} removed={removed} "
                      f"changed={changed}")


# ── 4. No secrets / no stray edits ───────────────────────────────────────────

def check_no_secrets():
    print("\n=== 4. NO API KEYS IN REPO CHANGES ===")
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            cwd=BASE_DIR, timeout=60)
        paths = []
        for line in status.stdout.splitlines():
            p = line[3:].strip().strip('"')
            if " -> " in p:
                p = p.split(" -> ", 1)[1]
            paths.append(p)
        hits = []
        for rel in paths:
            full = os.path.join(BASE_DIR, rel)
            if not os.path.isfile(full) or os.path.getsize(full) > 2_000_000:
                continue
            try:
                text = open(full, "r", encoding="utf-8",
                            errors="replace").read()
            except OSError:
                continue
            for m in KEY_PATTERN.finditer(text):
                hits.append(f"{rel}: key-like string at offset {m.start()}")
        if hits:
            for h in hits[:10]:
                _fail(f"possible API key in repo file: {h}")
        else:
            _ok(f"scanned {len(paths)} changed/untracked repo file(s): "
               "no Gemini-style API keys found")
    except Exception as exc:
        _fail(f"secret scan failed: {exc}")

    # agent/ must never call the harness's hardcoded call_gemini()
    for rel in ("agent/llm_client.py", "agent/profile.py"):
        full = os.path.join(BASE_DIR, rel)
        if os.path.isfile(full):
            text = open(full, "r", encoding="utf-8").read()
            if "call_gemini(" in text:
                _fail(f"{rel} references call_gemini() (must use custom payloads)")
            else:
                _ok(f"{rel}: no call_gemini() usage (custom payloads only)")


def main():
    print("=" * 62)
    print("  MILESTONE 4a VERIFICATION GATE")
    print(f"  repo: {BASE_DIR}")
    print(f"  python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 62)

    check_hashes()
    check_unit_tests()
    check_daily_stats()
    check_no_secrets()

    print("\n" + "=" * 62)
    if FAILURES:
        print(f"  RESULT: {len(FAILURES)} CHECK(S) FAILED")
        for f_ in FAILURES:
            print(f"    - {f_}")
        print("=" * 62)
        sys.exit(1)
    print("  RESULT: ALL CHECKS PASSED")
    print("=" * 62)
    sys.exit(0)


if __name__ == "__main__":
    main()
