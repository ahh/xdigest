"""Model-agnostic subprocess interface for local scoring pipelines.

Invokes an external executable (`XDIGEST_SCORER_CMD`, or `~/.config/xdigest/scorer`
by default) via JSON stdin -> JSON stdout so the scorer can live outside this repo
with its own Python/runtime environment and dependencies.

See LOCAL_SCORER.md for the full contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import selection
import store

FRACTION = 1 / 12
DEFAULT_SAMPLES = 1
DEFAULT_TIMEOUT_S = 1800
LOCAL_OUTBOX_NAME = "local_outbox.json"

_SAFE_ENV_EXACT = {
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TMPDIR", "TERM", "TZ",
    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "XDIGEST_DATA_DIR",
}
_SAFE_ENV_PREFIXES = (
    "LC_", "HF_", "HUGGINGFACE_", "XDG_",
    "XDIGEST_LOCAL_", "XDIGEST_ALPHA_", "XDIGEST_BASELINE_",
    "XDIGEST_HALF_LIFE_", "XDIGEST_DIVERSITY_",
)
_SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASS")


def sanitized_env() -> dict[str, str]:
    """Return a minimal env for the scorer subprocess without delivery/API secrets."""
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(ku.endswith(s) for s in _SECRET_SUFFIXES):
            continue
        if k in _SAFE_ENV_EXACT or any(k.startswith(p) for p in _SAFE_ENV_PREFIXES):
            out[k] = v
    return out


def save_local_outbox(run_id: str, out: dict) -> Path:
    """Atomically persist a local scorer result so delivery can resume after crashes."""
    run_dir = store.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / LOCAL_OUTBOX_NAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    os.replace(tmp, path)
    return path


def read_local_outbox(run_id: str) -> dict:
    return json.loads((store.RUNS_DIR / run_id / LOCAL_OUTBOX_NAME).read_text())


def delete_local_outbox(run_id: str) -> None:
    (store.RUNS_DIR / run_id / LOCAL_OUTBOX_NAME).unlink(missing_ok=True)


def pending_local_outboxes() -> list[str]:
    """Return sorted run_ids that have a persisted local outbox awaiting delivery/archiving."""
    if not store.RUNS_DIR.exists():
        return []
    return sorted(
        d.name for d in store.RUNS_DIR.iterdir()
        if d.is_dir() and (d / LOCAL_OUTBOX_NAME).is_file()
    )


def scorer_mode() -> str:
    """Return configured scoring pipeline: 'claude' (default) or 'local'."""
    return (os.environ.get("XDIGEST_SCORER") or "claude").strip().lower()


def resolve_command() -> list[str]:
    """Return argv for the local scorer command."""
    raw = (os.environ.get("XDIGEST_SCORER_CMD") or "").strip()
    if raw:
        return shlex.split(raw)
    return [str(store.LOCAL_SCORER)]


def check_command() -> tuple[bool, str, str]:
    """Check whether the local scorer command exists and is executable.

    Returns (ok, summary, fix_hint).
    """
    cmd = resolve_command()
    if not cmd:
        return False, "local scorer command configured", f"create executable {store.LOCAL_SCORER} or set XDIGEST_SCORER_CMD"
    exe = cmd[0]
    p = Path(exe).expanduser()
    if "/" in exe:
        if not p.is_file():
            return False, f"local scorer exists ({p})", f"place an executable scorer at {p} (see LOCAL_SCORER.md)"
        if not os.access(p, os.X_OK):
            return False, f"local scorer is executable ({p})", f"chmod +x {p}"
        return True, f"local scorer ready ({' '.join(cmd)})", ""
    found = shutil.which(exe)
    if not found:
        return False, f"local scorer binary on PATH ({exe})", f"install {exe} or use an absolute path in XDIGEST_SCORER_CMD"
    return True, f"local scorer ready ({' '.join(cmd)})", ""


def _coin(post_id: str) -> float:
    return int(hashlib.sha256(post_id.encode()).hexdigest()[:8], 16) / 2 ** 32


def _clears(row: dict, bar: dict) -> bool:
    s = row["scoring"]["score"]
    return s > bar["score"] or (s == bar["score"] and _coin(row["id"]) < bar["fraction"])


def _normalize_score_entry(raw) -> dict | None:
    """Accept either a bare float/int or a dict with numeric 'score'."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return {
            "rejected": False,
            "reject_reason": "none",
            "category": "other",
            "score": round(float(raw), 4),
            "why": "",
            "scorer": "local",
        }
    if isinstance(raw, dict):
        sc = raw.get("score")
        if not isinstance(sc, (int, float)) or isinstance(sc, bool):
            return None
        out = {
            "rejected": bool(raw.get("rejected", False)),
            "reject_reason": str(raw.get("reject_reason") or "none"),
            "category": str(raw.get("category") or "other"),
            "score": round(float(sc), 4),
            "why": str(raw.get("why") or ""),
            "scorer": "local",
        }
        if raw.get("model"):
            out["model"] = str(raw["model"])
        return out
    return None


def _default_samples(scored: list[dict], picks: list[dict], run_id: str, bar: dict | None) -> list[dict]:
    n_samples = int(os.environ.get("XDIGEST_SAMPLES", str(DEFAULT_SAMPLES)))
    if n_samples <= 0:
        return []
    picked = {r["id"] for r in picks}
    pool = [r for r in scored if r["id"] not in picked and not r["scoring"].get("error")]
    rng = random.Random(run_id)
    out = []
    for r in rng.sample(pool, min(n_samples, len(pool))):
        sc = r["scoring"]
        if sc["rejected"]:
            note = f"Not picked: rejected ({sc['reject_reason']}). {sc['why']}".strip()
        elif bar:
            note = f"Not picked: scored {sc['score']:+.2f} (bar {bar['score']:+.2f}). {sc['why']}".strip()
        else:
            note = f"Not picked: scored {sc['score']:+.2f}. {sc['why']}".strip()
        out.append({**r, "note": note})
    return out


def score_run(
    run_id: str,
    posts: list[dict],
    *,
    dry_run: bool = False,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> dict:
    """Invoke the configured local scorer and return an outbox-shaped result dict."""
    ok, what, fix = check_command()
    if not ok:
        raise RuntimeError(f"local scorer unavailable: {what} ({fix})")

    cmd = resolve_command()
    cmd[0] = str(Path(cmd[0]).expanduser()) if "/" in cmd[0] else cmd[0]
    bar = selection.threshold(scorer="local")
    payload = {
        "version": 1,
        "run_id": run_id,
        "dry_run": dry_run,
        "images_dir": str(store.IMAGES_DIR),
        "data_dir": str(store.DATA_DIR),
        "score_log": str(store.SCORE_LOG),
        "picks_per_day": selection.picks_per_day(),
        "bar": bar,
        "posts": posts,
    }
    proc = subprocess.run(
        cmd,
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=timeout,
        env=sanitized_env(),
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        if not proc.stderr.endswith("\n"):
            sys.stderr.write("\n")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError(f"local scorer exited {proc.returncode}: {' | '.join(tail)}")

    try:
        resp = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"local scorer did not output valid JSON on stdout: {e}") from e
    if not isinstance(resp, dict) or not isinstance(resp.get("scores"), dict):
        raise RuntimeError("local scorer stdout JSON must be an object containing a 'scores' map")

    raw_scores = resp["scores"]
    parsed: dict[str, dict] = {}
    for pid, val in raw_scores.items():
        norm = _normalize_score_entry(val)
        if norm is not None:
            parsed[str(pid)] = norm

    scored: list[dict] = []
    missing = 0
    for p in posts:
        pid = str(p["id"])
        sc = parsed.get(pid)
        if sc is None:
            missing += 1
            sc = {
                "rejected": True,
                "reject_reason": "other",
                "category": "other",
                "score": 0.0,
                "why": "not scored",
                "error": True,
                "scorer": "local",
            }
        scored.append({
            "id": pid,
            "url": p.get("url", ""),
            "author": (p.get("author") or {}).get("handle", ""),
            "scoring": sc,
        })
    if posts and missing == len(posts):
        raise RuntimeError(f"local scorer failed to score any of {len(posts)} posts")
    by_id = {r["id"]: r for r in scored}

    # Picks: honor explicit scorer picks (e.g. after diversity reranking), else apply bar / fraction.
    if isinstance(resp.get("picks"), list):
        picks = []
        seen_picks: set[str] = set()
        for entry in resp["picks"]:
            pid = str(entry["id"]) if isinstance(entry, dict) else str(entry)
            if pid in by_id and pid not in seen_picks:
                seen_picks.add(pid)
                row = dict(by_id[pid])
                if isinstance(entry, dict) and entry.get("note"):
                    row["note"] = str(entry["note"])
                picks.append(row)
    else:
        likes = {str(p["id"]): (p.get("metrics") or {}).get("likes", 0) for p in posts}
        eligible = [r for r in scored if not r["scoring"]["rejected"] and not r["scoring"].get("error")]
        if bar:
            keep = [r for r in eligible if _clears(r, bar)]
            keep.sort(key=lambda r: (r["scoring"]["score"], likes.get(r["id"], 0)), reverse=True)
            picks = keep
        else:
            eligible.sort(key=lambda r: (r["scoring"]["score"], likes.get(r["id"], 0)), reverse=True)
            picks = eligible[:max(1, round(len(scored) * FRACTION))]

    # Samples: honor explicit scorer samples, else draw calibration non-picks.
    if isinstance(resp.get("samples"), list):
        samples = []
        for entry in resp["samples"]:
            pid = str(entry["id"]) if isinstance(entry, dict) else str(entry)
            if pid in by_id:
                row = dict(by_id[pid])
                if isinstance(entry, dict) and entry.get("note"):
                    row["note"] = str(entry["note"])
                samples.append(row)
    else:
        samples = _default_samples(scored, picks, run_id, bar)

    run_meta = {
        "run_id": run_id,
        "scorer": "local",
        "bar": bar,
        "n_posts": len(posts),
        "n_scored": len(posts) - missing,
        "n_missing": missing,
        "n_picks": len(picks),
        "n_samples": len(samples),
    }
    if resp.get("meta") and isinstance(resp["meta"], dict):
        run_meta["scorer_meta"] = resp["meta"]
    return {"run": run_meta, "scored": scored, "picks": picks, "samples": samples}
