"""Hand-label archived posts for training a ranker: four at a time, pick best and worst.

    uv run label.py            # then open http://127.0.0.1:8765

Labels append to ~/.local/share/xdigest/labels.jsonl, one row per screen:
    {"ts", "shown": [4 ids, display order], "best", "worst", "skip",
     "claude": {id: score}, "sampler", "week", "ms"}

- best/worst over 4 gives 5 of the 6 pairwise orderings (Plackett-Luce / MaxDiff).
- All 4 posts on a screen come from the same ISO week, keeping comparisons
  contemporaneous and enabling leak-free chronological train/val splits.
- Any video MP4s in labelled screens are lazily cached in the background under
  ~/.local/share/xdigest/videos/ so they don't expire before v2 video/audio training.

Bound to localhost only. Post text is from strangers, so the page renders it as text,
never HTML.
"""

import argparse
import json
import math
import os
import random
import re
import sys
import threading
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import store

LABELS = store.DATA_DIR / "labels.jsonl"
VIDEOS_DIR = store.DATA_DIR / "videos"
def _default_model_scores() -> Path | None:
    scratch = store.DATA_DIR / "scratch"
    candidates = sorted(scratch.glob("*_ensemble_scores.jsonl"))
    return candidates[-1] if candidates else None


def _default_alt_scores() -> Path | None:
    scratch = store.DATA_DIR / "scratch"
    candidates = sorted(scratch.glob("*_pool.jsonl"))
    return candidates[-1] if candidates else None


DEFAULT_MODEL_SCORES = _default_model_scores()
DEFAULT_ALT_SCORES = _default_alt_scores()
PORT = 8765
SAFE_IMG = re.compile(r"^[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp|gif)$")
SAFE_VID = re.compile(r"^[A-Za-z0-9_-]+\.mp4$")
MAX_VIDEO_BYTES = 30 * 1024 * 1024  # skip unusually huge clips


class VideoCache:
    """Lazily download MP4s for labelled video posts in a background thread pool."""

    def __init__(self, directory: Path = VIDEOS_DIR, max_workers: int = 2):
        self.dir = directory
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._inflight: set[str] = set()

    def _urls(self, post: dict) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        parts = [post]
        if post.get("quote"):
            parts.append(post["quote"])
        parts.extend(post.get("thread") or [])
        parts.extend(post.get("reply_to") or [])
        for part in parts:
            for u in part.get("videos") or []:
                if u and u not in seen:
                    seen.add(u)
                    out.append(u)
        return out

    def local_map(self, post: dict) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for n, url in enumerate(self._urls(post)):
            name = f"{post['id']}-{n}.mp4"
            if SAFE_VID.match(name) and (self.dir / name).is_file():
                mapping[url] = f"/vid/{name}"
        return mapping

    def enqueue(self, post: dict) -> None:
        for n, url in enumerate(self._urls(post)):
            name = f"{post['id']}-{n}.mp4"
            if not SAFE_VID.match(name) or (self.dir / name).is_file():
                continue
            with self._lock:
                if name in self._inflight:
                    continue
                self._inflight.add(name)
            self.pool.submit(self._fetch, url, name)

    def _fetch(self, url: str, name: str) -> None:
        dest = self.dir / name
        tmp = self.dir / f".{name}.tmp"
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit() and int(cl) > MAX_VIDEO_BYTES:
                    return
                total = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_VIDEO_BYTES:
                            tmp.unlink(missing_ok=True)
                            return
                        f.write(chunk)
            if total > 0:
                os.replace(tmp, dest)
            else:
                tmp.unlink(missing_ok=True)
        except Exception:
            tmp.unlink(missing_ok=True)
        finally:
            with self._lock:
                self._inflight.discard(name)


def _has_content(post: dict) -> bool:
    """Skip completely blank archived posts (e.g. older X Articles before article extraction)."""
    return bool(
        (post.get("text") or "").strip()
        or post.get("images")
        or post.get("image_files")
        or post.get("videos")
        or post.get("has_video")
        or post.get("quote")
        or post.get("card")
        or post.get("thread")
    )


def load_posts() -> dict[str, dict]:
    raw = {}
    for row in store.read_jsonl(store.SCORE_LOG):
        if not row.get("is_ad") and "id" in row:
            raw[row["id"]] = row  # later runs win
    store.hydrate_reply_context(raw)
    return {pid: row for pid, row in raw.items() if _has_content(row)}


def claude_score(post: dict) -> float:
    s = post.get("scoring") or {}
    return 0.0 if s.get("rejected") else float(s.get("score") or 0)


def post_week(post: dict) -> str:
    """ISO week bucket (e.g. '2026-W50') from run timestamp, falling back to created_at."""
    raw = post.get("run") or ""
    if raw:
        try:
            y, w, _ = datetime.strptime(raw, "%Y-%m-%dT%H%M%SZ").isocalendar()
            return f"{y}-W{w:02d}"
        except ValueError:
            pass
    raw = post.get("created_at") or ""
    if raw:
        try:
            y, w, _ = datetime.fromisoformat(raw.replace("Z", "+00:00")).isocalendar()
            return f"{y}-W{w:02d}"
        except ValueError:
            pass
    return "unknown"


def load_model_scores(path: Path | None) -> dict[str, dict]:
    """Load ensemble scores ({id: {score, std, scores}}) if available."""
    if not path or not path.is_file():
        return {}
    out: dict[str, dict] = {}
    for row in store.read_jsonl(path):
        pid = row.get("id")
        if pid and isinstance(row.get("score"), (int, float)):
            sc = float(row["score"])
            arr = row.get("scores")
            if isinstance(arr, list) and arr:
                arr_f = [float(x) for x in arr]
            else:
                arr_f = [sc]
            std = float(row.get("std") or 0.0)
            out[pid] = {"score": sc, "std": std, "scores": arr_f}
    return out


def load_alt_scores(path: Path | None) -> dict[str, float]:
    """Load optional secondary-scorer scores from JSON ({scores: {id: val}}) or JSONL ({id, score})."""
    if not path or not path.is_file():
        return {}
    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text())
            raw = data.get("scores") if isinstance(data, dict) else None
            if isinstance(raw, dict):
                return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        except Exception:
            return {}
        return {}
    out: dict[str, float] = {}
    for row in store.read_jsonl(path):
        pid = row.get("id")
        sc = row.get("score")
        if pid and isinstance(sc, (int, float)):
            out[str(pid)] = float(sc)
    return out


def _midrank_pct(ids: list[str], key_fn) -> dict[str, float]:
    """Average-rank percentile in [0, 1] so ties (e.g. rejected Claude=0) get fair midranks."""
    n = len(ids)
    if n <= 1:
        return {pid: 0.5 for pid in ids}
    vals = [(key_fn(pid), pid) for pid in ids]
    vals.sort(key=lambda x: x[0])
    pct: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (0.5 * (i + j)) / (n - 1)
        for k in range(i, j + 1):
            pct[vals[k][1]] = avg
        i = j + 1
    return pct


def _pl_bws_probs(s4: list[float]) -> list[float]:
    """Exact 12-outcome Plackett-Luce distribution over (best != worst) for 4 scores."""
    mx = max(s4)
    ex = [math.exp(x - mx) for x in s4]
    z = sum(ex)
    p_best = [v / z for v in ex]
    probs: list[float] = []
    for b in range(4):
        rem_idx = [i for i in range(4) if i != b]
        neg = [-s4[i] for i in rem_idx]
        mn = max(neg)
        en = [math.exp(x - mn) for x in neg]
        zn = sum(en)
        for v in en:
            probs.append(p_best[b] * (v / zn))
    return probs


def _entropy_bits(probs: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-12)


def bald_bits(score_lists: list[list[float]]) -> float:
    """Exact BALD mutual information I(Y; theta | S) in bits for a 4-post screen.

    score_lists: length-4 list where score_lists[i] is the M-seed ensemble scores for post i.
    """
    m = min(len(xs) for xs in score_lists)
    if m < 2:
        return 0.0
    per_model = [_pl_bws_probs([score_lists[i][k] for i in range(4)]) for k in range(m)]
    mean_p = [sum(pm[j] for pm in per_model) / m for j in range(12)]
    h_total = _entropy_bits(mean_p)
    h_mean = sum(_entropy_bits(pm) for pm in per_model) / m
    return max(0.0, h_total - h_mean)


class Sampler:
    """Picks 4 posts from either the training pool (earlier ~80% of weeks) or the
    chronological holdout pool (latest ~20% of weeks), favouring posts shown least so far.
    Mixing freely within each pool gives full variety and a richer BALD candidate set
    while keeping future-week validation 100% leak-free.

    When model ensemble scores are provided, drives active learning off them (+ all
    pairwise disagreements among the model, baseline rubric scores, and optional alt scorer):
      - 30% bald-top: max BALD info gain over top-25% UCB (mean + 2*std)
      - 21% pairwise disagreements (split evenly across available scorer pairs:
            disagree-model-rubric, plus disagree-model-alt & disagree-alt-rubric when
            alt scores cover the pool; each screen shows 2 A>>B + 2 B>>A)
      - 15% model-top-vs-top: all 4 from model's top 15%
      - 14% model-stratified: 1 each from 0-25%, 25-60%, 60-85%, 85-100%
      - 10% model-near-bar: all 4 from model's 75-92% band
      - 10% uniform: full pool random exploration

    Without model scores, falls back to the rubric-stratified mix.
    """

    def __init__(self, posts: dict[str, dict], model_scores: dict[str, dict] | None = None,
                 alt_scores: dict[str, float] | None = None, val_fraction: float = 0.20):
        self.posts = posts
        self.model = model_scores or {}
        self.alt = alt_scores or {}
        self.shown: Counter[str] = Counter()
        for row in store.read_jsonl(LABELS) if LABELS.exists() else []:
            self.shown.update(row.get("shown") or [])
        by_week: dict[str, list[str]] = defaultdict(list)
        for pid, post in posts.items():
            by_week[post_week(post)].append(pid)
        weeks = sorted(by_week)
        self.weeks = weeks
        # Split whole ISO weeks into train (earlier ~80%) vs val (latest ~20%).
        val_weeks: set[str] = set()
        val_count = 0
        target_val = round(len(posts) * val_fraction)
        for w in reversed(weeks[1:]):
            val_weeks.add(w)
            val_count += len(by_week[w])
            if val_count >= target_val:
                break
        self.val_weeks = sorted(val_weeks)
        self.train_pool = [pid for w in weeks if w not in val_weeks for pid in by_week[w]]
        self.val_pool = [pid for w in weeks if w in val_weeks for pid in by_week[w]]
        if len(self.train_pool) < 4 or len(self.val_pool) < 4:
            self.train_pool = list(posts)
            self.val_pool = []
        self._pct_cache: dict[tuple[str, int], dict[str, float]] = {}

    def _pool(self, ids: list[str], k: int, taken: set[str]) -> list[str]:
        ids = [i for i in ids if i not in taken]
        random.shuffle(ids)
        ids.sort(key=lambda i: self.shown[i])  # stable: random within equal counts
        return ids[:k]

    def uncount(self, ids: list[str]) -> None:
        for i in ids:
            if self.shown[i] > 0:
                self.shown[i] -= 1

    def _disagree_pair(self, ids: list[str], key_a, key_b) -> list[str]:
        """Pick 2 posts where A >> B and 2 where B >> A in midrank percentile space."""
        pct_a = _midrank_pct(ids, key_a)
        pct_b = _midrank_pct(ids, key_b)
        by_diff = sorted(ids, key=lambda i: pct_a[i] - pct_b[i])
        k_tail = max(8, min(len(by_diff) // 2, int(0.10 * len(by_diff))))
        out = self._pool(by_diff[-k_tail:], 2, set())
        out += self._pool(by_diff[:k_tail], 2, set(out))
        return out

    def _active_batch(self, pool: list[str]) -> tuple[list[str], str]:
        scored = [i for i in pool if i in self.model]
        ranked = sorted(scored, key=lambda i: self.model[i]["score"])
        n = len(ranked)
        q25, q60, q75, q85, q92 = int(0.25 * n), int(0.60 * n), int(0.75 * n), int(0.85 * n), int(0.92 * n)
        has_ens = any(len(self.model[i]["scores"]) >= 2 for i in scored[:20])
        r = random.random()

        if r < 0.30 and has_ens:
            mode = "bald-top"
            # Upper-confidence-bound top 25% of this pool (catches top-vs-top + uncertain dark horses).
            ucb_ranked = sorted(scored, key=lambda i: self.model[i]["score"] + 2.0 * self.model[i]["std"])
            ucb_top = ucb_ranked[max(0, min(q75, n - 30)):]
            cand_pool = self._pool(ucb_top, min(len(ucb_top), 120), set())
            best_ids, best_info = [], -1.0
            if len(cand_pool) >= 4:
                for _ in range(64):
                    cand = random.sample(cand_pool, 4)
                    info = bald_bits([self.model[i]["scores"] for i in cand])
                    if info > best_info:
                        best_info, best_ids = info, cand
            out = best_ids
        elif r < 0.51:
            # All available pairwise disagreements across (model, baseline rubric, optional alt scorer).
            alt_unshown = [i for i in scored if i in self.alt and self.shown[i] == 0]
            pairs: list[tuple[str, list[str], object, object]] = [
                ("disagree-model-rubric", scored,
                 lambda i: self.model[i]["score"], lambda i: claude_score(self.posts[i])),
            ]
            if len(alt_unshown) >= 20:
                alt_pool = [i for i in scored if i in self.alt]
                pairs.append((
                    "disagree-model-alt", alt_pool,
                    lambda i: self.model[i]["score"], lambda i: self.alt[i],
                ))
                pairs.append((
                    "disagree-alt-rubric", alt_pool,
                    lambda i: self.alt[i], lambda i: claude_score(self.posts[i]),
                ))
            mode, pair_ids, fn_a, fn_b = random.choice(pairs)
            out = self._disagree_pair(pair_ids, fn_a, fn_b)
        elif r < 0.66:
            mode = "model-top-vs-top"
            out = self._pool(ranked[q85:], 4, set())
        elif r < 0.80:
            mode, out = "model-stratified", []
            bands = (ranked[:q25], ranked[q25:q60], ranked[q60:q85], ranked[q85:])
            for band in bands:
                out += self._pool(band, 1, set(out))
        elif r < 0.90:
            mode = "model-near-bar"
            out = self._pool(ranked[q75:max(q75 + 4, q92)], 4, set())
        else:
            mode = "uniform"
            out = self._pool(pool, 4, set())
        if len(out) < 4:
            out += self._pool(pool, 4 - len(out), set(out))
        return out, mode

    def batch(self) -> tuple[list[str], str, str]:
        if self.val_pool and random.random() < 0.20:
            split, pool = "val", self.val_pool
        else:
            split, pool = "train", self.train_pool

        if self.model and sum(1 for i in pool if i in self.model) >= 20:
            out, mode = self._active_batch(pool)
        else:
            ranked = sorted(pool, key=lambda i: claude_score(self.posts[i]))
            r = random.random()
            if r < 0.35:
                mode = "top-vs-top"
                out = self._pool([i for i in ranked if claude_score(self.posts[i]) >= 6.5], 4, set())
            elif r < 0.70:
                mode, out = "stratified", []
                bands = (
                    [i for i in ranked if claude_score(self.posts[i]) < 4.0],
                    [i for i in ranked if 4.0 <= claude_score(self.posts[i]) < 6.0],
                    [i for i in ranked if 6.0 <= claude_score(self.posts[i]) < 7.5],
                    [i for i in ranked if claude_score(self.posts[i]) >= 7.5],
                )
                for band in bands:
                    out += self._pool(band, 1, set(out))
            elif r < 0.85:
                mode = "near-bar"
                out = self._pool([i for i in ranked if 5.5 <= claude_score(self.posts[i]) <= 7.5], 4, set())
            else:
                mode, out = "uniform", self._pool(ranked, 4, set())
            if len(out) < 4:
                out += self._pool(ranked, 4 - len(out), set(out))
        random.shuffle(out)
        self.shown.update(out)
        # Max week of the 4 posts stays strictly inside train (< val_weeks[0]) or val (>= val_weeks[0]).
        week = max(post_week(self.posts[i]) for i in out)
        return out, mode, f"{split}:{week}"


def _local_image_map(post: dict) -> dict[str, str]:
    """Map archived image URLs to local /img/<filename> paths when available on disk."""
    mapping: dict[str, str] = {}

    def _add_pairings(urls: list[str], files: list[str]) -> None:
        for fname in files:
            if not SAFE_IMG.match(fname) or not (store.IMAGES_DIR / fname).exists():
                continue
            stem = fname.rsplit(".", 1)[0]
            idx_str = stem.rsplit("-", 1)[-1]
            if idx_str.isdigit():
                idx = int(idx_str)
                if idx < len(urls):
                    mapping[urls[idx]] = f"/img/{fname}"

    files = post.get("image_files") or []
    if files:
        urls = (
            list(post.get("images") or [])
            + list((post.get("quote") or {}).get("images") or [])
            + [u for part in post.get("thread") or [] for u in part.get("images") or []]
            + [u for part in post.get("reply_to") or [] for u in part.get("images") or []]
        )
        _add_pairings(urls, files)
    for part in post.get("reply_to") or []:
        if part.get("image_files"):
            _add_pairings(list(part.get("images") or []), part["image_files"])
    return mapping


def public(post: dict, vcache: VideoCache | None = None) -> dict:
    keys = ("id", "url", "author", "created_at", "text", "images", "videos", "has_video",
            "quote", "card", "social_context", "is_reply", "reply_to", "thread",
            "community_note", "metrics", "source")
    out = {k: post.get(k) for k in keys}
    out["local_images"] = _local_image_map(post)
    out["local_videos"] = vcache.local_map(post) if vcache else {}
    out["week"] = post_week(post)
    return out


def stats() -> dict:
    rows = store.read_jsonl(LABELS) if LABELS.exists() else []
    done = [r for r in rows if not r.get("skip")]
    return {
        "screens": len(done),
        "pairs": 5 * len(done),
        "skipped": len(rows) - len(done),
    }


class Handler(BaseHTTPRequestHandler):
    posts: dict[str, dict] = {}
    sampler: Sampler
    vcache: VideoCache

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store",
              extra_headers: dict[str, str] | None = None) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_video(self, path: Path) -> None:
        data = path.read_bytes()
        total = len(data)
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s, _, end_s = rng[len("bytes="):].partition(",")[0].partition("-")
            try:
                start = int(start_s) if start_s else max(0, total - int(end_s))
                end = int(end_s) if (start_s and end_s) else total - 1
            except ValueError:
                return self._send(416, b"", "text/plain", extra_headers={"Content-Range": f"bytes */{total}"})
            end = min(end, total - 1)
            if start < 0 or start > end or start >= total:
                return self._send(416, b"", "text/plain", extra_headers={"Content-Range": f"bytes */{total}"})
            return self._send(206, data[start:end + 1], "video/mp4", cache="private, max-age=3600",
                              extra_headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{total}"})
        self._send(200, data, "video/mp4", cache="private, max-age=3600", extra_headers={"Accept-Ranges": "bytes"})

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/next":
            ids, mode, week = self.sampler.batch()
            self._json({"posts": [public(self.posts[i], self.vcache) for i in ids],
                        "sampler": mode, "week": week, "stats": stats()})
        elif self.path.startswith("/img/"):
            name = self.path[len("/img/"):]
            if not SAFE_IMG.match(name):
                return self._send(400, b"bad image name", "text/plain")
            path = store.IMAGES_DIR / name
            if not path.is_file():
                return self._send(404, b"not found", "text/plain")
            ext = path.suffix.lower()
            ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                     ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "application/octet-stream")
            self._send(200, path.read_bytes(), ctype, cache="private, max-age=3600")
        elif self.path.startswith("/vid/"):
            name = self.path[len("/vid/"):]
            if not SAFE_VID.match(name):
                return self._send(400, b"bad video name", "text/plain")
            path = self.vcache.dir / name
            if not path.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send_video(path)
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/label":
            shown = body.get("shown") or []
            if len(shown) != 4 or any(i not in self.posts for i in shown):
                return self._json({"error": "bad batch"}, 400)
            skip = bool(body.get("skip"))
            best, worst = body.get("best"), body.get("worst")
            if not skip and (best not in shown or worst not in shown or best == worst):
                return self._json({"error": "need distinct best and worst"}, 400)
            ms = body.get("ms")
            model_map = {
                i: round(self.sampler.model[i]["score"], 3)
                for i in shown if i in self.sampler.model
            }
            alt_map = {
                i: round(self.sampler.alt[i], 3)
                for i in shown if i in self.sampler.alt
            }
            raw_wk = body.get("week") or ""
            split_tag, _, wk_clean = raw_wk.partition(":")
            if not wk_clean:
                wk_clean = raw_wk or max(post_week(self.posts[i]) for i in shown)
                split_tag = None
            row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "shown": shown, "best": None if skip else best,
                   "worst": None if skip else worst,
                   "skip": skip,
                   "claude": {i: claude_score(self.posts[i]) for i in shown},
                   "model": model_map or None,
                   "alt": alt_map or None,
                   "sampler": body.get("sampler"),
                   "split": split_tag,
                   "week": wk_clean,
                   "ms": int(ms) if isinstance(ms, (int, float)) and ms >= 0 else None}
            store.append_jsonl(LABELS, [row])
            if not skip:
                for pid in shown:
                    self.vcache.enqueue(self.posts[pid])
            self._json({"ok": True, "stats": stats(), "claude": row["claude"], "model": model_map})
        elif self.path == "/api/undo":
            rows = store.read_jsonl(LABELS) if LABELS.exists() else []
            if not rows:
                return self._json({"error": "nothing to undo"}, 400)
            store.write_jsonl(LABELS, rows[:-1])
            last = rows[-1]
            self.sampler.uncount(last.get("shown") or [])
            self._json({"posts": [public(self.posts[i], self.vcache) for i in last["shown"]],
                        "label": last, "stats": stats()})
        else:
            self._send(404, b"not found", "text/plain")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xdigest labeller</title>
<style>
:root { --bg:#f6f6f4; --card:#fff; --ink:#16181c; --dim:#6b7076; --line:#e3e3df;
  --best:#1a7f37; --worst:#c2410c; --accent:#2563eb; --quote:#f3f3f0; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f1012; --card:#18191c; --ink:#e7e9ea;
  --dim:#8b9096; --line:#2a2c30; --best:#3fb950; --worst:#f0883e; --accent:#58a6ff; --quote:#202226; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
  padding:10px 16px; display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
header b { font-size:15px; }
#prompt { font-weight:600; }
#prompt.best { color:var(--best); } #prompt.worst { color:var(--worst); }
.stat, .keys { color:var(--dim); font-size:13px; }
.keys kbd { border:1px solid var(--line); border-radius:4px; padding:0 4px; font:12px ui-monospace, monospace; }
header .sp { flex:1; }
button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
  border-radius:8px; padding:5px 10px; cursor:pointer; }
button:hover { border-color:var(--dim); }
main { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:12px; padding:12px 16px 40px; }
@media (max-width:1300px) { main { grid-template-columns:repeat(2, minmax(0,1fr)); } }
@media (max-width:700px) { main { grid-template-columns:1fr; } }
.post { background:var(--card); border:2px solid var(--line); border-radius:14px; padding:12px;
  display:flex; flex-direction:column; gap:8px; min-width:0; cursor:pointer; position:relative;
  max-height:calc(100vh - 90px); overflow-y:auto; }
@media (max-width:700px) { .post { max-height:none; } }
.post.best { border-color:var(--best); box-shadow:0 0 0 3px color-mix(in srgb, var(--best) 25%, transparent); }
.post.worst { border-color:var(--worst); opacity:.72; }
.badge { position:absolute; top:7px; right:30px; font-size:12px; font-weight:700; padding:1px 8px;
  border-radius:10px; color:#fff; display:none; }
.post.best .badge.b { display:block; background:var(--best); }
.post.worst .badge.w { display:block; background:var(--worst); }
.num { position:absolute; top:8px; right:10px; color:var(--dim); font:600 13px ui-monospace, monospace; }
.ctx { color:var(--dim); font-size:12px; }
.who .name { font-weight:700; } .who .handle { color:var(--dim); margin-left:6px; }
.text { white-space:pre-wrap; overflow-wrap:anywhere; }
.media { display:grid; gap:4px; grid-template-columns:repeat(2, 1fr); border-radius:10px; overflow:hidden; }
.media.n1 { grid-template-columns:1fr; }
.media img, .media video { width:100%; max-height:420px; object-fit:cover; display:block; background:#0002; }
.media.n1 img, .media.n1 video { object-fit:contain; }
.vidwrap { position:relative; }
.vidtag { position:absolute; bottom:6px; left:6px; background:rgba(0,0,0,.72); color:#fff;
  font-size:11px; padding:2px 6px; border-radius:6px; pointer-events:none; }
.replyto { border-left:3px solid var(--line); padding-left:10px; display:flex; flex-direction:column;
  gap:6px; font-size:13px; color:var(--dim); }
.replyto .text { color:var(--ink); opacity:.85; }
.quote { border:1px solid var(--line); background:var(--quote); border-radius:10px; padding:8px;
  display:flex; flex-direction:column; gap:6px; font-size:14px; }
.lcard { border:1px solid var(--line); border-radius:10px; padding:8px; font-size:13px; color:var(--dim); }
.note { border-left:3px solid var(--accent); padding-left:8px; font-size:13px; color:var(--dim); }
.thread { border-left:2px solid var(--line); padding-left:10px; display:flex; flex-direction:column; gap:8px; font-size:14px; }
.meta { color:var(--dim); font-size:12px; display:flex; gap:10px; flex-wrap:wrap; margin-top:auto; }
.meta a { color:var(--dim); }
.claude { font-weight:600; }
#toast { position:fixed; bottom:16px; left:50%; transform:translateX(-50%); background:var(--ink); color:var(--bg);
  padding:8px 14px; border-radius:10px; font-size:13px; opacity:0; transition:opacity .2s; pointer-events:none; }
#toast.on { opacity:.92; }
</style></head><body>
<header>
  <b>xdigest labeller</b>
  <span id="prompt"></span>
  <span class="sp"></span>
  <span class="stat" id="stat"></span>
  <span class="keys"><kbd>1</kbd>–<kbd>4</kbd> best, then worst · <kbd>␣</kbd> skip ·
    <kbd>u</kbd> undo · <kbd>c</kbd> Claude scores</span>
  <button id="skip">Skip</button>
  <button id="undo">Undo</button>
</header>
<main id="grid"></main>
<div id="toast"></div>
<script>
const $ = s => document.querySelector(s);
let batch = null, best = null, worst = null, stashedBatch = null, showClaude = false, busy = false, shownAt = 0;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;   // never innerHTML: post text is untrusted
  return e;
}
function safeHref(u) { try { const x = new URL(u); return /^https?:$/.test(x.protocol) ? x.href : null; } catch { return null; } }
function link(href, text) { const a = el("a", null, text); const h = safeHref(href); if (h) { a.href = h; a.target = "_blank"; a.rel = "noopener noreferrer"; } a.onclick = e => e.stopPropagation(); return a; }
function fmt(n) { return n == null ? "–" : n >= 1e6 ? (n/1e6).toFixed(1)+"M" : n >= 1e3 ? (n/1e3).toFixed(1)+"k" : String(n); }

function makeImg(url, localMap) {
  const i = el("img");
  const local = localMap && localMap[url];
  i.src = local || url;
  if (local && url) {
    i.onerror = () => { i.onerror = null; i.src = url; };
  }
  i.loading = "lazy";
  i.referrerPolicy = "no-referrer";
  return i;
}

function makeVideo(vidUrl, posterUrl, localImgs, localVids) {
  const wrap = el("div", "vidwrap");
  const poster = (localImgs && posterUrl && localImgs[posterUrl]) || posterUrl || "";
  const localVid = localVids && localVids[vidUrl];
  const v = el("video");
  v.src = localVid || vidUrl;
  if (poster) v.poster = poster;
  v.muted = true; v.loop = true; v.controls = true; v.playsInline = true; v.preload = "metadata";
  v.onclick = e => e.stopPropagation();
  v.onerror = () => {
    if (localVid && v.src.endsWith(localVid)) { v.src = vidUrl; return; }
    wrap.replaceChildren();
    if (poster) wrap.append(makeImg(posterUrl, localImgs));
    wrap.append(el("div", "vidtag", "▶ video unavailable (thumbnail only)"));
  };
  wrap.append(v);
  return wrap;
}

function media(part, localImgs, localVids) {
  const seen = new Set(), imgs = [];
  for (const u of part.images || []) { const k = u.split("?")[0]; if (!seen.has(k)) { seen.add(k); imgs.push(u); } }
  const vids = [...(part.videos || [])];
  if (!imgs.length && !vids.length) return null;
  const box = el("div", "media");
  for (const u of imgs.slice(0, 4)) {
    if (u.includes("video_thumb") && vids.length) {
      box.append(makeVideo(vids.shift(), u, localImgs, localVids));
    } else {
      box.append(makeImg(u, localImgs));
    }
  }
  for (const u of vids) {
    if (box.children.length >= 4) break;
    box.append(makeVideo(u, null, localImgs, localVids));
  }
  box.classList.add("n" + Math.min(box.children.length, 4));
  return box;
}

function who(a) { const w = el("div", "who"); w.append(el("span", "name", a?.name || "?"), el("span", "handle", "@" + (a?.handle || "?"))); return w; }

function render(p, idx) {
  const n = idx + 1, localImgs = p.local_images || {}, localVids = p.local_videos || {};
  const c = el("div", "post"); c.dataset.id = p.id;
  c.append(el("span", "badge b", "BEST"), el("span", "badge w", "WORST"), el("span", "num", n));
  const ctx = [p.social_context, p.is_reply && !(p.reply_to && p.reply_to.length) ? "reply" : null, p.source, p.week].filter(Boolean).join(" · ");
  if (ctx) c.append(el("div", "ctx", ctx));
  if (p.reply_to && p.reply_to.length) {
    const rt = el("div", "replyto");
    rt.append(el("div", "ctx", "↩ In reply to"));
    for (const parent of p.reply_to) {
      rt.append(who(parent.author));
      if (parent.text) rt.append(el("div", "text", parent.text));
      const pm = media(parent, localImgs, localVids); if (pm) rt.append(pm);
    }
    c.append(rt);
  }
  c.append(who(p.author));
  const thread = p.thread && p.thread.length ? p.thread : null;
  if (p.text) c.append(el("div", "text", p.text));
  const m = media(p, localImgs, localVids); if (m) c.append(m);
  if (thread) {
    const t = el("div", "thread");
    for (const part of thread.slice(0, 6)) { if (part.text) t.append(el("div", "text", part.text)); const mm = media(part, localImgs, localVids); if (mm) t.append(mm); }
    if (thread.length > 6) t.append(el("div", "ctx", `…${thread.length - 6} more in thread`));
    c.append(t);
  }
  if (p.quote) {
    const q = el("div", "quote"); q.append(who(p.quote.author));
    if (p.quote.text) q.append(el("div", "text", p.quote.text));
    const qm = media(p.quote, localImgs, localVids); if (qm) q.append(qm);
    c.append(q);
  }
  if (p.card) { const lc = el("div", "lcard"); lc.append(link(p.card.href, "🔗 " + (p.card.text || p.card.href))); c.append(lc); }
  if (p.community_note) c.append(el("div", "note", "Community note: " + p.community_note));
  const mt = p.metrics || {}, meta = el("div", "meta");
  meta.append(el("span", null, `♥ ${fmt(mt.likes)}`), el("span", null, `⟲ ${fmt(mt.reposts)}`),
              el("span", null, `👁 ${fmt(mt.views)}`), link(p.url, "open on X"));
  const cl = el("span", "claude"); cl.hidden = true; meta.append(cl);
  c.append(meta);
  c.onclick = () => pick(p.id);
  return c;
}

function paint() {
  for (const c of document.querySelectorAll(".post")) {
    const id = c.dataset.id;
    c.classList.toggle("best", id === best);
    c.classList.toggle("worst", id === worst);
  }
  const pr = $("#prompt");
  pr.className = best ? "worst" : "best";
  pr.textContent = !best ? "Pick BEST" : !worst ? "Now WORST" : "";
}

function showScores(scores) {
  for (const c of document.querySelectorAll(".post")) {
    const s = c.querySelector(".claude"); const v = scores ? scores[c.dataset.id] : null;
    s.hidden = !(showClaude && v != null); s.textContent = v != null ? `Claude ${v}` : "";
  }
}

function load(data, label) {
  batch = data;
  best = label?.best || null;
  worst = label?.worst || null;
  shownAt = performance.now();
  const g = $("#grid"); g.replaceChildren(...data.posts.map((p, i) => render(p, i)));
  paint(); setStats(data.stats); window.scrollTo(0, 0);
  showScores(label?.claude);
}
function setStats(s) {
  if (s) $("#stat").textContent = `${s.screens} screens · ~${s.pairs} pairs · ${s.skipped} skipped`;
}
function toast(t) { const e = $("#toast"); e.textContent = t; e.classList.add("on"); clearTimeout(toast.h); toast.h = setTimeout(() => e.classList.remove("on"), 1600); }

async function next() {
  if (stashedBatch) {
    const restored = stashedBatch;
    stashedBatch = null;
    load(restored);
    return;
  }
  const r = await fetch("/api/next");
  load(await r.json());
}

function pick(id) {
  if (busy) return;
  if (id === best) best = worst = null;
  else if (!best) best = id;
  else worst = id;
  paint();
  if (best && worst) submit(false);
}

async function submit(skip) {
  if (busy) return;
  busy = true;
  const ms = Math.round(performance.now() - shownAt);
  const body = {
    shown: batch.posts.map(p => p.id), best, worst, skip,
    sampler: batch.sampler, week: batch.week, ms,
  };
  const r = await fetch("/api/label", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) { toast(j.error || "error"); busy = false; return; }
  if (stashedBatch && j.stats) stashedBatch.stats = j.stats;
  if (showClaude) { showScores(j.claude); await new Promise(res => setTimeout(res, 900)); }
  setTimeout(async () => { await next(); busy = false; }, showClaude ? 0 : 220);
}
async function undo() {
  if (busy) return;
  if (best || worst) {
    best = worst = null;
    paint();
    toast("Cleared selection");
    return;
  }
  const r = await fetch("/api/undo", { method: "POST" }); const j = await r.json();
  if (!r.ok) return toast(j.error);
  if (batch && !stashedBatch) stashedBatch = batch;
  load({ posts: j.posts, sampler: j.label.sampler, week: j.label.week, stats: j.stats }, {});
  toast("Undone previous screen: pick again");
}

document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey || !batch) return;
  const k = e.key.toLowerCase();
  const n = "1234".indexOf(e.key);
  if (n >= 0 && batch.posts[n]) { pick(batch.posts[n].id); e.preventDefault(); }
  else if (e.key === " ") { e.preventDefault(); submit(true); }
  else if (k === "u") undo();
  else if (k === "c") { showClaude = !showClaude; toast(showClaude ? "Claude scores shown after each pick" : "Claude scores hidden"); }
});
$("#skip").onclick = () => submit(true);
$("#undo").onclick = undo;
next();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Local 4-tile Best-Worst labeller for xdigest.")
    parser.add_argument("--scores", type=Path, default=DEFAULT_MODEL_SCORES,
                        help="Ensemble scores JSONL for active learning (auto-used if present)")
    parser.add_argument("--alt-scores", type=Path, default=DEFAULT_ALT_SCORES,
                        help="Optional secondary scores JSON/JSONL for 3-way pairwise disagreement sampling")
    parser.add_argument("--claude-sampler", action="store_true",
                        help="Force legacy baseline sampler even if model scores exist")
    args = parser.parse_args()

    posts = load_posts()
    if len(posts) < 4:
        sys.exit(f"need at least 4 scored posts in {store.SCORE_LOG}")
    model_sc = {} if args.claude_sampler else load_model_scores(args.scores)
    alt_sc = {} if args.claude_sampler else load_alt_scores(args.alt_scores)
    Handler.posts = posts
    Handler.sampler = Sampler(posts, model_scores=model_sc, alt_scores=alt_sc)
    Handler.vcache = VideoCache()
    mode_desc = (f"active sampler ({len(model_sc)} primary, {len(alt_sc)} alt)"
                 if model_sc else "baseline sampler")
    print(f"{len(posts)} posts across {len(Handler.sampler.weeks)} weeks [{mode_desc}]; "
          f"labels -> {LABELS}\nhttp://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
