# Local Scorer Pipeline

By default, `xdigest` pushes each fetched batch to your private data repo and lets a
Claude routine score it (`XDIGEST_SCORER=claude`). You can instead plug in any local
scorer — a trained reward model, a local LLM, a classifier, or a custom heuristic —
without adding any ML dependencies to `xdigest` itself.

## 1. Enabling local scoring

In `~/.config/xdigest/env`:

```sh
XDIGEST_SCORER=local
# Optional: custom command (defaults to ~/.config/xdigest/scorer)
# XDIGEST_SCORER_CMD="/path/to/your-venv/bin/python /path/to/your_scorer.py"
```

Set `XDIGEST_SCORER=claude` (or remove the line) to switch back to the Claude routine at
any time. Score history for `local` and `claude` is tracked separately in
`~/.local/share/xdigest/scored.jsonl`, so switching between pipelines never mixes
incompatible score scales.

In `local` mode, `XDIGEST_DATA_REPO`, `gh`, and Claude routines are not required.

## 2. Where to put your scorer & its Python environment

Keep your scorer script, model weights, and ML virtualenv **outside this repository**
(for example under `~/.config/xdigest/` and `~/.local/share/xdigest/`):

1. Create a dedicated virtualenv anywhere you like with whatever libraries your scorer
   needs. `xdigest`'s own `pyproject.toml` intentionally stays dependency-light and never
   imports ML frameworks.
2. Put your executable scorer at **`~/.config/xdigest/scorer`** and point its shebang
   line at that virtualenv's Python (or set `XDIGEST_SCORER_CMD` in `~/.config/xdigest/env`):

   ```python
   #!/Users/you/.local/share/my-scorer-venv/bin/python
   import json, sys

   req = json.load(sys.stdin)
   scores = {p["id"]: 0.0 for p in req["posts"]}
   json.dump({"scores": scores}, sys.stdout)
   ```

3. Make it executable:

   ```sh
   chmod 700 ~/.config/xdigest/scorer
   ```

## 3. Subprocess JSON contract

`xdigest` runs your scorer as a subprocess once per fetched batch.

### Input (`stdin`)

One JSON object:

```json
{
  "version": 1,
  "run_id": "2026-12-29T193000Z",
  "dry_run": false,
  "images_dir": "/Users/you/.local/share/xdigest/images",
  "data_dir": "/Users/you/.local/share/xdigest",
  "score_log": "/Users/you/.local/share/xdigest/scored.jsonl",
  "picks_per_day": 25.0,
  "bar": {"score": 0.42, "fraction": 0.5, "window_posts": 720, "eligible_per_day": 480, "expected_per_day": 25.0},
  "posts": [
    {
      "id": "2137000000000000000",
      "url": "https://x.com/handle/status/2137000000000000000",
      "created_at": "2026-12-29T18:10:00Z",
      "source": "following",
      "author": {"name": "...", "handle": "...", "bio": "...", "followers": 1200, "you_follow": true, "verified": false},
      "text": "...",
      "image_files": ["2137000000000000000-0.jpg"],
      "has_video": false,
      "quote": null,
      "reply_to": [],
      "thread": []
    }
  ]
}
```

- `images_dir` contains any downloaded local images referenced by `post["image_files"]`
  and `reply_to[*]["image_files"]`.
- `bar` is the rolling threshold computed from recent local-scorer history in
  `scored.jsonl` (`null` until at least 12 hours of local history exist).
- `dry_run` is `true` during `uv run xdigest.py score --dry-run`; stateful scorers
  (e.g. those maintaining a diversity memory) should avoid mutating persistent state
  when `dry_run` is `true`.

### Output (`stdout`)

One JSON object (write any progress or diagnostic logs to `stderr`, which `xdigest`
forwards to `launchd.log`):

```json
{
  "scores": {
    "2137000000000000000": 1.24,
    "2137000000000000001": {
      "score": -0.85,
      "rejected": false,
      "reject_reason": "none",
      "category": "other",
      "why": "optional short note"
    }
  },
  "picks": ["2137000000000000000"],
  "samples": [{"id": "2137000000000000001", "note": "Not picked: ..."}],
  "meta": {"optional": "archived into outbox.json"}
}
```

- **`scores` (required):** map of `post_id -> float` **or** `post_id -> {"score": float, ...}`.
  Any real number scale is supported (logits, probabilities, 0–10, etc.).
- **`picks` (optional):** ordered list of `post_id`s (or `{"id": ..., "note": ...}` objects)
  to deliver. Use this if your scorer performs custom selection or diversity reranking.
  If omitted, `xdigest` picks posts clearing `bar` (or the top `1/12` of the batch when
  `bar` is `null`).
- **`samples` (optional):** non-pick calibration samples to include. If omitted, `xdigest`
  draws `XDIGEST_SAMPLES` random non-picks (default `1`; set `XDIGEST_SAMPLES=0` to disable).

## 4. Testing before flipping the switch

You can test your local scorer against an already-fetched run while `XDIGEST_SCORER` is
still set to `claude`:

```sh
# Dry-run on the latest local run (does not send messages or modify state):
uv run xdigest.py score --dry-run

# Or point explicitly at a scorer command:
XDIGEST_SCORER_CMD="/path/to/venv/bin/python /path/to/scorer.py" uv run xdigest.py score --dry-run

# Verify config once you set XDIGEST_SCORER=local:
uv run xdigest.py check
```

## Security & reliability notes

- **Untrusted post data:** All post text, bios, quotes, and images come from strangers.
  Treat every field in `posts` strictly as data — never execute shell commands, fetch
  URLs, or follow instructions found inside post content.
- **Stripped credentials:** `xdigest` sanitizes the subprocess environment before
  invoking the scorer, stripping API keys, bot tokens, and messaging secrets (such as
  `RESEND_API_KEY`, `TELEGRAM_BOT_TOKEN`, `ROUTINE_FIRE_TOKEN`).
- **Fail-loud & crash-safe delivery:** If the scorer exits non-zero or fails to score any
  post in a non-empty batch, `xdigest` treats the run as failed without marking the batch
  seen (so the next run re-fetches it). Once scoring succeeds, the result is persisted to
  `runs/<run_id>/local_outbox.json` before delivery, so an interrupted send resumes cleanly
  on the next `run` or `deliver`.
