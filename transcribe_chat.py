#!/usr/bin/env python3
"""Transcribe WhatsApp voice notes (.opus) and inline them into the chat export.

Reads a WhatsApp `_chat.txt`, finds every `<adjunto: ...-AUDIO-....opus>` line,
transcribes the matching audio file with OpenAI `gpt-4o-transcribe`, and writes
`_chat_transcribed.txt` with the transcription appended to each audio line:

    [20/4/16, 07:30:48] Name: <adjunto: 00000040-AUDIO-...opus> (transcripcion: TEXT)

The original `_chat.txt` is never modified. Successful transcriptions are cached
to `transcripts.json` so re-running skips finished audios and retries only the
failures.

Usage:
    export OPENAI_API_KEY=sk-...
    python transcribe_chat.py "WhatsApp Chat - Dalbello Roberto"
    python transcribe_chat.py "WhatsApp Chat - Dalbello Roberto" --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env loader (no dependency). Sets os.environ for KEY=VALUE lines.

    Also accepts OPENAI_SECRET_KEY as an alias for OPENAI_API_KEY, which is what
    the OpenAI SDK actually reads.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)
    if "OPENAI_API_KEY" not in os.environ and os.environ.get("OPENAI_SECRET_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_SECRET_KEY"]

# Audio attachment lines, capturing the .opus filename. Group 1 is always the name.
#   iOS:     <adjunto: 00000040-AUDIO-2016-04-20-07-30-48.opus>
#   Android: PTT-20230704-WA0009.opus (archivo adjunto)
ATTACH_RE = re.compile(
    r"<adjunto:\s*([^>]*-AUDIO-[^>]*\.opus)>"
    r"|(?<![\w-])((?:PTT|AUD)-[\w-]+\.opus) \(archivo adjunto\)"
)


def attachment_name(match: re.Match) -> str:
    return match.group(1) or match.group(2)


def find_chat_file(folder: Path) -> Path | None:
    """iOS exports use _chat.txt; Android names it after the chat."""
    ios = folder / "_chat.txt"
    if ios.exists():
        return ios
    candidates = [p for p in folder.glob("*.txt") if not p.stem.endswith("_transcribed")]
    return candidates[0] if len(candidates) == 1 else None

FAIL_MARKER = "(transcripcion no disponible)"

# Context prompt: seeds known speaker names and rural/agronomy vocabulary so the
# model spells proper nouns and slang correctly. Tune for your own chat.
CONTEXT_PROMPT = (
    "Conversacion informal en espanol rioplatense (Argentina) entre Dalbello "
    "Roberto y Alejandro Rochetti. Temas de campo: maiz, trigo, soja, urea, "
    "humedad, hectareas, trilla, cosecha, camion, tractor."
)

cache_lock = Lock()


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            print(f"warn: could not read cache {path}, starting fresh", file=sys.stderr)
    return {}


def save_cache(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def transcribe_one(client, audio_path: Path, model: str, prompt: str, max_retries: int = 5) -> str:
    """Return transcription text, or raise on unrecoverable failure."""
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            # WhatsApp .opus is an Ogg/Opus container. The API rejects the
            # "opus" extension but accepts the same bytes labeled as ogg.
            data = audio_path.read_bytes()
            resp = client.audio.transcriptions.create(
                model=model,
                file=(audio_path.stem + ".ogg", data, "audio/ogg"),
                language="es",
                prompt=prompt,
            )
            return (resp.text or "").strip()
        except Exception as exc:  # noqa: BLE001 - retry on any transient API error
            status = getattr(exc, "status_code", None)
            retryable = status in (408, 409, 429, 500, 502, 503, 504) or status is None
            if attempt == max_retries or not retryable:
                raise
            print(
                f"  retry {attempt}/{max_retries} for {audio_path.name} "
                f"after error: {exc}",
                file=sys.stderr,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="WhatsApp export folder containing _chat.txt and .opus files")
    ap.add_argument("--model", default="gpt-4o-transcribe")
    ap.add_argument("--prompt", default=CONTEXT_PROMPT,
                    help="context prompt seeding speaker names and vocabulary")
    ap.add_argument("--workers", type=int, default=6, help="concurrent API requests")
    ap.add_argument("--dry-run", action="store_true", help="report counts/cost estimate, no API calls")
    args = ap.parse_args()

    load_env()

    folder = Path(args.folder)
    chat_path = find_chat_file(folder)
    if chat_path is None:
        print(f"error: no _chat.txt (or single .txt export) in {folder}", file=sys.stderr)
        return 1

    out_path = chat_path.with_name(chat_path.stem + "_transcribed.txt")
    cache_path = folder / "transcripts.json"

    # Read raw text, preserving line endings and invisible chars exactly.
    raw = chat_path.read_text(encoding="utf-8")

    # Collect referenced audio filenames in order of appearance.
    referenced: list[str] = [attachment_name(m) for m in ATTACH_RE.finditer(raw)]
    unique = list(dict.fromkeys(referenced))
    on_disk = {f for f in unique if (folder / f).exists()}
    missing = [f for f in unique if f not in on_disk]

    print(f"audio references in chat : {len(referenced)}")
    print(f"unique audio files       : {len(unique)}")
    print(f"present on disk          : {len(on_disk)}")
    print(f"missing on disk          : {len(missing)}")
    if missing:
        print(f"  (first missing: {missing[0]})")

    cache = load_cache(cache_path)
    todo = [f for f in on_disk if f not in cache]
    print(f"already cached           : {len(on_disk) - len(todo)}")
    print(f"to transcribe this run   : {len(todo)}")

    if args.dry_run:
        # Rough cost: gpt-4o-transcribe ~ $0.006/min audio. Estimate via duration
        # is unavailable without decoding; assume ~30s average.
        est_min = len(todo) * 0.5
        print(f"\n[dry-run] est ~{est_min:.0f} audio-min -> ~${est_min * 0.006:.2f} "
              f"on {args.model} (assuming 30s avg). No API calls made.")
        return 0

    if todo:
        try:
            from openai import OpenAI
        except ImportError:
            print("error: openai package not installed. Run: pip install openai", file=sys.stderr)
            return 1
        client = OpenAI()  # reads OPENAI_API_KEY from env

        done = 0
        total = len(todo)

        def work(fname: str):
            return fname, transcribe_one(client, folder / fname, args.model, args.prompt)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(work, f): f for f in todo}
            for fut in as_completed(futures):
                fname = futures[fut]
                done += 1
                try:
                    fname, text = fut.result()
                    with cache_lock:
                        cache[fname] = text
                        # Persist periodically so a crash loses little progress.
                        if done % 25 == 0:
                            save_cache(cache_path, cache)
                    preview = text[:60].replace("\n", " ")
                    print(f"[{done}/{total}] {fname}: {preview}")
                except Exception as exc:  # noqa: BLE001
                    # Not cached -> a later run retries only this one.
                    print(f"[{done}/{total}] FAILED {fname}: {exc}", file=sys.stderr)

        save_cache(cache_path, cache)

    # Rebuild the chat with transcriptions appended, line endings preserved.
    def replace(match: re.Match) -> str:
        whole = match.group(0)
        fname = attachment_name(match)
        if fname not in on_disk:
            return f"{whole} {FAIL_MARKER}"
        text = cache.get(fname)
        if not text:
            return f"{whole} {FAIL_MARKER}"
        return f"{whole} (transcripcion: {text})"

    new_raw = ATTACH_RE.sub(replace, raw)
    out_path.write_text(new_raw, encoding="utf-8")

    transcribed = sum(1 for f in on_disk if cache.get(f))
    print(f"\nwrote {out_path}")
    print(f"transcribed ok           : {transcribed}/{len(unique)}")
    print(f"not available            : {len(unique) - transcribed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
