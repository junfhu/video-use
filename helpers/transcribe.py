"""Transcribe a video with Deepgram (word-level timestamps + diarization).

Extracts mono 16kHz audio via ffmpeg, uploads to Deepgram with
diarization + filler words + smart formatting, converts the response to
Scribe-compatible JSON, and writes to <edit_dir>/transcripts/<video_stem>.json.

Cached: if the output file already exists, the upload is skipped.

Usage:
    python helpers/transcribe.py <video_path>
    python helpers/transcribe.py <video_path> --edit-dir /custom/edit
    python helpers/transcribe.py <video_path> --language en
    python helpers/transcribe.py <video_path> --num-speakers 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests


DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"


def load_api_key() -> str:
    for candidate in [Path(__file__).resolve().parent.parent / ".env", Path(".env")]:
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "DEEPGRAM_API_KEY":
                    return v.strip().strip('"').strip("'")
    v = os.environ.get("DEEPGRAM_API_KEY", "")
    if not v:
        sys.exit("DEEPGRAM_API_KEY not found in .env or environment")
    return v


def extract_audio(video_path: Path, dest: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def call_deepgram(
    audio_path: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
) -> dict:
    params: dict[str, str] = {
        "model": "nova-3",
        "diarize": "true",
        "smart_format": "true",
        "filler_words": "true",
        "utterances": "true",
    }
    if language:
        params["language"] = language
    if num_speakers:
        params["diarize_version"] = str(num_speakers)

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }

    with open(audio_path, "rb") as f:
        resp = requests.post(
            DEEPGRAM_URL,
            headers=headers,
            params=params,
            data=f,
            timeout=1800,
        )

    if resp.status_code != 200:
        raise RuntimeError(f"Deepgram returned {resp.status_code}: {resp.text[:500]}")

    return resp.json()


def convert_to_scribe_format(dg: dict) -> dict:
    """Convert Deepgram response to Scribe-compatible JSON.

    Produces a ``{"words": [...]}`` dict where each entry has:
      - type: "word" | "spacing"
      - text: the word text (punctuated)
      - start / end: float seconds
      - speaker_id: "speaker_N" (optional, word entries only)
    """
    try:
        words = dg["results"]["channels"][0]["alternatives"][0]["words"]
    except (KeyError, IndexError):
        return {"words": []}

    scribe_words: list[dict] = []
    prev_end: float | None = None

    for w in words:
        start = w.get("start")
        end = w.get("end")
        if start is None or end is None:
            continue

        # Insert spacing between words if there's a gap
        if prev_end is not None and start > prev_end:
            scribe_words.append({
                "type": "spacing",
                "start": prev_end,
                "end": start,
            })

        entry: dict = {
            "type": "word",
            "text": w.get("punctuated_word") or w.get("word", ""),
            "start": start,
            "end": end,
        }

        speaker = w.get("speaker")
        if speaker is not None:
            entry["speaker_id"] = f"speaker_{speaker}"

        scribe_words.append(entry)
        prev_end = end

    return {"words": scribe_words}


def transcribe_one(
    video: Path,
    edit_dir: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
    verbose: bool = True,
) -> Path:
    transcripts_dir = edit_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcripts_dir / f"{video.stem}.json"

    if out_path.exists():
        if verbose:
            print(f"cached: {out_path.name}")
        return out_path

    if verbose:
        print(f"  extracting audio from {video.name}", flush=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"{video.stem}.wav"
        extract_audio(video, audio)
        size_mb = audio.stat().st_size / (1024 * 1024)
        if verbose:
            print(f"  uploading {video.stem}.wav ({size_mb:.1f} MB) to Deepgram", flush=True)
        dg_response = call_deepgram(audio, api_key, language, num_speakers)

    payload = convert_to_scribe_format(dg_response)
    out_path.write_text(json.dumps(payload, indent=2))
    dt = time.time() - t0

    if verbose:
        kb = out_path.stat().st_size / 1024
        word_count = sum(1 for w in payload.get("words", []) if w.get("type") == "word")
        print(f"  saved: {out_path.name} ({kb:.1f} KB) in {dt:.1f}s")
        print(f"    words: {word_count}")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe a video with Deepgram")
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Edit output directory (default: <video_parent>/edit)",
    )
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional ISO language code (e.g., 'en'). Omit to auto-detect.",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Expected number of speakers (improves diarization).",
    )
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    api_key = load_api_key()

    transcribe_one(
        video=video,
        edit_dir=edit_dir,
        api_key=api_key,
        language=args.language,
        num_speakers=args.num_speakers,
    )


if __name__ == "__main__":
    main()
