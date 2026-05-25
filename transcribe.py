#!/usr/bin/env python3
"""High-fidelity local audio/video transcription using mlx-whisper (Apple Silicon).

When --diarize is passed, also runs sherpa-onnx speaker diarization and tags
every transcript segment with the speaker whose turn overlaps it most.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import mlx_whisper

ROOT = Path(__file__).resolve().parent
INPUTS_PENDING = ROOT / "inputs" / "pending"
INPUTS_PROCESSED = ROOT / "inputs" / "processed"
DEFAULT_OUTPUT = ROOT / "output"
MODELS_DIR = ROOT / "models" / "diarization"

SUPPORTED_EXTS = {".mp4", ".mp3", ".wav", ".m4a", ".mov", ".mkv", ".aiff", ".flac", ".ogg", ".webm"}
ALL_FORMATS = ("txt", "srt", "vtt", "json")
DEFAULT_FORMATS = ("txt",)  # what an LLM needs to summarize. Add more via --formats.

# sherpa-onnx diarization model assets. Hosted on plain GitHub releases — no HF account, no token.
DIARIZATION_ASSETS = {
    "segmentation": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
               "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "archive": "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "extracted_dir": "sherpa-onnx-pyannote-segmentation-3-0",
        "model_file": "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    },
    "embedding": {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
               "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        "model_file": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-fidelity local transcription with mlx-whisper (Apple Silicon).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("file", type=Path, help="Path to the audio or video file.")
    parser.add_argument(
        "--model",
        default=None,
        help="HF repo of the MLX Whisper model. Default: large-v3-mlx (>=16GB RAM) or large-v3-turbo (<16GB).",
    )
    parser.add_argument("--language", default="pt", help="Source language code (ISO-639-1).")
    parser.add_argument(
        "--prompt",
        default=None,
        help="Initial prompt (domain vocabulary, proper nouns, jargon, acronyms). Crucial for accuracy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output directory for transcript files (each input gets a <stem>/ subfolder inside).",
    )
    parser.add_argument(
        "--formats",
        default=",".join(DEFAULT_FORMATS),
        help=f"Comma-separated output formats. Choices: {','.join(ALL_FORMATS)}. "
        f"Default '{','.join(DEFAULT_FORMATS)}' (the .txt file with [Speaker N] tags is what an LLM needs to summarize). "
        "Pass --formats txt,json for richer per-word timestamps, or --formats txt,srt,vtt,json for everything.",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=5,
        help="Candidate count for sampling fallback (T>0). mlx-whisper does not implement beam search; "
        "the decoder is greedy at T=0 and samples best_of candidates at higher fallback temperatures.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess even if all four output files already exist.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Do not move the input file to inputs/processed/ after a successful run "
        "(default: archive when the input is inside inputs/pending/).",
    )
    parser.add_argument(
        "--diarize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Speaker diarization via sherpa-onnx — adds [Speaker N] labels. "
        "ON by default; use --no-diarize to skip and get plain ASR only.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=-1,
        help="Expected number of speakers when --diarize is on. -1 = auto-detect via clustering. "
        "Set explicitly (e.g. 2 for a 1-on-1 interview) for more reliable results.",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.5,
        help="Clustering threshold for diarization when --num-speakers=-1. Lower → more speakers, higher → fewer.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Environment + model selection
# ---------------------------------------------------------------------------

def detect_total_ram_gb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
    return int(out) / (1024 ** 3)


def pick_default_model(ram_gb: float) -> str:
    if ram_gb >= 16:
        return "mlx-community/whisper-large-v3-mlx"
    print(
        f"[warn] Detected {ram_gb:.1f} GB RAM (<16 GB). Falling back to whisper-large-v3-turbo "
        "for memory safety. Pass --model to override.",
        file=sys.stderr,
    )
    return "mlx-community/whisper-large-v3-turbo"


def probe_duration_seconds(path: Path) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stderr=subprocess.STDOUT,
        ).decode().strip()
        return float(out) if out else None
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float, *, separator: str = ",") -> str:
    """Format seconds as HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (VTT)."""
    if seconds < 0:
        seconds = 0
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def speaker_label(speaker_id: int | None) -> str:
    """Render an integer speaker id as a human-friendly label, 1-indexed."""
    if speaker_id is None:
        return ""
    return f"Speaker {speaker_id + 1}"


_UNSET_SPEAKER = object()  # module sentinel; distinct from every int and from None


def write_txt(path: Path, segments: list[dict], fallback_text: str) -> None:
    """Plain text. With diarization: one block per speaker turn. Without: a single block."""
    if any("speaker" in seg for seg in segments):
        lines: list[str] = []
        current_speaker: object = _UNSET_SPEAKER
        for seg in segments:
            spk = seg.get("speaker")
            text = seg["text"].strip()
            if not text:
                continue
            if spk != current_speaker:
                lines.append(f"\n[{speaker_label(spk)}] {text}" if spk is not None else f"\n{text}")
                current_speaker = spk
            else:
                lines[-1] += f" {text}"
        path.write_text("\n".join(line.lstrip() for line in lines).strip() + "\n", encoding="utf-8")
    else:
        path.write_text(fallback_text.strip() + "\n", encoding="utf-8")


def write_srt(path: Path, segments: list[dict]) -> None:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start"], separator=",")
        end = format_timestamp(seg["end"], separator=",")
        text = seg["text"].strip()
        if "speaker" in seg and seg["speaker"] is not None:
            text = f"[{speaker_label(seg['speaker'])}] {text}"
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_vtt(path: Path, segments: list[dict]) -> None:
    lines: list[str] = ["WEBVTT", ""]
    for seg in segments:
        start = format_timestamp(seg["start"], separator=".")
        end = format_timestamp(seg["end"], separator=".")
        text = seg["text"].strip()
        if "speaker" in seg and seg["speaker"] is not None:
            text = f"[{speaker_label(seg['speaker'])}] {text}"
        lines.append(f"{start} --> {end}\n{text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# File management
# ---------------------------------------------------------------------------

def existing_outputs(output_dir: Path, stem: str, formats: tuple[str, ...]) -> list[Path]:
    return [output_dir / f"{stem}.{fmt}" for fmt in formats
            if (output_dir / f"{stem}.{fmt}").exists()]


def sha256_of_file(path: Path, *, chunk: int = 1024 * 1024) -> str:
    """Stream the file through SHA-256. Used to detect filename collisions across distinct files."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


SOURCE_SIDECAR = ".source.json"


def read_sidecar(output_dir: Path) -> dict | None:
    p = output_dir / SOURCE_SIDECAR
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_sidecar(output_dir: Path, *, source: Path, sha256: str, language: str,
                  formats: tuple[str, ...], diarized: bool, num_speakers: int) -> None:
    payload = {
        "source_filename": source.name,
        "source_size_bytes": source.stat().st_size,
        "sha256": sha256,
        "language": language,
        "formats": list(formats),
        "diarized": diarized,
        "num_speakers_requested": num_speakers,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / SOURCE_SIDECAR).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def resolve_output_dir(parent: Path, stem: str, sha256: str) -> tuple[Path, str | None]:
    """Pick the correct output directory, disambiguating on a hash mismatch.

    Returns (output_dir, conflict_note). conflict_note is a human-readable string
    when we had to switch to a hash-suffixed directory; None otherwise.
    """
    primary = parent / stem
    sidecar = read_sidecar(primary)
    if sidecar is None or sidecar.get("sha256") == sha256:
        return primary, None
    # Different file with the same stem. Switch to a hash-suffixed dir.
    suffix = sha256[:8]
    alt = parent / f"{stem}--{suffix}"
    note = (
        f"another file named '{sidecar.get('source_filename', stem)}' "
        f"(sha256 starts {sidecar.get('sha256', '?')[:8]}) was previously written to {primary.name}/. "
        f"Writing this run to {alt.name}/ to avoid overwriting."
    )
    return alt, note


def parse_formats(raw: str) -> tuple[str, ...]:
    """Parse the --formats CSV into a validated tuple, preserving order and dedup."""
    seen: dict[str, None] = {}
    for token in raw.split(","):
        fmt = token.strip().lower()
        if not fmt:
            continue
        if fmt not in ALL_FORMATS:
            raise ValueError(
                f"Unknown format '{fmt}'. Allowed: {', '.join(ALL_FORMATS)}."
            )
        seen[fmt] = None
    if not seen:
        raise ValueError("At least one format must be requested.")
    return tuple(seen.keys())


def _local_timestamp() -> str:
    """Local-time stamp for archive filenames. YYYYMMDD-HHMMSS, no separator chars to escape."""
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def archive_input(src: Path, src_sha256: str) -> tuple[Path | None, str | None]:
    """Move src into inputs/processed/ only if it currently lives inside inputs/pending/.

    The archive filename is prefixed with a local timestamp (YYYYMMDD-HHMMSS_<original-name>)
    so the processed/ folder is naturally chronological. The content hash is a fallback
    disambiguator for the rare case where two runs start within the same second.

    Returns (final_path, note). When a same-name + same-hash file is already archived
    from a previous run within the same second, the duplicate is removed.
    """
    try:
        src.resolve().relative_to(INPUTS_PENDING.resolve())
    except ValueError:
        return None, None
    INPUTS_PROCESSED.mkdir(parents=True, exist_ok=True)

    timestamp = _local_timestamp()
    target = INPUTS_PROCESSED / f"{timestamp}_{src.name}"

    # Same-second collision is unlikely but possible — fall back to hash suffix.
    if target.exists():
        if sha256_of_file(target) == src_sha256:
            src.unlink()
            return target, f"identical file already archived as {target.name}; removed duplicate from pending/"
        suffix = src_sha256[:8]
        stem, ext = src.stem, src.suffix
        target = INPUTS_PROCESSED / f"{timestamp}_{stem}--{suffix}{ext}"

    moved = Path(shutil.move(str(src), str(target)))
    return moved, None


# ---------------------------------------------------------------------------
# Diarization
# ---------------------------------------------------------------------------

def _download_with_progress(url: str, dest: Path, label: str) -> None:
    print(f"  → downloading {label} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_pct = -1
    def hook(blocks: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        pct = min(100, int(blocks * block_size * 100 / total_size))
        if pct != last_pct and pct % 5 == 0:
            sys.stderr.write(f"\r    {pct:3d}%  ({total_size/1_048_576:.1f} MB)")
            sys.stderr.flush()
            last_pct = pct
    urllib.request.urlretrieve(url, str(tmp), reporthook=hook)
    sys.stderr.write("\n")
    tmp.replace(dest)


def ensure_diarization_models() -> tuple[Path, Path]:
    """Make sure the segmentation and embedding ONNX files exist locally; download once on first use."""
    seg = MODELS_DIR / DIARIZATION_ASSETS["segmentation"]["model_file"]
    emb = MODELS_DIR / DIARIZATION_ASSETS["embedding"]["model_file"]

    if not seg.exists():
        archive = MODELS_DIR / DIARIZATION_ASSETS["segmentation"]["archive"]
        _download_with_progress(DIARIZATION_ASSETS["segmentation"]["url"], archive, "segmentation model (~7 MB)")
        print("  → extracting segmentation archive ...")
        subprocess.run(["tar", "-xjf", str(archive), "-C", str(MODELS_DIR)], check=True)
        archive.unlink()
        if not seg.exists():
            raise RuntimeError(f"Segmentation model still missing after extraction: {seg}")

    if not emb.exists():
        _download_with_progress(DIARIZATION_ASSETS["embedding"]["url"], emb, "speaker embedding model (~40 MB)")

    return seg, emb


def diarize(
    audio_wav_path: Path,
    *,
    num_speakers: int,
    cluster_threshold: float,
) -> list[dict]:
    """Run sherpa-onnx diarization on a 16 kHz mono float32 WAV. Returns sorted speaker turns."""
    import sherpa_onnx  # local import — only needed when --diarize is on
    import soundfile as sf

    seg_path, emb_path = ensure_diarization_models()

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_path)),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_path)),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers, threshold=cluster_threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("sherpa-onnx diarization config did not validate — check model paths.")

    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    audio, sample_rate = sf.read(str(audio_wav_path), dtype="float32", always_2d=True)
    audio = audio[:, 0]  # mono
    if sample_rate != sd.sample_rate:
        raise RuntimeError(
            f"Expected 16 kHz audio for diarization, got {sample_rate} Hz. "
            "The pre-extracted WAV should already be 16 kHz."
        )

    result = sd.process(audio).sort_by_start_time()
    return [{"start": float(r.start), "end": float(r.end), "speaker": int(r.speaker)} for r in result]


def extract_16k_mono_wav(src: Path, dst: Path) -> None:
    """Use ffmpeg to extract a 16 kHz mono PCM16 WAV — the format both Whisper and sherpa-onnx like.

    `-vn -map 0:a:0` pins us to the first audio stream so multi-track files
    (Zoom mic+system, dual-lang film, etc.) don't get a non-deterministic pick.
    """
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src),
            "-vn", "-map", "0:a:0",
            "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def assign_speakers_to_segments(segments: list[dict], turns: list[dict]) -> None:
    """For each Whisper segment, pick the speaker whose diarization turn overlaps it most.

    Modifies segments in place: adds a `speaker` field (int or None).
    """
    for seg in segments:
        s_start = float(seg["start"])
        s_end = float(seg["end"])
        best_speaker: int | None = None
        best_overlap = 0.0
        for turn in turns:
            overlap = max(0.0, min(s_end, turn["end"]) - max(s_start, turn["start"]))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]
        seg["speaker"] = best_speaker
        # Also tag every word if word_timestamps were captured.
        if "words" in seg and seg["words"]:
            for word in seg["words"]:
                # Words without their own timing inherit the segment speaker directly —
                # running an overlap calc against the whole segment window would just
                # echo `best_speaker` and mask any mid-segment turn change for sibling words.
                if "start" not in word or "end" not in word:
                    word["speaker"] = best_speaker
                    continue
                w_start = float(word["start"])
                w_end = float(word["end"])
                w_best: int | None = None
                w_best_overlap = 0.0
                for turn in turns:
                    overlap = max(0.0, min(w_end, turn["end"]) - max(w_start, turn["start"]))
                    if overlap > w_best_overlap:
                        w_best_overlap = overlap
                        w_best = turn["speaker"]
                word["speaker"] = w_best if w_best is not None else best_speaker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    if not args.file.exists():
        print(f"[error] File not found: {args.file}", file=sys.stderr)
        return 2
    if not args.file.is_file():
        print(
            f"[error] Not a regular file: {args.file} "
            "(this tool transcribes individual audio/video files, not directories).",
            file=sys.stderr,
        )
        return 2

    ext = args.file.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        print(
            f"[warn] Extension '{ext}' is not in the known list {sorted(SUPPORTED_EXTS)}. "
            "Trying anyway — ffmpeg may still decode it.",
            file=sys.stderr,
        )

    ram_gb = detect_total_ram_gb()
    model = args.model or pick_default_model(ram_gb)

    try:
        formats = parse_formats(args.formats)
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    # Hash the input once so we can detect filename collisions across different files
    # and skip-or-not on rerun based on actual content, not just stem.
    print("Hashing input file...")
    source_sha256 = sha256_of_file(args.file)

    stem = args.file.stem
    output_dir, conflict_note = resolve_output_dir(args.output, stem, source_sha256)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {fmt: output_dir / f"{stem}.{fmt}" for fmt in formats}

    if conflict_note:
        print(f"[conflict] {conflict_note}")

    existing = existing_outputs(output_dir, stem, formats)
    if len(existing) == len(formats) and not args.force:
        # Refresh the sidecar so collision detection is armed even for output dirs
        # produced before sidecars existed (or by interrupted/manual workflows).
        if read_sidecar(output_dir) is None:
            write_sidecar(
                output_dir,
                source=args.file,
                sha256=source_sha256,
                language=args.language,
                formats=formats,
                diarized=args.diarize,
                num_speakers=args.num_speakers,
            )
        print(f"[skip] All requested outputs already exist for '{stem}' in {output_dir}.")
        print("       Pass --force to reprocess. Existing files:")
        for p in existing:
            print(f"         {p}")
        return 0

    audio_duration = probe_duration_seconds(args.file)

    print("=" * 70)
    print("  cloud-whisper — high-fidelity local transcription")
    print("=" * 70)
    print(f"  Backend         : mlx-whisper (Apple MLX, Metal/Neural Engine)")
    print(f"  Model           : {model}")
    print(f"  RAM detected    : {ram_gb:.1f} GB")
    print(f"  Input file      : {args.file}")
    print(f"  Content hash    : {source_sha256[:16]}…  (collision-safe per-file ID)")
    if audio_duration is not None:
        print(f"  Audio duration  : {audio_duration:.2f} s")
    print(f"  Language        : {args.language}")
    print(f"  Decoder         : greedy + temperature fallback (best_of={args.best_of}). "
          "Beam search is not supported by mlx-whisper yet.")
    if args.prompt:
        preview = args.prompt if len(args.prompt) <= 80 else args.prompt[:77] + "..."
        print(f"  Initial prompt  : {preview}")
    if args.diarize:
        nspk = "auto-detect" if args.num_speakers == -1 else f"{args.num_speakers} (forced)"
        print(f"  Diarization     : ON (sherpa-onnx, speakers={nspk}) — pass --no-diarize to skip")
    else:
        print(f"  Diarization     : OFF (--no-diarize was passed)")
    print(f"  Output dir      : {output_dir.resolve()}")
    print(f"  Formats         : {', '.join(formats)}")
    if args.force and existing:
        print(f"  Force           : overwriting {len(existing)} existing file(s).")
    print("=" * 70)
    print("Loading model and transcribing... (first run downloads weights from HF)")

    # When diarizing we pre-extract a 16 kHz mono WAV once and feed it to both stages,
    # so they agree on exactly the same audio.
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        audio_path_for_asr: Path = args.file
        wav_for_diarize: Path | None = None
        if args.diarize:
            wav_for_diarize = tmp_dir / "audio_16k_mono.wav"
            print("Extracting 16 kHz mono WAV for diarization...")
            extract_16k_mono_wav(args.file, wav_for_diarize)
            audio_path_for_asr = wav_for_diarize

        start = time.perf_counter()
        result = mlx_whisper.transcribe(
            str(audio_path_for_asr),
            path_or_hf_repo=model,
            language=args.language,
            task="transcribe",
            initial_prompt=args.prompt,
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            compression_ratio_threshold=2.4,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
            condition_on_previous_text=True,
            word_timestamps=True,
            best_of=args.best_of,
            verbose=False,
        )
        elapsed_asr = time.perf_counter() - start

        segments = result.get("segments", []) or []
        diarize_elapsed = 0.0
        turns: list[dict] = []
        if args.diarize and wav_for_diarize is not None:
            print("Running speaker diarization (sherpa-onnx, CPU)...")
            d_start = time.perf_counter()
            turns = diarize(
                wav_for_diarize,
                num_speakers=args.num_speakers,
                cluster_threshold=args.cluster_threshold,
            )
            diarize_elapsed = time.perf_counter() - d_start
            assign_speakers_to_segments(segments, turns)
            result["speaker_turns"] = turns
            result["num_speakers_detected"] = len({t["speaker"] for t in turns}) if turns else 0

    elapsed = elapsed_asr + diarize_elapsed
    text = result.get("text", "").strip()

    writers = {
        "txt":  lambda p: write_txt(p, segments, fallback_text=text),
        "srt":  lambda p: write_srt(p, segments),
        "vtt":  lambda p: write_vtt(p, segments),
        "json": lambda p: write_json(p, result),
    }
    for fmt in formats:
        writers[fmt](out_paths[fmt])

    # Sidecar makes future runs conflict-aware.
    write_sidecar(
        output_dir,
        source=args.file,
        sha256=source_sha256,
        language=args.language,
        formats=formats,
        diarized=args.diarize,
        num_speakers=args.num_speakers,
    )

    archived_to: Path | None = None
    archive_note: str | None = None
    if not args.no_archive:
        archived_to, archive_note = archive_input(args.file, source_sha256)

    print()
    print("-" * 70)
    print("  Done.")
    print(f"  ASR time        : {elapsed_asr:.2f} s")
    if args.diarize:
        print(f"  Diarize time    : {diarize_elapsed:.2f} s")
        print(f"  Total time      : {elapsed:.2f} s")
        print(f"  Speakers found  : {result.get('num_speakers_detected', 0)}")
    else:
        print(f"  Elapsed         : {elapsed:.2f} s")
    if audio_duration:
        speed = audio_duration / elapsed if elapsed > 0 else float("inf")
        print(f"  Audio duration  : {audio_duration:.2f} s")
        print(f"  Speed factor    : {speed:.2f}x realtime")
    print(f"  Segments        : {len(segments)}")
    print(f"  Detected lang   : {result.get('language', '?')}")
    print(f"  Outputs:")
    for fmt in formats:
        print(f"    {fmt.upper():<4} -> {out_paths[fmt]}")
    if archived_to:
        print(f"  Archived input  : {archived_to}")
        if archive_note:
            print(f"  [archive note]  : {archive_note}")
    elif not args.no_archive:
        print(f"  Archived input  : (not moved — file is outside inputs/pending/)")
    print("-" * 70)
    print()
    print("Transcription:")
    if "txt" in formats:
        print(out_paths["txt"].read_text(encoding="utf-8").strip())
    else:
        # Best-effort echo when --formats doesn't include txt.
        print(text)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
