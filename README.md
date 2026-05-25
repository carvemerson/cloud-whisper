# cloud-whisper

High-fidelity, local audio/video transcription for Apple Silicon Macs. Powered by [mlx-whisper](https://pypi.org/project/mlx-whisper/) and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) for speaker diarization. Runs offline after the first model download — no accounts, no API keys, no telemetry.

## Requirements

- Apple Silicon Mac (M1 / M2 / M3 / M4). Intel Macs are not supported.
- `ffmpeg` — `brew install ffmpeg`.
- Python 3.11, 3.12, or 3.13.

## Install

```bash
brew install ffmpeg
./setup.sh
```

`setup.sh` verifies the environment, creates `.venv`, and installs the pinned deps from `requirements.txt`. Force a specific interpreter with `PYTHON=python3.13 ./setup.sh`.

## Usage

```bash
source .venv/bin/activate
python transcribe.py FILE [options]
```

> Diarization is on by default — every run labels turns `[Speaker N]`. Pass `--no-diarize` for plain text.

Supported inputs: `.mp4 .mp3 .wav .m4a .mov .mkv .aiff .flac .ogg .webm`.

### Options

| Flag | Default | What it does |
| --- | --- | --- |
| `FILE` | — | Path to the audio or video file to transcribe. **Required.** |
| `--language CODE` | `pt` | Source language (ISO-639-1). Skips Whisper's auto-detect — faster and more reliable when you know it. |
| `--prompt "..."` | — | Initial prompt with domain vocabulary (proper nouns, jargon, acronyms). **Single biggest accuracy lever** for technical audio. |
| `--model HF_REPO` | RAM-based (see below) | MLX Whisper model on Hugging Face. |
| `--formats CSV` | `txt` | Comma-separated subset of `txt,srt,vtt,json`. |
| `--output DIR` | `./output` | Parent output directory. Each input still gets its own `<stem>/` subfolder inside. |
| `--force` | off | Overwrite existing outputs instead of skipping. |
| `--no-archive` | off | Don't move the input out of `inputs/pending/` after success. |
| `--best-of N` | `5` | Sampling candidates used when the temperature fallback kicks in. |

### Diarization options

| Flag | Default | What it does |
| --- | --- | --- |
| `--diarize` / `--no-diarize` | `--diarize` (on) | Toggle the speaker-labeling pass. |
| `--num-speakers N` | `-1` (auto) | Force a known speaker count. Strongly recommended when you know it (e.g. `2` for a 1-on-1). |
| `--cluster-threshold F` | `0.5` | Used only with `--num-speakers=-1`. Lower → more speakers, higher → fewer. |

### Examples

```bash
# Drop a file into the inbox and transcribe it
mv ~/Downloads/meeting.mp4 inputs/pending/
python transcribe.py inputs/pending/meeting.mp4

# A 1-on-1 interview — telling it the speaker count helps a lot
python transcribe.py inputs/pending/interview.mp4 --num-speakers 2

# Domain vocabulary — biggest accuracy win for technical audio
python transcribe.py inputs/pending/techtalk.mov \
  --prompt "Kubernetes, Terraform, gRPC, OpenTelemetry"

# All four output formats, overwriting whatever's there
python transcribe.py inputs/pending/podcast.mp3 --formats txt,srt,vtt,json --force

# Transcribe from anywhere on disk, leave the file in place
python transcribe.py ~/Recordings/note.m4a --no-archive
```

## How it works

```
inputs/pending/      drop files here
inputs/processed/    files move here after success (YYYYMMDD-HHMMSS_<name>)
output/<stem>/       transcripts (one folder per input)
models/diarization/  ~47 MB of ONNX models, cached after the first --diarize run
samples/             ad-hoc fixtures for manual smoke tests (not used by the test suite)
```

- **Inbox flow.** Files in `inputs/pending/` are auto-archived to `inputs/processed/` with a local-time prefix after success. Files outside `inputs/pending/` are never moved.
- **Idempotent.** If every output you requested already exists for the input's stem, the script prints `[skip]` and exits. Pass `--force` to redo.
- **Collision-safe.** Every input is SHA-256 hashed. If two different files share a stem, the second run lands in `output/<stem>--<sha8>/` and emits a `[conflict]` notice — the original is never overwritten.

## Outputs

By default only `.txt` is generated — that's all an LLM needs to summarize. Ask for more with `--formats`:

| Format | When you want it |
| --- | --- |
| `txt` | **Default.** Plain text with `[Speaker N]` prefixes per turn. |
| `srt` | SubRip subtitles — for video players, YouTube, Premiere. |
| `vtt` | Web VTT subtitles — for HTML5 `<track>`. |
| `json` | Full result: per-segment + per-word timestamps, speaker IDs, and a top-level `speaker_turns` summary. |

When `--no-diarize` is passed, outputs fall back to plain Whisper text with no `[Speaker N]` tags and no `speaker` field in the JSON.

## Diarization (on by default)

Whisper alone doesn't tell you *who* said what. cloud-whisper runs [pyannote-segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) (in ONNX form) plus a 3D-Speaker embedding model via sherpa-onnx — same accuracy as pyannote.audio, but without PyTorch or a Hugging Face token. ~47 MB of models, cached on first use under `models/diarization/`.

| Property | Value |
| --- | --- |
| Runtime | ONNX Runtime, CPU |
| Models | pyannote-segmentation-3.0 (~7 MB) + 3D-Speaker embeddings (~40 MB) |
| Account / token | None |
| Typical overhead | ~1× realtime on M-series |
| Aligner | Maximum-overlap join per Whisper segment |

Speaker IDs are arbitrary cluster labels — stable within a file, not across files. For heavy overlap or rapid back-and-forth, expect occasional mis-tags.

## Model selection

The script picks a default model from detected RAM:

| RAM | Default model | Notes |
| --- | --- | --- |
| ≥ 16 GB | `mlx-community/whisper-large-v3-mlx` | Best quality. |
| < 16 GB | `mlx-community/whisper-large-v3-turbo` | Lower memory, slightly lower quality. The script warns you. |

Override with `--model <hf-repo>` (e.g. `mlx-community/whisper-large-v3-q4` for the quantized variant). Models cache under `~/.cache/huggingface/`.

> mlx-whisper 0.4.3 does not yet implement beam search. cloud-whisper uses the next-best path Whisper supports: greedy decoding with a multi-step temperature fallback (`0.0 → 1.0`) gated by compression-ratio / logprob checks, plus `best_of=5` once the fallback kicks in. If beam search lands upstream, switch this on.

## Getting the best accuracy

The single biggest quality lever is `--prompt`. It biases Whisper's decoder toward your vocabulary — names, products, jargon, acronyms.

```bash
python transcribe.py inputs/pending/board-meeting.mp4 \
  --prompt "Project Aurora, OKRs, ARR, AWS us-east-1, John Smith, Maria Gonzalez"
```

A few dozen words is enough. Use proper casing. Don't end with a period.

## Performance

Roughly 5–10× realtime for `large-v3` on M-series chips. First run downloads ~3 GB of weights; subsequent runs are instant. The exact speed factor is printed at the end of each run.

## Testing

```bash
./tests/run-tests.sh             # full suite (fixtures cached for fast reruns)
./tests/run-tests.sh --rebuild   # rebuild fixtures and outputs from scratch
```

macOS-only — uses `say` to generate Brazilian Portuguese audio fixtures and `ffmpeg` to package them. Covers single- and multi-speaker pt-BR transcription, format selection, idempotence, invalid args, missing / directory inputs, the sidecar-based collision detection, and the auto-archive flow. Fixtures live in `tests/fixtures/`; outputs in `tests/output/`. Both are gitignored.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ffmpeg not found` | `brew install ffmpeg` |
| `No supported Python interpreter found` | `brew install python@3.13` |
| First run hangs on "Loading model" | It's downloading weights from Hugging Face — check `~/.cache/huggingface/`. |
| Out-of-memory on `large-v3` | `--model mlx-community/whisper-large-v3-turbo` or `...-q4` (quantized). |
| Wrong language detected | Pass `--language <code>` explicitly. Default is `pt`. |
| Nothing happened? | Look for `[skip] All requested outputs already exist...`. Pass `--force` to redo. |
| `Not a regular file` | You pointed it at a directory. Pass a single file. |
| `[conflict]` notice | A different file with the same stem was already transcribed here; the new run wrote to `output/<stem>--<sha8>/` so the original is preserved. |
