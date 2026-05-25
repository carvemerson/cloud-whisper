# CLAUDE.md — notes for AI assistants

This file orients an AI assistant (Claude Code or similar) to the project. Humans should read `README.md` first.

## What this project is

A small, single-purpose CLI: transcribe local audio/video files with maximum fidelity on Apple Silicon, using `mlx-whisper`, with speaker diarization (via `sherpa-onnx`) **on by default**. The user is on a Mac M-series and wants quality over throughput. **Nothing in this repo phones home at runtime.** Only the first-time model downloads touch the network; after that, everything works offline.

## Constraints — non-negotiable

1. **Apple Silicon only.** `mlx` is Apple's framework; it does not run on Intel Macs, Linux, or Windows. Do not add cross-platform code paths or `torch`-based fallbacks. If a contributor asks for Linux/CUDA support, point them to upstream `openai-whisper` or `faster-whisper` — that's a different project.
2. **Local-first.** No telemetry. No uploads. The only network call is the one-time Hugging Face model download.
3. **Quality over speed.** Defaults are tuned for fidelity: temperature fallback, word timestamps, conditioning on previous text, `best_of=5`. Do not "simplify" these defaults to make runs faster — expose flags if speed-vs-quality knobs are needed.
4. **Pinned dependencies.** `requirements.txt` versions are exact, not ranges. When bumping, bump deliberately and test end-to-end.
5. **English everywhere.** Code, comments, CLI flags, console output, directory names, documentation — all English. The earlier Portuguese flag names (`--modelo`, `--idioma`, `--saida`) have been removed; do not reintroduce them.

## Directory layout — and why

```
inputs/pending/        ← user drops files to transcribe here
inputs/processed/      ← script auto-moves files here after a successful run
samples/               ← test fixtures only; never auto-moved
models/diarization/    ← sherpa-onnx ONNX models, downloaded once on first --diarize use
output/<stem>/         ← per-input subfolder containing the 4 transcript files
```

Rules the code enforces:

- The archive move from `pending/` to `processed/` only happens when the source file is *inside* `inputs/pending/`. Files anywhere else (e.g. `samples/`, `~/Downloads/`) are left untouched. This is intentional — we never silently move user files we don't own.
- Archived files are prefixed with a local timestamp: `YYYYMMDD-HHMMSS_<original-name>`. This makes `inputs/processed/` chronologically sortable and prevents accidental clobbers. The format is local time, no separator chars that need shell-escaping. Do not change to UTC unless the user explicitly asks — local time matches their mental model.
- Outputs always go into `output/<stem>/`, even when `--output` overrides the parent. This keeps things tidy when transcribing many files; do not flatten this back.
- **Filename collision handling**: every input is SHA-256 hashed up front. A `.source.json` sidecar in `output/<stem>/` records the hash. On rerun, if the sidecar shows a *different* hash, the script auto-redirects to `output/<stem>--<sha8>/` and prints a `[conflict]` notice. Same hash → normal `[skip]` / `--force` flow. Don't remove this — it's the only thing standing between the user and silent data loss when two real-world files share a stem.
- Re-running with the same content is a no-op when all *requested* outputs exist for the stem. `--force` overrides; `--no-archive` opts out of the move.

## Architecture in one paragraph

`transcribe.py` is the only code file. It parses CLI args, picks a model based on RAM, checks for existing outputs (skip unless `--force`), optionally pre-extracts a 16 kHz mono WAV via ffmpeg (when `--diarize` is on), calls `mlx_whisper.transcribe(...)` with the full quality config, optionally runs `sherpa-onnx` diarization on the same WAV and tags each Whisper segment + word with the speaker whose turn overlaps it most, writes four outputs into `output/<stem>/`, and (if the source is in `inputs/pending/`) moves the source into `inputs/processed/`. No library layer, no class hierarchy, no plugin system. Keep it that way unless there's a concrete second use case driving the refactor.

## Diarization pipeline

- **Default: ON.** The CLI flag is `--diarize / --no-diarize` (argparse `BooleanOptionalAction`, default `True`). Identifying who's speaking is the whole point of this project; users who only want plain text opt out via `--no-diarize`.
- Library: `sherpa-onnx` (1.13.x) — ONNX Runtime backend, CPU. Why not pyannote.audio? Because it pulls in PyTorch (~600 MB), requires an HF token and license accept, and offers no accuracy advantage here — sherpa-onnx uses the same pyannote-segmentation-3.0 model in ONNX form. See README "Speaker diarization" for the comparison.
- Models live in `models/diarization/`. Downloaded once on first `--diarize` invocation via `ensure_diarization_models()`. Total ~47 MB. Hosted on plain GitHub releases — no Hugging Face account needed.
- The script pre-extracts a 16 kHz mono PCM16 WAV to a temp directory and feeds it to **both** Whisper and sherpa-onnx. This guarantees identical audio across the two stages and avoids double-decoding. The temp file is gone after the run.
- Alignment is a maximum-overlap join: for each Whisper segment (or word), the diarization turn with the largest temporal intersection wins. Implemented in `assign_speakers_to_segments()`. Simple and robust; don't overengineer it without evidence.
- Output writers (`write_txt`, `write_srt`, `write_vtt`) check for the `speaker` field on each segment and prepend `[Speaker N]` when present. The same writers handle the no-diarize case identically — there is no separate code path.
- Speaker IDs are 0-indexed from sherpa-onnx; we add 1 only at render time (`speaker_label()`), so the JSON is faithful to the underlying library.
- The `speaker_turns` and `num_speakers_detected` fields are added to the JSON top level when diarization runs. They're absent otherwise — readers should `dict.get()` them.

## Where the complexity lives

- **Quality parameters** (`temperature`, `compression_ratio_threshold`, `logprob_threshold`, `no_speech_threshold`, `condition_on_previous_text`, `word_timestamps`, `best_of`): these are Whisper's internals. Don't change defaults without reading the upstream OpenAI Whisper paper / repo. The README documents what each one does and why.
- **No beam search.** `mlx-whisper` (0.4.3) raises `NotImplementedError` for beam search. We rely on greedy + temperature fallback + `best_of` sampling, which is the canonical Whisper robustness path. If/when mlx-whisper ships beam search, re-introduce `beam_size` / `patience` and remove this note.
- **Model selection by RAM**: `pick_default_model()`. 16 GB is the rough cutoff for `large-v3` to run comfortably. Below that, the turbo variant is the safer default.
- **Timestamp formatting** for SRT vs. VTT: SRT uses `,` as the milliseconds separator, VTT uses `.`. Easy to get wrong.
- **`archive_input()`** uses `Path.resolve().relative_to(...)` to confirm the source is genuinely inside `inputs/pending/` — guards against symlink shenanigans and accidental moves.

## Conventions

- **Language**: code, comments, CLI help, console output, directory names, and docs are all in **English**.
- **CLI flag names**: English (`--model`, `--language`, `--output`, `--prompt`, `--force`, `--no-archive`, `--best-of`). Do not reintroduce Portuguese aliases.
- **Comments**: minimal. Identifier names should carry the meaning. Only comment the non-obvious — e.g. why a specific threshold value, or why SRT and VTT differ.
- **No new files casually.** This project has five top-level files for a reason. If you're tempted to add a `utils/` package, stop and reconsider.

## Testing

The smoke test suite lives at `tests/run-tests.sh`. It is macOS-only (uses `say` for fixture generation) and targets **Brazilian Portuguese** because that's the primary language for this project's users.

```bash
./tests/run-tests.sh           # generate fixtures (cached) + run all tests
./tests/run-tests.sh --rebuild # delete cached fixtures/outputs and start fresh
```

Each test is a discrete scenario, isolated under `tests/output/<stem>/`:

1. Single-speaker pt_BR transcription, default `--formats=txt`. Verifies that *only* `.txt` is produced and that `--no-diarize` strips speaker labels.
2. Two-speaker pt_BR dialog with `--num-speakers 2 --formats txt,json`. Verifies ≥2 distinct `[Speaker N]` labels and JSON schema (`speaker_turns`, `num_speakers_detected`, per-segment `speaker`).
3. All four formats with `--force` on the same fixture. Verifies `.srt`/`.vtt` shape and that `--force` overwrites.
4. Idempotence — re-running the same args without `--force` must print `[skip]` and exit 0.
5. `--formats txt,bogus` must exit non-zero with a clear "Unknown format" diagnostic.

Fixtures are cached in `tests/fixtures/` so reruns are fast; both `tests/fixtures/` and `tests/output/` are gitignored. The test runner uses contrasting pt_BR voices (`Luciana` female + `Eddy` male-ish) to give the diarizer something to separate. If macOS later drops one of these voices, swap to any two voices from `say -v "?"` that both speak `pt_BR`.

`samples/` remains a separate concern: it's a place for ad-hoc fixtures (e.g. the README's manual smoke test). Tests do not depend on it.

## Common tasks and where to look

| Task                                                       | Where                                  |
| ---------------------------------------------------------- | -------------------------------------- |
| Change a default quality parameter                         | `mlx_whisper.transcribe(...)` call in `main()` of `transcribe.py` |
| Add a new output format                                    | new `write_*` helper + entry in the `writers` dict in `main()` + add to `ALL_FORMATS` |
| Change which formats are written by default                | `DEFAULT_FORMATS` constant at the top of `transcribe.py` |
| Change the per-stem output folder layout                   | `output_dir = args.output / stem` line in `main()` |
| Change conflict detection (hash, sidecar shape, suffix)    | `sha256_of_file()`, `read_sidecar()`, `write_sidecar()`, `resolve_output_dir()` |
| Change the archive timestamp format                        | `_local_timestamp()` |
| Swap the diarization library or model                      | `DIARIZATION_ASSETS` + `ensure_diarization_models()` + `diarize()` |
| Tune the diarization → ASR alignment heuristic             | `assign_speakers_to_segments()` |
| Change how speakers are rendered (e.g. names from a file)  | `speaker_label()` |
| Support a new input extension                              | `SUPPORTED_EXTS` set (ffmpeg likely already handles it) |
| Change the RAM cutoff                                      | `pick_default_model()`                 |
| Change which folder triggers auto-archive                  | `INPUTS_PENDING` / `INPUTS_PROCESSED` constants + `archive_input()` |
| Change supported Python versions                           | `setup.sh` (`case "$PY_VERSION"` block) |
| Bump a pinned dep                                          | `requirements.txt`, then re-run setup  |

## What to do when something breaks

- **`mlx-whisper` fails to install** → almost always Python version. mlx wheels lag the cpython release by ~6 months. Use 3.11–3.13.
- **OOM during transcription** → suggest `--model mlx-community/whisper-large-v3-turbo` or a quantized variant (`...q4`).
- **Wrong language detected** → user forgot `--language`. The script defaults to `pt`.
- **Repetitive / looping output** → either lower `compression_ratio_threshold` (more aggressive retry) or check the input audio quality. Don't disable the fallback.
- **User says "nothing happened"** → likely the `[skip] All outputs already exist...` path. Tell them to pass `--force`.

## Things to refuse politely

- Adding non-Apple-Silicon backends. Point users to `openai-whisper` / `faster-whisper` instead.
- Adding a web UI, server mode, or API. That's a different project; this one is a CLI.
- Removing the quality knobs to "simplify". The whole point is quality.
- Flattening `output/<stem>/` back to `output/`. The per-stem folder exists so users can transcribe many files without confusion.

## References

- mlx-whisper PyPI: <https://pypi.org/project/mlx-whisper/>
- mlx-whisper source: <https://github.com/ml-explore/mlx-examples/tree/main/whisper>
- Whisper paper (for parameter semantics): <https://arxiv.org/abs/2212.04356>
