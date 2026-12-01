# VSL Skeleton Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local Gradio app: upload a VSL video → MediaPipe HolisticLandmarker → download/preview an H.264 video with colour-coded skeleton + detection stats.

**Architecture:** Pure-Python package `vsl_skeleton/` (config, model assets, extractor, renderer, video I/O, pipeline) with no Gradio imports; `app.py` is a thin Gradio layer calling `pipeline.process_video`.

**Tech Stack:** Python 3.13, mediapipe 1.2.3 (Tasks API), opencv-contrib-python 5.1.0.95, imageio-ffmpeg 0.8.2, gradio 6.32.0, pytest 9.2.0.

**Spec:** `docs/superpowers/specs/2026-12-01-vsl-skeleton-ui-design.md`

## Global Constraints

- Run everything with `.venv/Scripts/python` (venv already created and populated).
- Do **not** add `opencv-python`; mediapipe depends on `opencv-contrib-python` and both together conflict.
- Model URL: `https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task` → `models/holistic_landmarker.task`.
- UI copy in English. Bind to `127.0.0.1`, no public share.
- Output: H.264 (`libx264`), `yuv420p`, same FPS as input, same resolution (padded to even if odd). No audio.
- Accept `.mp4`, `.avi`, `.mov` (case-insensitive).
- Default thresholds: detection 0.5, suppression 0.3, presence 0.5, hand 0.5.
- Not a git repo: commit steps are skipped unless the user runs `git init`.

## Review Focus

1. Non-ASCII / spaced file names (e.g. `ký hiệu 01.MOV`) — `cv2.VideoCapture` fails on non-ASCII Windows paths; pipeline must copy to an ASCII temp path first. Test in Task 4.
2. Odd dimensions (225×225) — output must be 226×226, play, and keep frame count. Test in Task 2.
3. Invalid FPS metadata (0) — fall back to 30, flag it in stats. Test in Task 2 (unit on `_sanitize_fps`).
4. Corrupt / non-video upload — user sees a readable `gr.Error`, not a traceback. Test in Task 4 (`VideoReadError`) + Task 5.
5. All layers disabled — output equals background (original or black) without crash. Test in Task 3.

---

### Task 1: Config + model assets + extractor

**Files:**
- Create: `requirements.txt`, `vsl_skeleton/__init__.py`, `vsl_skeleton/config.py`, `vsl_skeleton/model_assets.py`, `vsl_skeleton/holistic_extractor.py`
- Test: `tests/conftest.py`, `tests/test_config.py`, `tests/test_extractor.py`

**Interfaces — Produces:**
- `Thresholds` (frozen dataclass): `face_detection=0.5, face_suppression=0.3, face_presence=0.5, pose_detection=0.5, pose_suppression=0.3, pose_presence=0.5, hand_landmarks=0.5`; `Thresholds.from_simple(detection: float, presence: float) -> Thresholds` (detection→face/pose detection, presence→face/pose presence + hand_landmarks, suppression stays 0.3).
- `RenderOptions` (frozen): `show_pose=True, show_hands=True, show_face=True, face_style: Literal["contours","mesh"]="contours", background: Literal["original","black"]="original", show_overlay=True`.
- `ProcessingConfig` (frozen): `thresholds: Thresholds = Thresholds(), render: RenderOptions = RenderOptions()`.
- `MODEL_URL: str`, `DEFAULT_MODEL_PATH: Path`, `ensure_model(path: Path = DEFAULT_MODEL_PATH, url: str = MODEL_URL) -> Path` — no-op if file exists and non-empty; else download to `<path>.part` then rename.
- `FrameLandmarks` (dataclass): `pose, face, left_hand, right_hand: list` (empty list when not detected).
- `HolisticExtractor(model_path: Path, thresholds: Thresholds)`; `.process(frame_bgr: np.ndarray, timestamp_ms: int) -> FrameLandmarks` (forces strictly increasing timestamps: if `ts <= last` use `last + 1`); `.close()`; context manager.
- Test fixture `make_video(name, width, height, fps, n_frames) -> Path` in `conftest.py` (cv2 `mp4v` writer, gradient frames).

- [ ] Step 1: Write `requirements.txt` pinning the versions in Tech Stack.
- [ ] Step 2: Tests — `test_from_simple_maps_values` (`from_simple(0.7, 0.4)` → face/pose detection 0.7, face/pose presence 0.4, hand 0.4, suppressions 0.3); `test_ensure_model_skips_existing` (existing non-empty file + bogus url returns path without network); `test_extractor_real_video` (`022379.mp4`, skip if absent: pose found in ≥ 90% of frames, pose has 33 points); `test_extractor_blank_frame` (black 64×64 → all four lists empty); `test_extractor_non_monotonic_timestamp` (calling with ts 0 then 0 does not raise).
- [ ] Step 3: Run `.venv/Scripts/python -m pytest tests -q` → FAIL (import errors).
- [ ] Step 4: Implement the interfaces above (`HolisticLandmarkerOptions` with `running_mode=RunningMode.VIDEO`, input converted BGR→RGB `mp.Image`).
- [ ] Step 5: Run tests → PASS.

### Task 2: Video I/O

**Files:** Create `vsl_skeleton/video_io.py`; Test `tests/test_video_io.py`

**Interfaces — Produces:**
- `class VideoReadError(Exception)`.
- `VideoInfo` (dataclass): `fps: float, width: int, height: int, frame_count: int, fps_was_invalid: bool`.
- `_sanitize_fps(raw: float) -> tuple[float, bool]` — invalid (≤0, NaN, >240) → `(30.0, True)`.
- `read_video_info(path: Path) -> VideoInfo` — raises `VideoReadError` if not openable or width/height 0.
- `iter_frames(path: Path, width: int, height: int) -> Iterator[tuple[np.ndarray, bool]]` — yields `(frame, was_replaced)`; empty frame → previous frame (black if none) with `True`; frame of wrong size → resized.
- `even_size(width: int, height: int) -> tuple[int, int]`.
- `VideoWriter(path: Path, fps: float, width: int, height: int)` — `imageio_ffmpeg.write_frames(..., pix_fmt_in="bgr24", codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1, quality=7)`, pads odd frames with `cv2.copyMakeBorder` (bottom/right, black) to `even_size`; `.write(frame)`, `.close()`, context manager; `.output_size`.

- [ ] Step 1: Tests — `test_sanitize_fps` (0, NaN, 1000 → 30/True; 25 → 25/False); `test_read_info` (make_video 160×120 @ 25, 20 frames → those values); `test_read_info_bad_file` (text file renamed `.mp4` → `VideoReadError`); `test_roundtrip_keeps_fps_size_count` (write 20 frames 160×120 @ 25 → re-read: fps 25, 160×120, 20 frames, codec fourcc `h264`/`avc1`); `test_odd_size_padded` (225×225 input → output 226×226, 10 frames).
- [ ] Step 2: Run → FAIL. Step 3: Implement. Step 4: Run → PASS.

### Task 3: Renderer

**Files:** Create `vsl_skeleton/renderer.py`; Test `tests/test_renderer.py`

**Interfaces — Consumes:** `FrameLandmarks`, `RenderOptions`. **Produces:**
- `COLORS: dict[str, tuple[int,int,int]]` (BGR): `pose` (0,200,255) amber, `face` (230,230,230) light grey, `left_hand` (80,220,80) green, `right_hand` (255,120,60) blue. Legend in UI uses the same names.
- `render_frame(frame_bgr: np.ndarray, landmarks: FrameLandmarks, options: RenderOptions, frame_index: int) -> np.ndarray` — returns new array (input untouched); background black → `np.zeros_like`; thickness `max(1, round(min(h, w) / 320))`; face contours = `FACE_LANDMARKS_CONTOURS`, mesh = `FACE_LANDMARKS_TESSELATION`; hands `HAND_CONNECTIONS`; pose `POSE_LANDMARKS`; overlay (if `show_overlay`) top-left `#<frame_index>` and red `L-hand missing` / `R-hand missing` when hands layer on and list empty.

- [ ] Step 1: Tests (use landmarks from first detected frame of `022379.mp4`, or synthetic `NormalizedLandmark` lists): `test_input_not_mutated`; `test_black_background_all_off_no_overlay` → all zeros; `test_original_background_all_off_no_overlay` → equals input; `test_left_hand_colour_present` (only left hand on → some pixel == `COLORS["left_hand"]`, none == `COLORS["pose"]`); `test_missing_hand_overlay_draws_red` (empty hands, overlay on → red pixels exist).
- [ ] Step 2: Run → FAIL. Step 3: Implement. Step 4: Run → PASS.

### Task 4: Pipeline

**Files:** Create `vsl_skeleton/pipeline.py`; Test `tests/test_pipeline.py`

**Interfaces — Consumes:** all above. **Produces:**
- `ProcessingStats` (dataclass): `total_frames, fps, fps_was_invalid, width, height, output_width, output_height, frames_with_pose, frames_with_face, frames_with_left_hand, frames_with_right_hand, frames_replaced, elapsed_seconds`; `.detection_rates() -> dict[str, float]` (keys `pose, face, left_hand, right_hand`, 0–100, 0 if no frames).
- `ProgressCallback = Callable[[int, int], None]` — `(frames_done, total_estimate)`; `total_estimate = max(frame_count, frames_done)`.
- `process_video(input_path: Path, output_path: Path, config: ProcessingConfig = ProcessingConfig(), model_path: Path | None = None, progress_cb: ProgressCallback | None = None) -> ProcessingStats` — copies input to an ASCII-named temp file before opening with OpenCV; timestamps `round(i * 1000 / fps)`; `ensure_model` when `model_path` is None; raises `VideoReadError` for unreadable input / zero frames.

- [ ] Step 1: Tests — `test_real_video_stats` (`022379.mp4`: 62 frames, fps 25, output 224×224 @ 25 with 62 frames, pose rate ≥ 90); `test_unicode_filename` (copy fixture to `tmp/ký hiệu 01.MP4` → processes); `test_progress_called` (callback last call `(n, n)`, monotonic); `test_bad_input_raises` (`VideoReadError`).
- [ ] Step 2: Run → FAIL. Step 3: Implement. Step 4: Run → PASS.

### Task 5: Gradio app + README + end-to-end check

**Files:** Create `app.py`, `README.md`, `.gitignore` (`.venv/ models/ outputs/ __pycache__/`); Test `tests/test_app.py`

**Interfaces — Consumes:** `process_video`, `ProcessingConfig`, `Thresholds`, `RenderOptions`, `COLORS`, `VideoReadError`. **Produces:**
- `ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}`; `validate_upload(path: str | None) -> Path` (raises `gr.Error` on None / bad extension, case-insensitive).
- `format_stats(stats: ProcessingStats) -> str` (Markdown table: frames, FPS (+ "metadata invalid, assumed 30" note), input/output resolution, detection % per part, replaced frames, time).
- `build_config(show_pose, show_hands, show_face, face_style, background, show_overlay, detection, presence, advanced_enabled, *advanced7) -> ProcessingConfig`.
- `build_ui() -> gr.Blocks`; `main()` → `launch(server_name="127.0.0.1", server_port=7860)`.
- Layout per spec §5.4: left column inputs (Video upload, layer checkboxes, face style radio, background radio, overlay checkbox, 2 sliders 0.0–1.0 step 0.05, Accordion "Advanced thresholds" with checkbox "Use advanced values" + 7 sliders, Process button, colour legend); right column output `gr.Video` (preview, with download) + `gr.File` "Download result" + `gr.Markdown` stats. Progress via `gr.Progress()` with `desc=f"Frame {done}/{total}"`. Output file `outputs/<safe_stem>_skeleton_<YYYYmmdd-HHMMSS>.mp4`. `VideoReadError` → `gr.Error("Could not read this video: ...")`.

- [ ] Step 1: Tests — `test_validate_upload_accepts_upper` (`x.MOV`); `test_validate_upload_rejects` (`x.mkv`, None → `gr.Error`); `test_build_config_simple_vs_advanced`; `test_format_stats_contains_rates`; `test_build_ui_constructs`.
- [ ] Step 2: Run → FAIL. Step 3: Implement + README (setup, run, notes on Tasks API vs legacy, 478 face points). Step 4: Run full suite → PASS.
- [ ] Step 5: E2E — launch app in background, open `http://127.0.0.1:7860` with browser devtools, upload `022379.mp4`, click Process, confirm progress, video preview plays, download link works, stats shown; screenshot.
