# VSL Skeleton Visualizer

Temporary UI for the Vietnamese Sign Language (VSL) Sign-to-Text project.
Upload a sign-language video → **MediaPipe Holistic** extracts pose (33), face (478) and
both hands (21 each) → download / preview a video with a colour-coded skeleton and per-part
detection statistics, to check landmark quality before data goes to model training.

Scope: video → landmarks → skeleton video only. No translation, no training, no keypoint export (yet).

## Setup (Windows, Python 3.13)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The model (`models/holistic_landmarker.task`, ~13 MB) is downloaded automatically on first run.

## Run

```powershell
.venv\Scripts\python app.py
```

Open <http://127.0.0.1:7860>, upload an `.mp4` / `.avi` / `.mov`, adjust layers / thresholds, click **Process**.
Results are also saved in `outputs/`.

## Tests

```powershell
.venv\Scripts\python -m pytest tests -q
```

![screenshot](docs/screenshot.png)

## Notes

- Uses the MediaPipe **Tasks API** (`HolisticLandmarker`). The legacy `mp.solutions.holistic`
  no longer ships in any mediapipe build for Python 3.13.
- Face has **478** points (468 mesh + 10 iris) instead of the legacy 468.
- Thresholds: the two main sliders map onto the 7 Tasks-API thresholds
  (Detection → face/pose detection; Presence → face/pose presence + hand landmarks).
  "Advanced thresholds" exposes all 7 individually.
- Many VSL datasets use MPEG-4 Part 2 (FMP4), which browsers cannot play; the app shows an H.264
  *Input preview* copy, while processing always reads the original file.
- Output: H.264 MP4 at the original FPS and resolution (odd sizes padded by 1 px), no audio.
- Do not install `opencv-python` next to `opencv-contrib-python` (pulled in by mediapipe) – they conflict.

## Layout

| Path | Role |
|---|---|
| `app.py` | Gradio UI |
| `vsl_skeleton/holistic_extractor.py` | HolisticLandmarker wrapper (VIDEO mode) |
| `vsl_skeleton/renderer.py` | Skeleton drawing, colours, overlay |
| `vsl_skeleton/video_io.py` | Safe reading, H.264 writing |
| `vsl_skeleton/pipeline.py` | `process_video()` – glue + stats (extend here for `.npy`/`.json` export) |
| `docs/superpowers/` | Design spec and implementation plan |
