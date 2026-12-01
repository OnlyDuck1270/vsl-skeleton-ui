"""Gradio UI: upload a VSL video, get a MediaPipe Holistic skeleton video back.

Run:  .venv/Scripts/python app.py   ->  http://127.0.0.1:7860
"""
from __future__ import annotations

import re
import tempfile
import unicodedata
from datetime import datetime
from pathlib import Path

import gradio as gr

from vsl_skeleton.config import ProcessingConfig, RenderOptions, Thresholds
from vsl_skeleton.pipeline import ProcessingStats, process_video
from vsl_skeleton.renderer import COLORS
from vsl_skeleton.video_io import VideoReadError, make_browser_preview

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}

ADVANCED_FIELDS = [  # order matches the Thresholds dataclass
    ("face_detection", "Face detection", 0.5),
    ("face_suppression", "Face suppression (NMS)", 0.3),
    ("face_presence", "Face presence", 0.5),
    ("pose_detection", "Pose detection", 0.5),
    ("pose_suppression", "Pose suppression (NMS)", 0.3),
    ("pose_presence", "Pose presence", 0.5),
    ("hand_landmarks", "Hand landmarks", 0.5),
]
LEGEND = [("pose", "Pose (body)"), ("face", "Face"), ("left_hand", "Left hand"), ("right_hand", "Right hand")]


def validate_upload(path: str | None) -> Path:
    if not path:
        raise gr.Error("Please upload a video first.")
    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise gr.Error(f"Unsupported file type '{p.suffix}'. Use .mp4, .avi or .mov.")
    return p


def prepare_upload(video: str | None) -> str | None:
    """Return a browser-playable H.264 preview of the upload (analysis always uses the original).

    Many VSL datasets ship MPEG-4 Part 2 (FMP4) files that browsers cannot play directly.
    """
    if not video:
        return None
    src = validate_upload(video)
    preview_dir = Path(tempfile.mkdtemp(prefix="vsl_preview_"))
    try:
        return str(make_browser_preview(src, preview_dir / f"{safe_stem(src.stem)}_preview.mp4"))
    except VideoReadError:
        gr.Warning("This file cannot be previewed; processing will probably fail too.")
        return None


def safe_stem(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text or "video"


def build_config(
    show_pose: bool, show_hands: bool, show_face: bool, face_style: str, background: str,
    show_overlay: bool, detection: float, presence: float, advanced_enabled: bool, *advanced: float,
) -> ProcessingConfig:
    if advanced_enabled:
        thresholds = Thresholds(*advanced)
    else:
        thresholds = Thresholds.from_simple(detection, presence)
    render = RenderOptions(
        show_pose=show_pose, show_hands=show_hands, show_face=show_face,
        face_style="mesh" if face_style.lower() == "mesh" else "contours",
        background="black" if background.lower() == "black" else "original",
        show_overlay=show_overlay,
    )
    return ProcessingConfig(thresholds=thresholds, render=render)


def format_stats(stats: ProcessingStats) -> str:
    rates = stats.detection_rates()
    fps = f"{stats.fps:g}"
    if stats.fps_was_invalid:
        fps += " ⚠️ (metadata invalid, assumed 30)"
    out_res = f"{stats.output_width}×{stats.output_height}"
    if (stats.output_width, stats.output_height) != (stats.width, stats.height):
        out_res += " (padded to even size for H.264)"
    rows = [
        ("Frames processed", str(stats.total_frames)),
        ("FPS", fps),
        ("Input resolution", f"{stats.width}×{stats.height}"),
        ("Output resolution", out_res),
        ("Pose detected", f"{rates['pose']:.1f}% ({stats.frames_with_pose} frames)"),
        ("Face detected", f"{rates['face']:.1f}% ({stats.frames_with_face} frames)"),
        ("Left hand detected", f"{rates['left_hand']:.1f}% ({stats.frames_with_left_hand} frames)"),
        ("Right hand detected", f"{rates['right_hand']:.1f}% ({stats.frames_with_right_hand} frames)"),
        ("Unreadable frames replaced", str(stats.frames_replaced)),
        ("Processing time", f"{stats.elapsed_seconds:.1f} s"),
    ]
    return "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)


def _hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def _legend_html() -> str:
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:{_hex(COLORS[k])};'
        f'border:1px solid #0004;margin-right:6px"></span>{label}</span>'
        for k, label in LEGEND
    )
    return f"<div><b>Colour legend:</b> {items}</div>"


def run(video, show_pose, show_hands, show_face, face_style, background, show_overlay,
        detection, presence, advanced_enabled, *advanced, progress=gr.Progress()):
    src = validate_upload(video)
    config = build_config(show_pose, show_hands, show_face, face_style, background, show_overlay,
                          detection, presence, advanced_enabled, *advanced)
    out = OUTPUT_DIR / f"{safe_stem(src.stem)}_skeleton_{datetime.now():%Y%m%d-%H%M%S}.mp4"
    progress(0, desc="Loading model…")

    def on_progress(done: int, total: int) -> None:
        progress(done / total, desc=f"Frame {done}/{total}")

    try:
        stats = process_video(src, out, config, progress_cb=on_progress)
    except VideoReadError as exc:
        raise gr.Error(f"Could not read this video: {exc}") from exc
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc
    return str(out), str(out), format_stats(stats)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="VSL Skeleton Visualizer") as demo:
        gr.Markdown(
            "# VSL Skeleton Visualizer\n"
            "Upload a Vietnamese Sign Language video to extract **MediaPipe Holistic** landmarks "
            "(pose 33 · face 478 · 21 per hand) and render them as a skeleton for quality checks."
        )
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.File(label="Input video (.mp4 / .avi / .mov)", type="filepath",
                                   file_types=sorted(ALLOWED_EXTENSIONS))
                input_preview = gr.Video(label="Input preview", interactive=False, height=260)
                with gr.Group():
                    with gr.Row():
                        show_pose = gr.Checkbox(value=True, label="Pose")
                        show_hands = gr.Checkbox(value=True, label="Hands")
                        show_face = gr.Checkbox(value=True, label="Face")
                    face_style = gr.Radio(["Contours", "Mesh"], value="Contours", label="Face style")
                    background = gr.Radio(["Original", "Black"], value="Original", label="Background")
                    show_overlay = gr.Checkbox(value=True, label="Show frame index & missing-hand warnings")
                detection = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Detection confidence",
                                      info="Face & pose detection")
                presence = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Presence / tracking confidence",
                                     info="Face & pose presence, hand landmarks")
                with gr.Accordion("Advanced thresholds", open=False):
                    advanced_enabled = gr.Checkbox(
                        value=False, label="Use advanced values (overrides the two sliders above)")
                    advanced = [gr.Slider(0.0, 1.0, value=v, step=0.05, label=label)
                                for _, label, v in ADVANCED_FIELDS]
                process_btn = gr.Button("Process", variant="primary")
                gr.HTML(_legend_html())
            with gr.Column(scale=1):
                video_out = gr.Video(label="Skeleton video", interactive=False)
                file_out = gr.File(label="Download result", interactive=False)
                stats_out = gr.Markdown()

        video_in.upload(prepare_upload, inputs=video_in, outputs=input_preview)
        video_in.clear(lambda: None, outputs=input_preview)

        process_btn.click(
            run,
            inputs=[video_in, show_pose, show_hands, show_face, face_style, background, show_overlay,
                    detection, presence, advanced_enabled, *advanced],
            outputs=[video_out, file_out, stats_out],
        )
    return demo


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    build_ui().queue().launch(server_name="127.0.0.1", server_port=7860,
                              allowed_paths=[str(OUTPUT_DIR)])


if __name__ == "__main__":
    main()
