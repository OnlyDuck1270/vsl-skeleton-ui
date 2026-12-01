# Thiết kế: UI trực quan hoá khung xương VSL (MediaPipe Holistic)

Ngày: 2026-12-01 · Nguồn yêu cầu: `BẢN ĐẶC TẢ MỤC TIÊU & PHÂN TÍCH TÀI LIỆU THAM KHẢO (DÀNH CHO AI AGENT).md`

## 1. Mục đích & lý do

Nhóm xây hệ thống dịch ngôn ngữ ký hiệu tiếng Việt (VSL) → văn bản. Nhóm trưởng huấn luyện mô hình; phần này là
**UI tạm thời** để nhóm đưa video VSL vào và nhận lại video đã vẽ khung xương MediaPipe Holistic, nhằm **kiểm tra
chất lượng bắt điểm** (mất dấu tay do che khuất / nhoè chuyển động) trước khi dữ liệu đi vào bước huấn luyện.

Luồng duy nhất: `Video VSL → MediaPipe Holistic → Video khung xương`.

## 2. Mục tiêu / Ngoài phạm vi / Phản mục tiêu

**Mục tiêu**
- Upload `.mp4`, `.avi`, `.mov`.
- Bắt đồng thời Pose (33), Face (478), Tay trái (21), Tay phải (21).
- Video đầu ra giữ nguyên FPS và độ phân giải gốc, đồng bộ thời gian với video gốc.
- Bật/tắt từng lớp Pose / Hands / Face; chỉnh ngưỡng tin cậy trên UI.
- Progress bar theo từng khung hình.
- Preview video kết quả trên UI + nút download.

**Ngoài phạm vi (chốt với người dùng: phương án A)**
- Không dịch sang văn bản, không huấn luyện mô hình.
- Không xuất keypoints `.npy`/`.json` lúc này — nhưng code tách mô-đun để sau thêm dễ.
- Không xử lý webcam thời gian thực.

**Phản mục tiêu** (chạy được nhưng vẫn coi là thất bại)
- Video đầu ra không phát được trên trình duyệt / bị lệch FPS, sai kích thước so với gốc.
- Khung xương các nhóm điểm cùng màu, không phân biệt được tay nào mất dấu.
- App crash khi gặp khung hình hỏng/rỗng thay vì bỏ qua và tiếp tục.

## 3. Ràng buộc

- Máy người dùng: Windows 11, **Python 3.13**, chưa có ffmpeg hệ thống.
- Đã kiểm tra: mọi bản `mediapipe` cho Python 3.13 (≥ 0.10.30) **không còn** `mp.solutions.holistic`;
  bản 1.2.3 có `mediapipe.tasks.python.vision.HolisticLandmarker` + `drawing_utils`.
- Thư viện: `mediapipe`, `opencv-python`, `gradio`, `imageio-ffmpeg`, `numpy` (pin phiên bản trong `requirements.txt`).
- Giao diện **tiếng Anh** (phục vụ báo cáo/demo COS40005).

## 4. Các hướng đã cân nhắc

| Hướng | Đánh đổi | Kết quả |
|---|---|---|
| **1. Tasks API `HolisticLandmarker` trên Python 3.13** | Chạy ngay, được duy trì; cần tải file model `.task`; 7 ngưỡng thay vì 2; mặt 478 điểm | **Được chọn** |
| 2. Legacy `mp.solutions.holistic` + venv Python 3.12 | Bám sát đặc tả (2 ngưỡng, 468 điểm) nhưng phải cài thêm Python, API đã bị khai tử | Loại |
| UI: Gradio vs Streamlit | Gradio có sẵn video in/out, download, `gr.Progress`; Streamlit rerun cả script khi đổi widget | **Gradio** (quyết định của agent) |

## 5. Thiết kế

### 5.1 Cấu trúc mã nguồn

```
UI/
├─ app.py                       # Gradio UI (ui_renderer layer) — chỉ lo giao diện
├─ vsl_skeleton/
│  ├─ config.py                 # dataclass ProcessingConfig (ngưỡng, lớp bật/tắt, nền)
│  ├─ model_assets.py           # tải & cache models/holistic_landmarker.task
│  ├─ holistic_extractor.py     # bọc HolisticLandmarker (VIDEO mode) → kết quả từng frame
│  ├─ renderer.py               # vẽ skeleton theo nhóm màu, lớp bật/tắt, nền gốc/đen
│  ├─ video_io.py               # đọc metadata, lặp frame an toàn, ghi H.264
│  └─ pipeline.py               # process_video(input, config, progress_cb) → (output_path, stats)
├─ tests/                       # pytest
├─ models/                      # file .task (tải tự động lần đầu)
├─ outputs/                     # video kết quả
├─ requirements.txt
└─ README.md                    # cài đặt & chạy
```

`holistic_extractor` không biết gì về UI; `pipeline` không import Gradio → sau này thêm xuất keypoints chỉ cần
thêm một "sink" trong `pipeline`.

### 5.2 Xử lý video

- Đọc bằng OpenCV: lấy FPS, width, height, số frame. FPS không hợp lệ (0/NaN) → mặc định 30 và báo cảnh báo trên UI.
  Số frame không tin cậy (một số `.avi`/`.mov`) → progress dựa vào ước lượng, không crash nếu vượt.
- Frame đọc lỗi/rỗng: bỏ qua lỗi đọc cuối file; frame rỗng giữa video → ghi lại frame trước đó (giữ đồng bộ thời gian)
  và đếm vào thống kê.
- Timestamp cho `detect_for_video`: `round(frame_idx * 1000 / fps)`, đảm bảo tăng nghiêm ngặt.
- Video dọc/ngang: giữ nguyên tỉ lệ; dựa vào OpenCV tự áp metadata xoay.
- Ghi bằng `imageio-ffmpeg`: H.264 (`libx264`), `yuv420p`, đúng FPS gốc → phát được trên trình duyệt.
  Kích thước lẻ (H.264 yêu cầu chẵn) → pad 1px, ghi chú trong thống kê.
- Âm thanh bị bỏ (không cần cho video ký hiệu) — quyết định của agent.

### 5.3 Trực quan hoá

- Màu riêng cho từng nhóm: Pose, Face, Tay trái, Tay phải (bảng màu tương phản cao, có chú thích trên UI).
- Face mặc định vẽ contours (mắt, lông mày, môi, viền mặt — các đặc trưng non-manual), tuỳ chọn vẽ full mesh.
- Nền: mặc định vẽ đè lên video gốc; công tắc chuyển sang nền đen.
- Tuỳ chọn hiển thị chỉ số frame và trạng thái "L-hand / R-hand missing" ở góc video để dễ soi mất dấu.

### 5.4 Giao diện (Gradio, tiếng Anh)

```
┌ VSL Skeleton Visualizer ─────────────────────────────────────────┐
│ [ Upload video (.mp4/.avi/.mov) ]     │  [ Output video preview ]│
│ Layers: [x] Pose [x] Hands [x] Face   │                          │
│ Face style: (•) Contours ( ) Mesh     │  [ Download ]            │
│ Background: (•) Original ( ) Black    │                          │
│ Detection confidence   ──●──  0.5     │  Stats:                  │
│ Presence/Tracking conf ──●──  0.5     │  frames, FPS, resolution │
│ ▸ Advanced thresholds (7 sliders)     │  % frames w/ L/R hand,   │
│ [ Process ]   ████████░░ 412/600 fr.  │  face, pose; time taken  │
└──────────────────────────────────────────────────────────────────┘
```

- Hai thanh chính áp chung: *Detection* → `min_face_detection_confidence`, `min_pose_detection_confidence`;
  *Presence/Tracking* → `min_face_presence_confidence`, `min_pose_presence_confidence`, `min_hand_landmarks_confidence`.
  Mục *Advanced* cho chỉnh riêng từng giá trị và 2 ngưỡng suppression.
- Bảng thống kê tỉ lệ frame có tay trái/phải/mặt/thân — quyết định của agent, phục vụ trực tiếp mục tiêu kiểm tra
  mất dấu tay.
- Chạy cục bộ: `python app.py` → `http://127.0.0.1:7860`. Không bật share link công khai.

### 5.5 Kiểm thử

- pytest cho `video_io` (FPS/kích thước giữ nguyên, frame rỗng, kích thước lẻ), `renderer` (bật/tắt lớp, nền đen),
  `pipeline` (video tổng hợp ngắn → output tồn tại, đúng số frame/FPS/kích thước).
- Chạy end-to-end với video VSL thật do người dùng đặt vào thư mục dự án.

## 6. Quyết định của agent (người dùng có thể sửa)

Gradio; bỏ âm thanh; Face mặc định contours; bảng thống kê phát hiện; overlay frame index/missing-hand; FPS mặc định 30
khi metadata hỏng; tải model tự động vào `models/`; output vào `outputs/`; upload qua `gr.File` + ô *Input preview* H.264 riêng (video dataset dùng codec FMP4 trình duyệt không phát được — phân tích vẫn đọc file gốc).

## 7. Để lại cho người thực hiện

Chọn bảng màu cụ thể, độ dày nét vẽ theo độ phân giải, xác minh URL tải model chính thức, pin phiên bản chính xác.
