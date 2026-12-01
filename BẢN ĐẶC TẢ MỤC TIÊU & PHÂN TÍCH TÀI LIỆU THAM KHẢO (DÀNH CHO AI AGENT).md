#### 1. Bối cảnh dự án & Phân rã vai trò

- **Mục tiêu tổng thể của nhóm:** Xây dựng hệ thống dịch ngôn ngữ ký hiệu tiếng Việt (Vietnamese Sign Language - VSL) sang văn bản (Sign-to-Text).
    
- **Phân công công việc:**
    
    - **Nhóm trưởng:** Phụ trách huấn luyện mô hình AI (Model Training).
        
    - **Nhiệm vụ của tôi (Phạm vi Agent cần hỗ trợ):** Xây dựng một giao diện người dùng (UI) tạm thời bằng ngôn ngữ **Python**, tích hợp **MediaPipe Holistic**, cho phép người dùng đưa đầu vào (input) là các video ngôn ngữ ký hiệu và xuất đầu ra (output) là video đã được trích xuất và vẽ trực quan hóa khung xương (skeleton).
        
- **Ràng buộc phạm vi (Scope Boundary):** Ở giai đoạn hiện tại, hệ thống **chưa** thực hiện bước suy luận dịch sang văn bản (inference/translation) và **không** yêu cầu huấn luyện mô hình học sâu. Trọng tâm duy nhất là luồng xử lý: `Input Video (VSL) -> Trích xuất đặc trưng MediaPipe Holistic -> Output Video (Skeleton Visualization)`.
    

#### 2. Phân tích yêu cầu kỹ thuật cốt lõi cho Prototype

Để đáp ứng đúng bài toán dịch ngôn ngữ ký hiệu tiếng Việt (VSL), bản prototype của Agent cần giải quyết 3 yêu cầu kỹ thuật chính:

1. **Bảo toàn đầy đủ thành phần biểu đạt (Holistic Tracking):** Ngôn ngữ ký hiệu không chỉ dựa vào chuyển động bàn tay (manual features) mà còn phụ thuộc vào tư thế cơ thể và biểu cảm khuôn mặt (non-manual features như hướng nhìn, chuyển động miệng, lông mày). Do đó, bắt buộc sử dụng giải pháp **MediaPipe Holistic** (kết hợp đồng thời Pose, Left/Right Hand và Face Mesh) thay vì chỉ dùng riêng lẻ Hand Tracking hoặc Pose Tracking.
    
2. **Xử lý video ngoại tuyến (Offline Video Processing):** Khác với luồng webcam thời gian thực (real-time stream), UI cần hỗ trợ đọc tệp video có sẵn từ người dùng, duy trì thông số khung hình gốc (FPS, độ phân giải) để ghi xuất tệp video kết quả mượt mà và đồng bộ thời gian.
    
3. **Trực quan hóa rõ ràng (Skeleton Rendering):** Khung xương vẽ trên output video phải phân tách trực quan các nhóm điểm mốc (mặt, hai bàn tay, khung người) để nhóm phát triển dễ dàng kiểm tra chất lượng bắt điểm (landmark detection quality), phát hiện hiện tượng mất dấu tay (occlusion/motion blur) trước khi đưa dữ liệu vào bước huấn luyện của nhóm trưởng.
    

#### 3. Danh sách tài liệu tham khảo được chọn lọc & Lý do sử dụng

Trong số 9 nguồn tài liệu từ file `ref.md`, các đường dẫn dưới đây được đánh giá là có giá trị trực tiếp nhất và được phân nhóm theo mục đích sử dụng cho AI Agent:

##### Nhóm A: Tài liệu nền tảng về thuật toán & trích xuất khung xương (Ưu tiên số 1)

- **MediaPipe Holistic – Simultaneous Face, Hand and Pose Prediction on Device (Google Research Blog)**
    
    - **URL:** [https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/](https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/)
        
    - **Giá trị tham khảo:** Cung cấp kiến trúc chuẩn của MediaPipe Holistic (tổng cộng 543 landmarks gồm 33 điểm Pose, 468 điểm Face và 21 điểm cho mỗi bàn tay) cùng cơ chế vùng quan tâm (ROI) giúp tối ưu độ chính xác khi hai tay di chuyển nhanh. Agent dùng tài liệu này làm cơ sở thiết kế cấu trúc trích xuất và vẽ kết nối (connections) cho Face, Pose và Hands.
        

##### Nhóm B: Dữ liệu video mẫu VSL để kiểm thử UI & chất lượng bắt điểm (Ưu tiên số 2)

- **VSL400 Dataset (Kaggle)**
    
    - **URL:** [https://www.kaggle.com/datasets/bowboochua9/vsl400](https://www.kaggle.com/datasets/bowboochua9/vsl400)
        
- **VSL Vietnamese Sign Language v2 (Kaggle)**
    
    - **URL:** [https://www.kaggle.com/datasets/nguyenanfms/vsl-vietnamese-sign-language-v2](https://www.kaggle.com/datasets/nguyenanfms/vsl-vietnamese-sign-language-v2)
        
- **VSL Vietnamese Sign Languages (Kaggle)**
    
    - **URL:** [https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages](https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages)
        
- **ViSign3V (Hugging Face Dataset)**
    
    - **URL:** [https://huggingface.co/datasets/Abcxyz2501/ViSign3V](https://huggingface.co/datasets/Abcxyz2501/ViSign3V)
        
    - **Giá trị tham khảo:** Cung cấp nguồn video ngôn ngữ ký hiệu tiếng Việt thực tế với nhiều góc quay, tốc độ tay và điều kiện ánh sáng khác nhau. Agent sử dụng các đặc điểm của nhóm dữ liệu này để thiết kế cơ chế đọc video an toàn (xử lý lỗi khung hình trống, tỷ lệ khung hình dọc/ngang, và cấu hình ngưỡng tin cậy `min_detection_confidence` / `min_tracking_confidence` phù hợp cho video ký hiệu).
        

##### Nhóm C: Tài liệu tham khảo mở rộng về chuẩn hóa dữ liệu & tích hợp tương lai (Ưu tiên số 3)

- **Multi-VSL-front-skeleton (Hugging Face Dataset)**
    
    - **URL:** [https://huggingface.co/datasets/Tri1/Multi-VSL-front-skeleton](https://huggingface.co/datasets/Tri1/Multi-VSL-front-skeleton)
        
- **Vietnamese-Sign-Language-Recognition (GitHub)**
    
    - **URL:** [https://github.com/photienanh/Vietnamese-Sign-Language-Recognition](https://github.com/photienanh/Vietnamese-Sign-Language-Recognition)
        
- **VSL-GH (GitHub)**
    
    - **URL:** [https://github.com/nguyentheanh822/VSL-GH](https://www.google.com/search?q=https://github.com/nguyentheanh822/VSL-GH)
        
    - **Giá trị tham khảo:** Minh họa cách các dự án VSL tổ chức dữ liệu khung xương đầu ra và tiền xử lý. Dù không bắt buộc cho bước vẽ video UI hiện tại, Agent có thể tham khảo để thiết kế kiến trúc mã nguồn theo dạng mô-đun (tách biệt phần `holistic_extractor` và phần `ui_renderer`), giúp dễ dàng mở rộng tính năng xuất tọa độ keypoints (`.npy`/`.json`) cho nhóm trưởng về sau.
        

#### 4. Tiêu chí nghiệm thu đầu ra cho AI Agent khi lập trình

Khi Sếp giao bản đặc tả này cho AI Agent để viết code, sản phẩm bàn giao cần thỏa mãn:

1. **Ngôn ngữ & Thư viện:** Viết bằng Python, sử dụng `mediapipe` (giải pháp Holistic), `opencv-python` để đọc/ghi khung hình và vẽ skeleton, kết hợp một thư viện UI Python gọn nhẹ (như Streamlit hoặc Gradio).
    
2. **Luồng tương tác người dùng:**
    
    - Cho phép tải lên (upload) tệp video định dạng phổ biến (`.mp4`, `.avi`, `.mov`).
        
    - Có tùy chọn bật/tắt hiển thị từng lớp khung xương (Pose, Hands, Face) và tùy chỉnh ngưỡng độ tin cậy (Confidence Threshold) ngay trên giao diện để dễ kiểm thử.
        
    - Hiển thị trạng thái tiến trình xử lý video theo từng khung hình (progress bar).
        
    - Phát lại (preview) video khung xương trực tiếp trên UI và cung cấp nút tải xuống (download) tệp video kết quả.