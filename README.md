# 🔬 Phân vùng Thực thể Hình ảnh Món ăn Việt Nam, Ước lượng Thể tích Tính Calo và Gợi ý Dinh dưỡng

> **Đồ án môn học Thị Giác Máy Tính & Xử Lý Ảnh**  
> **Bài báo tham chiếu chính:** *Utilizing Mask R-CNN for Solid-Volume Food Instance Segmentation and Calorie Estimation* ([MDPI Applied Sciences 2022, 12(21), 10938](https://www.mdpi.com/2076-3417/12/21/10938#Calorie_Estimation_Approach))

---

## 👥 Nhóm Thực hiện Đề tài

| STT | Họ và tên | Mã sinh viên | Vai trò chuyên môn trong đề tài |
| :-: | :--- | :---: | :--- |
| 1 | **Nguyễn Duy Hoàng** | `24001671` | Thu thập & làm sạch dữ liệu ảnh món ăn Việt Nam bằng `pHash`, gán nhãn vùng (Polygon/Mask), huấn luyện mô hình Instance Segmentation (`YOLOv8-Seg`) & Classification (`YOLOv8-Cls`). |
| 2 | **Nguyễn Nhật Minh** | `24001687` | Nghiên cứu tối ưu suy luận **Edge AI** (đo độ trễ từng công đoạn ms/FPS, caching mô hình), xây dựng ứng dụng Web Demo tích hợp hệ thống gợi ý dinh dưỡng cá nhân hóa. |
| 3 | **Nguyễn Đăng Tuấn** | `24001716` | Xử lý dữ liệu ảnh số (`CLAHE`, `HSV/CIE-LAB`, `Morphology`), thuật toán ước lượng độ nổi/thể tích đơn mục (`Monocular Depth / Surface Relief`), tính toán đa lượng (`Macro`) & đánh giá độ chính xác (`IoU`, `mAP`, `MAE`). |

---

## 🔬 Luồng Kỹ thuật Xử lý Ảnh & Thị giác Máy tính (6 Công đoạn)

Hệ thống giải quyết cả ảnh chụp **một món ăn đơn lẻ** lẫn **một mâm cơm gia đình Việt Nam nhiều món (Multi-object)** có che khuất và biến thiên ánh sáng:

1. **Tiền xử lý ảnh số (`src/detect.py`):**
   - Chuẩn hóa hướng chụp EXIF, nội suy bảo toàn tỷ lệ (`cv2.INTER_AREA`).
   - Cân bằng biểu đồ độ chói thích nghi có giới hạn tương phản **`CLAHE`** trên kênh `L*` của không gian màu **`CIE-LAB`**, kết hợp lọc song phương bảo toàn biên **`cv2.bilateralFilter`**.
2. **Bóc tách thực thể đa bối cảnh (`YOLOv8-Seg` + Neo Tô/Chén `COCO`):**
   - Tự động phân biệt cảnh chụp **Đơn món** (gom cụm `Union-Find` các thành phần cơm, sườn, bì, chả, trứng trên 1 đĩa) và **Mâm cơm nhiều món (`Multi-object`)** (tách độc lập từng bát/đĩa trên mâm cơm).
3. **Phân loại hạt mịn & Hậu kỳ hình thái học theo lớp (`Class-Specific Morphology`):**
   - Nhận diện 10 món ăn Việt Nam bằng `models/food_cls.pt` (Top-1 Accuracy **93,17%**, Top-5 **99,85%** trên 2.019 ảnh kiểm thử).
   - **Nhóm 1 (Khối rắn, rõ viền – Bánh mì, Gỏi cuốn, Bánh xèo, Bánh bèo, Xôi xéo):** Giữ nguyên 100% biên gốc sắc nét (`CHAIN_APPROX_NONE`).
   - **Nhóm 2 (Món nước / Rời rạc – Phở, Bún bò Huế, Bún riêu, Cơm tấm, Bánh cuốn):** Đóng hình thái học `cv2.MORPH_CLOSE` với kernel vừa phải (`7×7`, `9×9`) và lọc thành phần liên thông 8 hướng (`cv2.connectedComponentsWithStats`).
4. **Dò Vật chuẩn Tự động & Khớp Hình học Phối cảnh (`src/volume.py`):**
   - Tự động dò **Thẻ chuẩn ISO/IEC 7810 ID-1 (`8.56 × 5.398 cm`)** đặt cạnh đĩa bằng dò biên **`Canny` + xấp xỉ đa giác lồi 4 đỉnh `cv2.approxPolyDP`** để suy ra tỷ lệ `cm/pixel` thực tế.
   - Khớp hình học Elip vành tô/đĩa bằng **`cv2.fitEllipse`** để ước lượng góc nghiêng camera $\theta = \arccos(b/a)$ và bù biến dạng phối cảnh theo 2 trục $L_{\text{ppx}}, L_{\text{ppy}}$.
5. **Ước lượng Bản đồ Độ nổi Bề mặt Đơn mục & Tích phân Thể tích (`Pixels → cm³`):**
   - Xây dựng bản đồ độ nổi $Z(x,y) \in [0, 1]$ từ tổ hợp biến đổi khoảng cách Euclid (`cv2.distanceTransform`), độ chói khuếch tán Lambertian (`CIE-LAB L*`) và năng lượng đạo hàm biên `cv2.Sobel`.
   - Tích phân thể tích cột điểm ảnh $V \ (\text{cm}^3)$, nhân khối lượng riêng $\rho \ (\text{g/cm}^3)$ trong CSDL động `src/nutrition_vn.csv` để tính khối lượng $W \ (\text{g})$, hàm lượng **Calo** và **Protein – Carbs – Fat**.
6. **Đánh giá Thực nghiệm (`IoU`, `Dice`, `MAE`) & Cá nhân hóa Dinh dưỡng (`src/app.py`, `src/calorie.py`):**
   - Trực quan hóa trực tiếp **6 ma trận ảnh trung gian**, đo độ trễ suy luận **Edge AI (`ms`, `FPS`)**, kiểm định sai số tuyệt đối trung bình **`MAE (kcal)`** và cảnh báo năng lượng theo chỉ số `BMI / BMR / TDEE`.

---

## 🏗️ Cấu trúc Thư mục

```text
Đề tài/
├── src/
│   ├── detect.py          # Tiền xử lý CLAHE, YOLOv8-Seg/Cls, tách mâm cơm Multi-object, Morphology & xuất 6 bước CV
│   ├── volume.py          # Bắt thẻ ATM (Canny+approxPolyDP), khớp Elip, Bản đồ độ nổi đơn mục & tích phân thể tích
│   ├── calorie.py         # Cơ sở dữ liệu dinh dưỡng động, tính BMI/BMR/TDEE & khuyến nghị khẩu phần
│   ├── pipeline.py        # Kết nối xử lý ảnh, vẽ biên CHAIN_APPROX_NONE, tứ giác thẻ chuẩn & thanh trượt đối chiếu
│   ├── app.py             # Ứng dụng thực nghiệm Thị Giác Máy Tính, Pipeline 6 bước & kiểm định MAE/IoU
│   ├── ui_styles.py       # Hệ thống Design Tokens & CSS giao diện phòng thí nghiệm CV
│   ├── check_dataset.py   # Làm sạch tập dữ liệu 9.039 ảnh bằng Perceptual Hash (pHash)
│   └── nutrition_vn.csv   # Bảng thông số vật lý (mật độ g/cm³, chiều cao chuẩn) & đa lượng 10 món Việt
├── models/                # food_seg.pt (YOLOv8-Seg), food_cls.pt (YOLOv8-Cls)
├── outputs/               # Đồ thị hội tụ results.png, confusion_matrix_normalized.png, dataset_summary.csv
├── PRODUCT.md             # Hồ sơ mục tiêu & phạm vi kỹ thuật theo Đăng ký đề tài
├── DESIGN.md              # Chuẩn thiết kế giao diện trực quan hóa Thị giác Máy tính
├── AGENTS.md              # Quy tắc bảo toàn kiến trúc dự án
└── requirements.txt       # Danh sách thư viện Python
```

---

## 🚀 Cài đặt & Khởi chạy

```bash
pip install -r requirements.txt
python -m streamlit run src/app.py
```

Ứng dụng chạy tại địa chỉ `http://localhost:8501`.
