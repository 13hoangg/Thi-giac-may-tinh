# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Giảng viên hướng dẫn & Hội đồng chấm Đồ án môn Thị Giác Máy Tính / Xử Lý Ảnh:** Kiểm tra tính chuẩn xác của toàn bộ pipeline xử lý ảnh số (tiền xử lý ánh sáng `CLAHE` trên `CIE-LAB`, phân tích sắc độ `HSV/LAB`, bóc tách đa vật thể `YOLOv8-Seg` cho cả đơn món và mâm cơm gia đình, hậu kỳ hình thái học phân lớp, dò vật chuẩn `Canny + approxPolyDP`, khớp elip góc nghiêng camera, ước lượng bản đồ độ nổi đơn mục `Monocular Surface Relief`) cũng như các chỉ số thực nghiệm (`IoU`, `mAP`, `MAE` Calo, độ trễ `Edge AI`).
- **Người dùng theo dõi dinh dưỡng bữa ăn Việt Nam:** Chụp ảnh một món ăn đơn lẻ hoặc một mâm cơm gia đình nhiều món để nhận kết quả khoanh vùng thực thể, quy đổi thể tích thực tế (`Pixels -> cm³ -> gram -> kcal`), cơ cấu đa lượng (`Protein`, `Carbs`, `Fat`) và cảnh báo cân bằng dinh dưỡng cá nhân hóa.

## Product Purpose

Thực hiện đề tài đăng ký môn học **Thị Giác Máy Tính**: *“Phân vùng thực thể hình ảnh món ăn Việt Nam, ước lượng thể tích tính Calo và gợi ý dinh dưỡng”*. Hệ thống giải quyết hạn chế của phương pháp tra cứu dinh dưỡng tĩnh bằng cách bóc tách mặt nạ điểm ảnh thực tế của từng món ăn, kết hợp hiệu chuẩn kích thước vật lý và tích phân độ nổi bề mặt đơn mục để ước lượng thể tích động (`cm³`) sát với khẩu phần thực tế.

## Positioning

Kết hợp **Xử lý ảnh cổ điển (CLAHE, HSV/CIE-LAB, Canny Edge + Polygon Approximation, Ellipse Perspective Fitting, Multi-Cue Monocular Surface Relief, Class-Specific Morphology)** với **Mạng nơ-ron sâu hai tầng (`YOLOv8-Seg` + `YOLOv8-Cls`)** hỗ trợ đồng thời ảnh đơn món và mâm cơm nhiều món có che khuất, đi kèm trực quan hóa 6 ma trận ảnh trung gian và kiểm định sai số tuyệt đối trung bình (`MAE`).

## Operating Context

- **Nhóm thực hiện đề tài:**
  1. **Nguyễn Duy Hoàng (`24001671`):** Thu thập & làm sạch dữ liệu ảnh bằng `pHash`, gán nhãn vùng Polygon/Mask, huấn luyện mô hình Instance Segmentation & Classification.
  2. **Nguyễn Nhật Minh (`24001687`):** Nghiên cứu tối ưu suy luận `Edge AI` (đo thời gian từng pha ms/FPS, tối ưu pipeline), xây dựng ứng dụng Web Demo tích hợp gợi ý dinh dưỡng.
  3. **Nguyễn Đăng Tuấn (`24001716`):** Xử lý dữ liệu ảnh, thuật toán ước lượng chiều sâu/thể tích đơn mục, tính toán đa lượng (`Macro`), đánh giá độ chính xác (`IoU`, `mAP`, `MAE`).
- **Bài báo cơ sở:** *Utilizing Mask R-CNN for Solid-Volume Food Instance Segmentation and Calorie Estimation*, MDPI Applied Sciences 2022, 12(21), 10938 (`https://www.mdpi.com/2076-3417/12/21/10938#Calorie_Estimation_Approach`).

## Capabilities and Constraints

- **Đầu vào đa bối cảnh:** Hỗ trợ ảnh chụp 1 món ăn đơn lẻ (gom cụm cấp độ đĩa) hoặc ảnh mâm cơm gia đình nhiều món (`Multi-object`, tách độc lập từng bát/đĩa).
- **Hiệu chuẩn vật lý đa chế độ:** Tự động dò tìm thẻ chuẩn chữ nhật ISO ID-1 (`8.56 × 5.398 cm`) bằng `Canny + cv2.approxPolyDP`, khớp elip `cv2.fitEllipse` tính góc nghiêng phối cảnh $\theta$, hoặc ánh xạ kích thước bát/đĩa chuẩn `AUTO_DISH_CALIBRATION`.
- **Ước lượng thể tích động cho cả 10 món ăn:** Tích phân cột điểm ảnh trên bản đồ độ nổi đơn mục $Z(x,y)$ cho cả nhóm món tô/đĩa (`area`) lẫn nhóm món rời (`count`).

## Brand Commitments

- Giao diện chuẩn Phòng thí nghiệm Thị giác Máy tính (**NutriVision CV Lab**): ưu tiên minh bạch thuật toán, trực quan hóa ma trận trung gian, bảng thông số hình học dạng số căn cột (`tabular-nums`) và tương phản chuẩn WCAG AA (`>= 4.5:1`).

## Evidence on Hand

- Mô hình đã huấn luyện: `models/food_seg.pt` (`YOLOv8-seg`), `models/food_cls.pt` (`YOLOv8-cls` đạt Top-1 Accuracy `93.17%`, Top-5 `99.85%`), `yolov8n-seg.pt`.
- Dữ liệu & Kết quả kiểm thử: Tập dữ liệu `9.039` ảnh đã khử trùng lặp bằng `pHash` (`outputs/dataset_summary.csv`), đồ thị hội tụ `outputs/results.png`, ma trận nhầm lẫn chuẩn hóa `outputs/confusion_matrix_normalized.png`.

## Product Principles

1. **Xử lý ảnh là trọng tâm:** Mọi bước biến đổi từ cân bằng sáng, không gian màu, hình thái học đến bản đồ độ nổi đều phải kiểm chứng và quan sát được trực tiếp trên giao diện.
2. **Định lượng động thay vì hằng số tĩnh:** Khối lượng và Calo của mọi thực thể đều phản ánh diện tích mặt nạ điểm ảnh thực tế, góc chụp và độ nổi bề mặt.
3. **Đánh giá định lượng minh bạch:** Cung cấp đầy đủ độ đo phân vùng (`IoU`, `Dice`), độ chính xác phân loại, tốc độ suy luận `Edge AI` (`ms`, `FPS`) và sai số tuyệt đối trung bình `MAE (kcal)`.
