# AGENTS.md — Quy chuẩn Phối hợp AI Agent & Hệ thống Thiết kế (NutriVision AI)

Tài liệu này định nghĩa quy trình làm việc chuẩn cho AI Agent trong dự án **NutriVision AI** (*Phân vùng thực thể hình ảnh món ăn Việt Nam, ước lượng thể tích 3D tính Calo và gợi ý dinh dưỡng*), đặc biệt là cách **phối hợp song kiếm hợp bích** giữa hai bộ kỹ năng thiết kế hàng đầu đã cài đặt trong `.agent/skills/`:
1. **`ui-ux-pro-max`** (`.agent/skills/ui-ux-pro-max/SKILL.md`) — *Trí tuệ dữ liệu UI/UX & Khởi tạo Hệ thống Thiết kế (Searchable Design Intelligence).*
2. **`impeccable`** (`.agent/skills/impeccable/SKILL.md`) — *Giám đốc Nghệ thuật, Tinh chỉnh Thực thi & Kiểm định Chống "AI Slop" (Craft Direction & Deterministic Quality Assurance).*

---

## 1. Kiến trúc Dự án & Ranh giới An toàn (Core Guardrails)

Khi thực hiện bất kỳ thay đổi nào trong dự án, Agent phải nắm rõ cấu trúc tách biệt giữa **Frontend (UI/UX)** và **Backend (Computer Vision & Toán học)**:

- **Tầng Giao diện & Trải nghiệm (`Frontend / Streamlit UI`):**
  - `src/app.py`: Bố cục giao diện chính, Sidebar tự động hóa (`AUTO_DISH_CALIBRATION`), thẻ Metric HTML, biểu đồ Plotly (Donut/Gauge), bảng kỹ thuật số và tư vấn thực đơn.
  - `src/ui_styles.py`: Toàn bộ hệ thống Design Tokens, CSS Variables, Typography, Glassmorphism, Card/Badge/Tab styling.
  - `.streamlit/config.toml` & `src/.streamlit/config.toml`: Cấu hình theme gốc của Streamlit.
- **Tầng Thị giác Máy tính & Định lượng (`Backend / AI & Math Core`):**
  - `src/detect.py`: Phân vùng `YOLOv8-seg` (`models/food_seg.pt`), gom cụm cấp độ đĩa (`Dish-Level Grouping`), phân loại `models/food_cls.pt`, và hậu kỳ mask linh hoạt theo nhóm món ăn (`CLASS_MASK_POSTPROCESS_GROUPS`: Nhóm 1 giữ nguyên 100% mask gốc sắc nét; Nhóm 2 đóng hình thái học với kernel `7x7` hoặc `9x9`).
  - `src/volume.py`: Trích xuất đặc trưng hình học (`bbox_x`, `bbox_y`, `bbox_area`, `cnt_area`, `area_ratio`, hệ số hình dạng `g_b`) và hiệu chuẩn kích thước vật lý (`L_ppx`, `L_ppy`, `surface_area_cm2`, `volume_cm3`, `weight_g`).
  - `src/calorie.py` & `src/nutrition_vn.csv`: Cơ sở dữ liệu dinh dưỡng 10 món ăn Việt Nam, tính BMI, BMR, TDEE và gợi ý khẩu phần.
  - `src/pipeline.py`: Cầu nối xử lý ảnh, vẽ lớp phủ (`alpha_blend_and_draw_contours` với `cv2.CHAIN_APPROX_NONE`) và thanh trượt so sánh ảnh (`Before/After Slider`).

> **QUY TẮC BẤT DI BẤT DỊCH:**
> - Khi thực hiện tác vụ nâng cấp UI/UX, **tuyệt đối không làm hỏng chữ ký hàm (function signatures)** hoặc luồng dữ liệu từ `detect.py` → `volume.py` → `calorie.py` → `pipeline.py`.
> - Khi render HTML tùy chỉnh nhiều dòng trong `src/app.py`, luôn đi qua hàm `render_html(raw_html)` (loại bỏ khoảng trắng đầu dòng) để trình phân tích Markdown của Streamlit không biến các thẻ HTML lồng nhau thành khối code (`<pre><code>`).
> - Không tạo các file nháp/rác trong thư mục gốc của dự án.

---

## 2. Phân vai & Phối hợp 2 Skill: `ui-ux-pro-max` + `impeccable`

Hai skill này không chồng chéo mà **bổ trợ tuần tự** cho nhau theo mô hình **"Tra cứu Chuẩn mực (`ui-ux-pro-max`) → Chế tác Tinh xảo & Kiểm định (`impeccable`)"**:

| Tiêu chí | Skill 1: `ui-ux-pro-max` | Skill 2: `impeccable` |
| :--- | :--- | :--- |
| **Định vị** | **Kiến trúc sư Hệ thống & Thư viện Dữ liệu** | **Giám đốc Sáng tạo & Chuyên gia Kiểm định (QA/UX)** |
| **Thế mạnh cốt lõi** | Cơ sở dữ liệu BM25 với 80 phong cách UI, 192 bảng màu theo ngành, 74 cặp font, 25 loại biểu đồ, 120 quy tắc UX & Accessibility. | Tiêu chuẩn "Craft Floor" chống giao diện AI đại trà (AI slop), 24 lệnh điều hướng thiết kế (`polish`, `critique`, `audit`, `distill`, `bolder`, `quieter`, `harden`...) và bộ dò lỗi tự động. |
| **Giai đoạn sử dụng** | **Bước 1 (Nghiên cứu & Lập kế hoạch)** & **Bước 2 (Chọn Token, Màu sắc, Biểu đồ)** | **Bước 3 (Trước & Trong khi viết code UI)** & **Bước 4 (Đánh giá, Tinh chỉnh & Hoàn thiện)** |

---

## 3. Quy trình 4 Bước Chuẩn khi Thiết kế / Nâng cấp Giao diện

Mỗi khi người dùng yêu cầu thiết kế mới, cải tiến giao diện, thêm biểu đồ hoặc tối ưu trải nghiệm người dùng trên `NutriVision AI`, Agent phải tuân thủ quy trình 4 bước sau:

### Bước 1: Tra cứu & Định hình Hệ thống Thiết kế với `ui-ux-pro-max`
Trước khi chọn màu sắc, bố cục thẻ, biểu đồ hay kiểu chữ, hãy truy vấn cơ sở dữ liệu của `ui-ux-pro-max` bằng Python CLI:

```powershell
# 1. Tạo hoặc tra cứu hệ thống thiết kế tổng thể cho ứng dụng Health-Tech / Food AI
python ".agent/skills/ui-ux-pro-max/scripts/search.py" "health nutrition food tracker analytics" --design-system -p "NutriVision AI"

# 2. Tra cứu chuyên sâu theo từng miền (domain) khi giải quyết bài toán cụ thể:
python ".agent/skills/ui-ux-pro-max/scripts/search.py" "macro nutrient donut gauge progress" --domain chart
python ".agent/skills/ui-ux-pro-max/scripts/search.py" "dashboard card contrast focus label" --domain ux
python ".agent/skills/ui-ux-pro-max/scripts/search.py" "wellness organic food clean" --domain color
python ".agent/skills/ui-ux-pro-max/scripts/search.py" "modern analytics dashboard readable" --domain typography
```

- **Đầu ra cần lấy từ `ui-ux-pro-max`:**
  - Phân cấp màu sắc ngữ nghĩa (Semantic Colors): giữ vững bảng màu nhận diện của NutriVision AI (Emerald `#10B981` cho Sức khỏe, Coral Orange `#F97316` cho Năng lượng, Indigo `#6366F1` cho AI Vision; Đỏ `#EF4444` cho Calo, Xanh `#3B82F6` cho Protein, Vàng `#F59E0B` cho Carbs, Tím `#8B5CF6` cho Fat).
  - Loại biểu đồ tối ưu cho dữ liệu dinh dưỡng (Donut Chart có tâm tổng hợp, Gauge/Bullet Chart so sánh ngưỡng khuyến nghị).
  - Các tiêu chuẩn Accessibility (tương phản tối thiểu `4.5:1` cho chữ thường, `3:1` cho thành phần đồ họa, không phụ thuộc duy nhất vào màu sắc mà luôn kèm icon/nhãn).

### Bước 2: Thiết lập Chuẩn Chất lượng ("Craft Floor") với `impeccable`
Ngay trước khi chỉnh sửa `src/ui_styles.py` hoặc `src/app.py`, Agent **bắt buộc** đọc:
- `.agent/skills/impeccable/SKILL.md`
- `.agent/skills/impeccable/reference/craft-floor.md`
- Và tài liệu lệnh tương ứng trong `.agent/skills/impeccable/reference/` (ví dụ: `operate.md` cho giao diện ứng dụng/dashboard, `polish.md`, `typeset.md`, `layout.md`).

**Các nguyên tắc "Craft Floor" từ `impeccable` phải áp dụng cho NutriVision AI:**
1. **Chế độ bề mặt (`Operate` + `Read`):**
   - Tab 1 (*Phân tích Bữa ăn & AI Vision*) và Tab 2 (*Tư vấn Thực đơn*) hoạt động ở chế độ **Operate**: ưu tiên khả năng quét thông tin nhanh (scannability), mật độ dữ liệu hợp lý, căn lề số liệu dạng bảng (`font-variant-numeric: tabular-nums`), và tự động hóa tối đa cho người dùng phổ thông.
   - Tab 3 (*Báo cáo Đề tài & Phương pháp*) hoạt động ở chế độ **Read**: ưu tiên nhịp điệu đọc, độ rộng dòng thoải mái và minh họa công thức toán học trực quan.
2. **Nói KHÔNG với "AI Slop" (Anti-Patterns):**
   - Không lồng quá 2 cấp thẻ có viền (`card-in-card-in-card`). Sử dụng khoảng trắng, đường kẻ phân cách mảnh (`1px solid #E2E8F0`) hoặc nền phân vùng tinh tế thay vì đóng khung mọi thứ.
   - Không dùng chữ xám nhạt trên nền màu làm mất độ tương phản (luôn dùng `#0F172A` cho tiêu đề/số liệu chính và `#475569` cho nhãn phụ trên nền sáng).
   - Không để nhãn, badge hoặc chip bị tràn chữ hay cắt cụt mất ngữ nghĩa ở màn hình hẹp.

### Bước 3: Triển khai Code Giao diện Đồng bộ (`ui-styling` & `design-system`)
Khi viết CSS trong `src/ui_styles.py` và cấu trúc component trong `src/app.py`:
- Sử dụng hệ thống biến CSS (`:root`) cho màu sắc, độ bo góc (`border-radius`), bóng đổ (`box-shadow`) và font chữ (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`).
- Đảm bảo mọi thẻ số liệu (Metric Cards), thanh tiến độ (Progress Bars), và bảng thông số hình học đều căn chỉnh thẳng hàng, số liệu dùng `tabular-nums` hoặc font monospace cho các biến kỹ thuật (`L_ppx`, `L_ppy`, `cnt_area`, `g_b`).

### Bước 4: Đánh giá, Tinh chỉnh & Kiểm định Cuối cùng với `impeccable`
Sau khi hoàn thành chỉnh sửa giao diện, sử dụng bộ lệnh của `impeccable` để rà soát chất lượng trước khi bàn giao:
- **Đánh giá UX & Phân cấp thị giác (`critique`):** Kiểm tra theo `.agent/skills/impeccable/reference/critique.md` xem mắt người dùng có nhìn thấy ngay Kết quả Phân vùng AI và Tổng Năng lượng Calo trong 3 giây đầu tiên không.
- **Tối giản hóa (`distill`):** Loại bỏ các điều khiển thừa thãi khỏi luồng chính (giữ các thanh trượt kỹ thuật bên trong `st.expander("⚙️ Cài đặt nâng cao (Tùy chọn)", expanded=False)`).
- **Gia cố trường hợp biên (`harden`):** Đảm bảo giao diện hiển thị đẹp ngay cả khi ảnh tải lên không phát hiện được món ăn, khi độ tự tin thấp (`ambiguous`), hoặc khi tên món ăn tiếng Việt dài.
- **Chạy công cụ kiểm tra tự động (khi kiểm tra file HTML/CSS xuất ra hoặc URL local):**
  ```powershell
  & ".\.agent\skills\impeccable\scripts\impeccable.cmd" detect src/
  ```

---

## 4. Bảng Ánh xạ Lệnh Nhanh cho Nhà phát triển (Quick Command Cheat Sheet)

Người dùng hoặc nhà phát triển có thể ra lệnh ngắn gọn trong khung chat, và Agent sẽ tự động kích hoạt tổ hợp skill tương ứng:

- **"Đánh giá và chấm điểm giao diện hiện tại"**
  → Kết hợp `impeccable critique` (`.agent/skills/impeccable/reference/critique.md`) + danh sách kiểm tra UX ưu tiên 1–10 của `ui-ux-pro-max` (`.agent/skills/ui-ux-pro-max/references/quick-reference.md`).
- **"Làm giao diện gọn gàng, bớt rối mắt hơn"**
  → Kích hoạt `impeccable distill` (`reference/distill.md`) + `impeccable quieter` (`reference/quieter.md`) để lược bỏ khung viền thừa và gom nhóm thông tin phụ.
- **"Làm nổi bật khu vực Hero / Kết quả AI hơn"**
  → Kích hoạt `impeccable bolder` (`reference/bolder.md`) + tra cứu hiệu ứng/màu sắc từ `ui-ux-pro-max` (`--domain style`).
- **"Tối ưu bảng biểu, font chữ và khoảng cách"**
  → Kích hoạt `impeccable typeset` (`reference/typeset.md`) + `impeccable layout` (`reference/layout.md`).
- **"Chuẩn hóa tài liệu thiết kế của dự án"**
  → Kích hoạt `impeccable init` (`PRODUCT.md`) & `impeccable document` (`DESIGN.md`) kết hợp xuất chuẩn `MASTER.md` từ `ui-ux-pro-max` (`--design-system --persist`).
- **"Kiểm tra toàn diện trước khi nộp báo cáo / bảo vệ khóa luận"**
  → Kích hoạt `impeccable audit` (`reference/audit.md`) + `impeccable polish` (`reference/polish.md`) + Pre-Delivery Checklist trong `.agent/skills/ui-ux-pro-max/references/pro-rules.md`.
