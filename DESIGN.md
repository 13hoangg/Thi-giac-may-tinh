---
name: NutriVision AI
description: Hệ thống AI phân vùng thực thể món ăn Việt Nam, ước lượng thể tích 3D tính Calo và tư vấn dinh dưỡng cá nhân hóa
colors:
  emerald-primary: "#059669"
  emerald-bright: "#10B981"
  emerald-deep: "#064E3B"
  coral-accent: "#EA580C"
  coral-bright: "#F97316"
  indigo-vision: "#6366F1"
  macro-calo: "#EF4444"
  macro-protein: "#3B82F6"
  macro-carbs: "#F59E0B"
  macro-fat: "#8B5CF6"
  surface-canvas: "#F8FAFC"
  surface-mint: "#F0FDF4"
  surface-card: "#FFFFFF"
  text-ink: "#0F172A"
  text-slate: "#334155"
  text-muted: "#475569"
  border-subtle: "#E2E8F0"
typography:
  display:
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.62rem"
    fontWeight: 800
    lineHeight: 1.24
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.18rem"
    fontWeight: 800
    lineHeight: 1.28
    letterSpacing: "-0.025em"
  title:
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.02rem"
    fontWeight: 700
    lineHeight: 1.35
  body:
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "0.90rem"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "0.78rem"
    fontWeight: 600
    lineHeight: 1.4
    fontFeature: "'tnum', 'cv02', 'cv03', 'cv04', 'cv11'"
rounded:
  sm: "10px"
  md: "16px"
  lg: "20px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "12px"
  md: "18px"
  lg: "24px"
  xl: "36px"
components:
  button-primary:
    backgroundColor: "{colors.emerald-primary}"
    textColor: "{colors.surface-card}"
    rounded: "{rounded.sm}"
    padding: "11px 22px"
  card-surface:
    backgroundColor: "{colors.surface-card}"
    textColor: "{colors.text-ink}"
    rounded: "{rounded.md}"
    padding: "20px 22px"
  badge-pill:
    backgroundColor: "{colors.surface-mint}"
    textColor: "{colors.emerald-primary}"
    rounded: "{rounded.pill}"
    padding: "5px 12px"
---

# Design System: NutriVision AI

## Overview

**Creative North Star: "The Precision Culinary Lab"**

NutriVision AI kết hợp sự tươi mới, giàu sức sống của ẩm thực Việt Nam với độ chính xác định lượng của phòng thí nghiệm Thị giác Máy tính. Giao diện tránh hoàn toàn vẻ ngoài nặng nề của các công cụ kỹ thuật truyền thống, đồng thời từ chối lối trang trí "AI slop" (như khung thẻ lồng ghép nhiều tầng hoặc chữ xám mờ trên nền màu). Không gian làm việc được xây dựng trên nền sáng dịu mắt (`#F8FAFC` chuyển nhẹ sang `#F0FDF4`), nơi ảnh chụp thực tế của món ăn và lớp phủ phân vùng AI luôn là tâm điểm thị giác.

Ở chế độ vận hành (**Operate** – Tab Phân tích & Tab Thực đơn), thiết kế ưu tiên khả năng quét thông tin nhanh (scannability), các con số định lượng căn hàng thẳng tắp (`tabular-nums`) và tương tác kéo mượt mà. Ở chế độ đọc học thuật (**Read** – Tab Hồ sơ Đề tài, Kỹ năng & Thực nghiệm), nhịp điệu bố cục mở rộng thoáng đãng, dẫn dắt người xem đi từ **Hero → Giới thiệu đề tài → Dự án & Kiến trúc nổi bật → Kỹ năng công nghệ → Kinh nghiệm thực nghiệm → Liên hệ**.

**Key Characteristics:**
- Bề mặt sáng trong trẻo với lưới thông tin phân tách bằng khoảng trắng và đường viền mảnh (`1px solid #E2E8F0`).
- Hệ thống màu sắc ngữ nghĩa kép: màu thương hiệu định hướng hành động và màu đa lượng (Macro Colors) cố định trên mọi thẻ số liệu, thanh tiến độ và biểu đồ.
- Chuyển động vi mô (micro-interactions) có chủ đích (`180ms–240ms cubic-bezier(0.16, 1, 0.3, 1)`), phản hồi tức thì khi di chuột và tự động tắt khi bật `prefers-reduced-motion`.

## Colors

Bảng màu kết hợp sắc xanh lục bảo của dinh dưỡng lành mạnh, cam san hô của năng lượng nhiệt đới và tím Indigo của công nghệ thị giác máy tính.

### Primary
- **Vitality Emerald** (`#059669` / `#10B981` / `#064E3B`): Màu nhận diện cốt lõi cho thương hiệu, trạng thái đạt chuẩn dinh dưỡng, tab đang kích hoạt và các điểm nhấn sức khỏe.

### Secondary
- **Macro Energy Coral** (`#EA580C` / `#F97316`): Điểm nhấn năng lượng cho nút hành động chính (CTA), con trượt so sánh ảnh và chỉ báo nhiệt lượng.
- **Vision Indigo** (`#6366F1`): Dành riêng cho các nhãn công nghệ AI Vision, thông số hình học (`YOLOv8-seg`, `3D Calibration`) và huy hiệu mô hình.

### Tertiary
- **Calorie Crimson** (`#EF4444`): Biểu thị Tổng Năng lượng (`kcal`).
- **Protein Cobalt** (`#3B82F6`): Biểu thị Chất đạm (`Protein`).
- **Carb Amber** (`#F59E0B`): Biểu thị Đường bột (`Carbs`).
- **Lipid Violet** (`#8B5CF6`): Biểu thị Chất béo (`Fat`).

### Neutral
- **Deep Slate Ink** (`#0F172A`): Màu chữ chính cho mọi tiêu đề, giá trị số liệu và nhãn quan trọng (đảm bảo tương phản > 12:1 trên nền trắng).
- **Balanced Slate** (`#334155` & `#475569`): Màu chữ cho đoạn văn thuyết minh, chú thích kỹ thuật và nhãn phụ (tương phản ≥ 4.8:1).
- **Lab Canvas & Mint Wash** (`#F8FAFC`, `#F0FDF4`, `#FFFFFF`): Nền ứng dụng và bề mặt thẻ dữ liệu.
- **Hairline Divider** (`#E2E8F0`): Đường viền phân tách tinh tế giữa các khối dữ liệu.

### Named Rules
**The Semantic Macro Lock Rule.** Bốn màu chất dinh dưỡng (`#EF4444` Calo, `#3B82F6` Protein, `#F59E0B` Carbs, `#8B5CF6` Fat) chỉ được phép dùng để biểu diễn đúng đại lượng dinh dưỡng tương ứng trên Metric Cards, Progress Bars và Plotly Charts; tuyệt đối không dùng chúng làm màu trang trí ngẫu nhiên.

**The High-Contrast Ink Rule.** Trên mọi bề mặt thẻ sáng hoặc có pha màu pastel, văn bản chính bắt buộc dùng `#0F172A` và văn bản phụ dùng `#475569` (hoặc sắc độ đậm của chính màu nền đó); cấm dùng chữ xám nhạt (`#94A3B8` trở lên) gây mỏi mắt.

## Typography

**Display Font:** `Inter` (fallback: `-apple-system`, `BlinkMacSystemFont`, `Segoe UI`, `sans-serif`)
**Body Font:** `Inter` (fallback: `-apple-system`, `BlinkMacSystemFont`, `sans-serif`)
**Label/Tabular Numeric Font:** `Inter` với OpenType `"tnum", "cv02", "cv03", "cv04", "cv11"` (`font-variant-numeric: tabular-nums`)

**Character:** Hiện đại, sắc sảo và thân thiện với dấu tiếng Việt; kết hợp vẻ ấm áp của `Plus Jakarta Sans` ở các tiêu đề lớn với sự chuẩn xác hình học của `JetBrains Mono` trên các bảng thông số kỹ thuật.

### Hierarchy
- **Display** (`800`, `1.85rem–2.0rem`, `line-height: 1.2`, `letter-spacing: -0.025em`): Tiêu đề Hero chính của ứng dụng.
- **Headline** (`800`, `1.25rem–1.4rem`, `line-height: 1.28`, `letter-spacing: -0.02em`): Tiêu đề các phân khu chính (Giới thiệu, Kiến trúc nổi bật, Kỹ năng công nghệ, Thực nghiệm, Liên hệ).
- **Title** (`700`, `0.98rem–1.05rem`, `line-height: 1.35`): Tiêu đề từng thẻ món ăn, thẻ kỹ năng và khung biểu đồ.
- **Body** (`400–500`, `0.92rem–0.96rem`, `line-height: 1.6`, độ rộng dòng `65–75ch` ở chế độ Read): Văn bản thuyết minh đề tài và lời khuyên dinh dưỡng.
- **Label & Technical Numerals** (`600–700`, `0.80rem–0.86rem`, `font-variant-numeric: tabular-nums`): Các biến số toán học (`cnt_area`, `bbox_area`, `g_b`, `L_ppx`, `L_ppy`, `kcal`, `g`).

### Named Rules
**The Tabular Numerals Rule.** Mọi con số đo lường (Calo, gram, cm², cm³, BMI, TDEE, độ tự tin %) bắt buộc bật `font-variant-numeric: tabular-nums` để thẳng hàng tuyệt đối khi đặt trong bảng hoặc lưới thẻ.

## Layout

- **Khung chứa chính (`block-container`):** Độ rộng tối đa `1440px`, căn giữa với khoảng đệm ngang linh hoạt (`1.2rem` đến `2.2rem`).
- **Bố cục 2 cột đối xứng cho Phân tích AI (Tab 1):** Cột trái (`1.05fr`) dành cho Trực quan hóa Thị giác Máy tính (Thanh trượt kéo Ảnh gốc ↔ Ảnh phân vùng + thông số hình học); Cột phải (`1.15fr`) dành cho Bảng điều khiển Dinh dưỡng (4 thẻ Metric 2×2 + Biểu đồ Donut & Gauge + Nhận xét khẩu phần).
- **Bố cục Hồ sơ & Báo cáo Đề tài (Tab 3):** Trải theo nhịp điệu 6 phần rõ ràng:
  1. **Hero Banner** (Đầu trang toàn cục)
  2. **Giới thiệu Đề tài & Bài toán Thực tế** (2 cột: Tầm nhìn đề tài + Tóm tắt đóng góp cốt lõi)
  3. **Dự án Nổi bật – Kiến trúc NutriVision AI 4 Tầng** (Lưới 4 thẻ tính năng cốt lõi)
  4. **Kỹ năng & Công nghệ (Tech Stack Matrix)** (Lưới 3 nhóm năng lực: Computer Vision & Deep Learning, Toán học Hình học 3D & Dinh dưỡng, Frontend & Data Visualization)
  5. **Kinh nghiệm Nghiên cứu & Thực nghiệm Mô hình** (Timeline các mốc cải tiến thuật toán + Bảng dữ liệu 10 món ăn + Đồ thị huấn luyện & Confusion Matrix)
  6. **Liên hệ & Thông tin Tác giả / Học thuật** (Thẻ thông tin liên hệ, hướng dẫn chạy thực nghiệm và liên kết mã nguồn)
- **Responsive Breakpoints:** Tự động chuyển lưới 4 cột → 2 cột ở `<= 1024px` và 1 cột chồng dọc ở `<= 768px` (mobile), giữ nguyên khả năng đọc mà không cắt cụt nhãn.

## Elevation & Depth

Hệ thống sử dụng **Tonal Layering kết hợp Ambient Soft Shadows**. Ở trạng thái nghỉ, các thẻ có viền mảnh `1px solid #E2E8F0` và bóng đổ khuếch tán rất nhẹ. Khi người dùng di chuột (`:hover`), thẻ nâng lên nhẹ nhàng (`translateY(-2px)`) kèm bóng đổ có màu sắc tinh tế lấy từ màu chủ đạo.

### Shadow Vocabulary
- **Resting Card (`--shadow-sm`):** `0 4px 16px -4px rgba(15, 23, 42, 0.05)` — dùng cho các thẻ thông tin tĩnh.
- **Interactive Lift (`--shadow-hover`):** `0 12px 26px -6px rgba(5, 150, 105, 0.14)` — dùng khi hover vào thẻ tính năng, thẻ thực đơn hoặc thẻ kỹ năng.
- **Hero Ambient (`--shadow-hero`):** `0 18px 36px -10px rgba(5, 150, 105, 0.24)` — dùng duy nhất cho Hero Header.

### Named Rules
**The Two-Layer Container Rule.** Tuyệt đối không lồng quá 2 cấp khung có viền (`card-in-card-in-card`). Bên trong một thẻ `.nv-glass-card` hoặc `.report-card`, các nhóm thông tin con phải được phân tách bằng khoảng trắng, nền màu nhạt (`#F8FAFC`) hoặc đường kẻ mảnh `1px`, không đóng thêm khung bóng đổ lồng nhau.

## Shapes

- **Hero & Main Containers:** Bo góc mềm mại (`20px–22px`) tạo cảm giác thân thiện của ứng dụng sức khỏe hiện đại.
- **Metric, Feature & Menu Cards:** Bo góc tiêu chuẩn (`16px`) với đường viền mảnh `1px solid #E2E8F0` và thanh nhấn mảnh (`3px`) ở cạnh trên cho các thẻ chỉ số.
- **Badges, Chips & Pills:** Bo tròn hoàn toàn (`999px`), cho phép tự động xuống dòng (`flex-wrap: wrap`) trên màn hình hẹp.

## Components

### Buttons
- **Shape:** Bo góc vừa phải (`12px`).
- **Primary:** Chuyển sắc mượt từ Emerald `#059669` sang `#10B981`, chữ trắng `#FFFFFF` (`font-weight: 700`), padding `0.65rem 1.4rem`.
- **Hover / Focus:** Nâng nhẹ `translateY(-2px)`, vòng focus rõ nét `2px solid #059669` (`outline-offset: 2px`).

### Cards / Containers
- **Corner Style:** Bo góc `16px`.
- **Background:** Trắng tinh khiết `#FFFFFF` hoặc bán trong suốt `rgba(255, 255, 255, 0.94)`.
- **Border:** `1px solid #E2E8F0`.
- **Internal Padding:** `1.15rem 1.3rem`.

### Navigation (Floating Pill Tabs)
- Thanh điều hướng 3 Tab dạng viên thuốc nổi trên nền trắng mờ (`border-radius: 16px`, padding `0.4rem`). Tab đang chọn nổi bật với nền Emerald `#059669` và chữ trắng `#FFFFFF`.

### Interactive Before/After Image Slider (Signature Component)
- Khung so sánh trực tiếp Ảnh gốc và Ảnh đã qua phân vùng `YOLOv8-seg` (với đường viền `CHAIN_APPROX_NONE`), đi kèm nút kéo tròn ở tâm giúp kiểm chứng trực quan độ bám sát của mặt nạ từng món ăn.

## Do's and Don'ts

### Do:
- **Do** giữ nguyên bảng màu ngữ nghĩa cố định cho 4 chất dinh dưỡng (`#EF4444`, `#3B82F6`, `#F59E0B`, `#8B5CF6`) ở mọi nơi xuất hiện.
- **Do** sử dụng hàm `render_html()` cho mọi khối HTML tùy chỉnh trong `src/app.py` để đảm bảo hiển thị sạch sẽ trên Streamlit.
- **Do** hỗ trợ đầy đủ `@media (prefers-reduced-motion: reduce)` và `@media (max-width: 768px)` cho toàn bộ các thành phần giao diện.

### Don't:
- **Don't** đặt nhãn phụ (eyebrow/kicker) dư thừa phía trên mọi tiêu đề nhỏ hoặc đánh số trang trí vô nghĩa.
- **Don't** dùng đường viền trái/phải dày (`border-left > 2px`) kiểu mặc định trên mọi thẻ thông báo; hãy dùng bố cục lưới gọn gàng và huy章 (badge) ngữ nghĩa.
- **Don't** làm thay đổi chữ ký hàm hoặc luồng tính toán của `src/detect.py`, `src/volume.py`, `src/calorie.py` và `src/pipeline.py`.
