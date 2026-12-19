# src/ui_styles.py
"""
Design Tokens & Minimalist CSS cho NutriVision AI
  - Phong cách: Clean Editorial / Typography-First Tool (không icon trang trí, không hiệu ứng AI màu mè).
  - Typography: 100% Inter + Tabular Numerals (tnum), bảo toàn Material Symbols nội bộ của Streamlit và KaTeX.
"""

SVG_ICONS: dict[str, str] = {}

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300..900;1,14..32,300..900&display=swap');

:root {
    --font-inter:    'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    --bg-canvas:     #F6F8FA;
    --surface-card:  #FFFFFF;
    --ink-900:       #0F172A;
    --ink-700:       #334155;
    --ink-500:       #475569;
    --emerald-600:   #059669;
    --emerald-700:   #047857;
    --coral-700:     #C2410C;
    --indigo-700:    #4338CA;
    --calo-color:    #EF4444;
    --calo-text:     #B91C1C;
    --pro-color:     #3B82F6;
    --pro-text:      #1D4ED8;
    --carb-color:    #F59E0B;
    --carb-text:     #B45309;
    --fat-color:     #8B5CF6;
    --fat-text:      #6D28D9;
    --border-light:  #E2E8F0;
    --border-strong: #CBD5E1;
    --shadow-subtle: 0 1px 2px rgba(15, 23, 42, 0.04);
}

/* 1. 100% INTER TYPOGRAPHY (PROTECTING STREAMLIT INTERNAL EXPANDER/CHEVRON GLYPHS & KATEX) */
html, body, .stApp,
h1, h2, h3, h4, h5, h6,
p, label, input, textarea, select,
table, th, td,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] p,
.nv-brand, .dish-photo-card, .bento-kpi-grid,
.metric-grid-4, .energy-card, .macro-stack, .callout-card,
.nv-table-wrap, .food-menu-grid, .section-bar, .zero-det-card, /* 9. CV STUDIO SWATCHES, CHIPS & HU MOMENTS */
.cv-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.35rem 0 0.7rem 0;
}
.cv-chip {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    border-radius: 6px;
    padding: 0.22rem 0.58rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink-700);
    font-variant-numeric: tabular-nums;
}
.cv-swatch-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.85rem;
}
.cv-swatch-card {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 9px;
    padding: 0.45rem;
    text-align: center;
}
.cv-swatch-box {
    width: 100%;
    height: 30px;
    border-radius: 6px;
    border: 1px solid rgba(15, 23, 42, 0.10);
    margin-bottom: 0.3rem;
}
.cv-swatch-hex {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--ink-900);
    font-variant-numeric: tabular-nums;
}
.cv-swatch-pct {
    font-size: 0.74rem;
    color: var(--ink-500);
    font-variant-numeric: tabular-nums;
}
.cv-hu-grid {
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    gap: 0.4rem;
    margin-top: 0.55rem;
}
.cv-hu-cell {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    border-radius: 8px;
    padding: 0.45rem 0.35rem;
    text-align: center;
    font-variant-numeric: tabular-nums;
}
.cv-hu-lbl {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--ink-500);
}
.cv-hu-val {
    font-size: 0.83rem;
    font-weight: 700;
    color: var(--ink-900);
    margin-top: 0.12rem;
}

.nv-footer {
    font-family: var(--font-inter);
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

[data-testid="stIconMaterial"],
[data-testid*="stExpanderIcon"],
.material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-feature-settings: 'liga' 1 !important;
    -webkit-font-feature-settings: 'liga' 1 !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
}

.katex, .katex * {
    font-feature-settings: normal !important;
}

.bk-value, .mc2-value, .ec-meta, .ms-val,
.fmc-bar-val, .fmc-cal-badge, .conf-chip, .dpc-kcal,
[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums !important;
    font-feature-settings: "tnum", "cv02", "cv03", "cv04", "cv11" !important;
}

/* Chặn dấu nháy con trỏ nhập chữ (caret |) và bôi đen nhầm trên các thẻ hiển thị */
.nv-brand, .section-bar, .dish-photo-card,
.bento-kpi-grid, .metric-grid-4, .energy-card,
.macro-stack, .callout-card, .food-menu-grid,
.nv-table-wrap, .cv-chip-row, .cv-swatch-row,
.cv-hu-grid, .zero-det-card, .nv-footer {
    user-select: none;
    -webkit-user-select: none;
    caret-color: transparent;
    cursor: default;
}

/* 2. CLEAN MINIMAL SHELL */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    pointer-events: none !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a {
    pointer-events: auto !important;
}
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--ink-900);
}

[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.25rem !important;
    max-width: 1220px !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 14px !important;
    border: 1px solid var(--border-light) !important;
    box-shadow: var(--shadow-subtle);
}

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border-light) !important;
    border-radius: 12px !important;
    box-shadow: none;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    font-size: 0.88rem;
    padding: 0.65rem 1rem !important;
}
[data-testid="stExpander"] summary:hover {
    background: #F8FAFC;
}

/* 3. COMPACT TOP BAR (BRAND + NAVIGATION + POPOVERS ON ONE ROW) */
.nv-brand {
    display: flex;
    align-items: center;
    min-height: 44px;
}
.nv-brand-title {
    font-size: 1.24rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    color: var(--ink-900) !important;
    margin: 0 !important;
    line-height: 1.2 !important;
    white-space: nowrap;
}

.nv-top-divider {
    height: 1px;
    background: var(--border-light);
    margin: 0.35rem 0 0.95rem 0;
}

/* 4. PILL SEGMENTED NAVIGATION (CLEAN TYPOGRAPHY, ZERO ICONS) */
.st-key-main_nav_bar [data-testid="stButtonGroup"] {
    background: transparent !important;
    padding: 0 !important;
    border: none !important;
    box-shadow: none !important;
}
.st-key-main_nav_bar [role="radiogroup"] {
    background: #FFFFFF !important;
    padding: 4px !important;
    border-radius: 11px !important;
    border: 1px solid var(--border-light) !important;
    box-shadow: var(--shadow-subtle) !important;
    gap: 4px !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"] {
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    color: var(--ink-500) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    min-height: 36px !important;
    padding: 0.36rem 0.72rem !important;
    white-space: nowrap !important;
    transition: background 140ms ease, color 140ms ease !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"] p {
    color: var(--ink-500) !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"]:hover {
    background: #F1F5F9 !important;
    color: var(--ink-900) !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"]:hover p {
    color: var(--ink-900) !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"][aria-checked="true"],
.st-key-main_nav_bar button[data-variant="segmented_control"][data-selected="true"] {
    background: var(--ink-900) !important;
    color: #FFFFFF !important;
    border: none !important;
    outline: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.st-key-main_nav_bar button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-main_nav_bar button[data-variant="segmented_control"][data-selected="true"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* View Mode, CV Studio & Verification Sub-Navigation Segmented Switchers */
.st-key-view_mode_seg [data-testid="stButtonGroup"],
.st-key-cv_stage_nav [data-testid="stButtonGroup"],
.st-key-cv_hist_space [data-testid="stButtonGroup"],
.st-key-verify_case_nav [data-testid="stButtonGroup"],
.st-key-cfg_clahe_mode [data-testid="stButtonGroup"],
.st-key-cfg_rot [data-testid="stButtonGroup"] {
    background: transparent !important;
    padding: 0 !important;
    border: none !important;
    box-shadow: none !important;
}
.st-key-view_mode_seg [role="radiogroup"],
.st-key-cv_stage_nav [role="radiogroup"],
.st-key-cv_hist_space [role="radiogroup"],
.st-key-verify_case_nav [role="radiogroup"],
.st-key-cfg_clahe_mode [role="radiogroup"],
.st-key-cfg_rot [role="radiogroup"] {
    background: #F1F5F9 !important;
    padding: 3px !important;
    border-radius: 9px !important;
    border: 1px solid #E2E8F0 !important;
    gap: 3px !important;
}
.st-key-view_mode_seg button[data-variant="segmented_control"],
.st-key-cv_stage_nav button[data-variant="segmented_control"],
.st-key-cv_hist_space button[data-variant="segmented_control"],
.st-key-verify_case_nav button[data-variant="segmented_control"],
.st-key-cfg_clahe_mode button[data-variant="segmented_control"],
.st-key-cfg_rot button[data-variant="segmented_control"] {
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    border-radius: 6px !important;
    color: var(--ink-500) !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
    min-height: 30px !important;
    padding: 0.24rem 0.54rem !important;
    white-space: nowrap !important;
}
.st-key-view_mode_seg button[data-variant="segmented_control"] p,
.st-key-cv_stage_nav button[data-variant="segmented_control"] p,
.st-key-cv_hist_space button[data-variant="segmented_control"] p,
.st-key-verify_case_nav button[data-variant="segmented_control"] p,
.st-key-cfg_clahe_mode button[data-variant="segmented_control"] p,
.st-key-cfg_rot button[data-variant="segmented_control"] p {
    color: var(--ink-500) !important;
    font-weight: 600 !important;
    font-size: 0.81rem !important;
}
.st-key-view_mode_seg button[data-variant="segmented_control"][aria-checked="true"],
.st-key-view_mode_seg button[data-variant="segmented_control"][data-selected="true"],
.st-key-cv_stage_nav button[data-variant="segmented_control"][aria-checked="true"],
.st-key-cv_stage_nav button[data-variant="segmented_control"][data-selected="true"],
.st-key-cv_hist_space button[data-variant="segmented_control"][aria-checked="true"],
.st-key-cv_hist_space button[data-variant="segmented_control"][data-selected="true"],
.st-key-verify_case_nav button[data-variant="segmented_control"][aria-checked="true"],
.st-key-verify_case_nav button[data-variant="segmented_control"][data-selected="true"],
.st-key-cfg_clahe_mode button[data-variant="segmented_control"][aria-checked="true"],
.st-key-cfg_clahe_mode button[data-variant="segmented_control"][data-selected="true"],
.st-key-cfg_rot button[data-variant="segmented_control"][aria-checked="true"],
.st-key-cfg_rot button[data-variant="segmented_control"][data-selected="true"] {
    background: #FFFFFF !important;
    color: var(--ink-900) !important;
    border: none !important;
    outline: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}
.st-key-view_mode_seg button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-view_mode_seg button[data-variant="segmented_control"][data-selected="true"] p,
.st-key-cv_stage_nav button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-cv_stage_nav button[data-variant="segmented_control"][data-selected="true"] p,
.st-key-cv_hist_space button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-cv_hist_space button[data-variant="segmented_control"][data-selected="true"] p,
.st-key-verify_case_nav button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-verify_case_nav button[data-variant="segmented_control"][data-selected="true"] p,
.st-key-cfg_clahe_mode button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-cfg_clahe_mode button[data-variant="segmented_control"][data-selected="true"] p,
.st-key-cfg_rot button[data-variant="segmented_control"][aria-checked="true"] p,
.st-key-cfg_rot button[data-variant="segmented_control"][data-selected="true"] p {
    color: var(--ink-900) !important;
    font-weight: 600 !important;
}

/* Quick Sample Pills & Verification Defect Pills */
.st-key-quick_sample_pills button[aria-checked="true"],
.st-key-quick_sample_pills button[data-selected="true"],
.st-key-cv_sample_pills button[aria-checked="true"],
.st-key-cv_sample_pills button[data-selected="true"],
.st-key-verify_defect_nav button[aria-checked="true"],
.st-key-verify_defect_nav button[data-selected="true"] {
    background: var(--ink-900) !important;
    border-color: var(--ink-900) !important;
    color: #FFFFFF !important;
}
.st-key-quick_sample_pills button[aria-checked="true"] p,
.st-key-quick_sample_pills button[data-selected="true"] p,
.st-key-cv_sample_pills button[aria-checked="true"] p,
.st-key-cv_sample_pills button[data-selected="true"] p,
.st-key-verify_defect_nav button[aria-checked="true"] p,
.st-key-verify_defect_nav button[data-selected="true"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Popover Trigger Buttons */
[data-testid="stPopover"] > div > button {
    background: #FFFFFF !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: var(--ink-900) !important;
    box-shadow: var(--shadow-subtle) !important;
    transition: border-color 140ms ease, background 140ms ease !important;
}
[data-testid="stPopover"] > div > button:hover {
    border-color: var(--border-strong) !important;
    background: #F8FAFC !important;
}

/* 5. UPLOAD ZONE & SAMPLE PHOTO CARDS */
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 12px !important;
    padding: 0.68rem 1.1rem !important;
    min-height: 54px !important;
    box-shadow: var(--shadow-subtle);
    transition: border-color 150ms ease, background 150ms ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--ink-700) !important;
    background: #F8FAFC !important;
}

.section-bar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.8rem 0 0.6rem 0;
}
.sb-heading {
    font-size: 0.96rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink-900);
}
.sb-note {
    font-size: 0.81rem;
    color: var(--ink-500);
    font-weight: 500;
}

.dish-photo-card {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(15, 23, 42, 0.08);
    margin-bottom: 0.4rem;
    background-color: #0F172A;
}
.dish-photo-card img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 220ms ease;
}
.dish-photo-card:hover img {
    transform: scale(1.025);
}
.dpc-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.0) 40%, rgba(15, 23, 42, 0.84) 100%);
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 0.4rem;
    padding: 0.65rem 0.78rem;
}
.dpc-name {
    font-size: 0.92rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.01em;
    line-height: 1.2;
}
.dpc-kcal {
    font-size: 0.75rem;
    font-weight: 600;
    color: #E2E8F0;
    background-color: rgba(15, 23, 42, 0.72);
    padding: 0.12rem 0.46rem;
    border-radius: 6px;
    white-space: nowrap;
}

div[class*="st-key-sample_card_"] button {
    background: #FFFFFF !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    color: var(--ink-900) !important;
    padding: 0.36rem 0.7rem !important;
    box-shadow: none !important;
    transition: background 140ms ease, color 140ms ease, border-color 140ms ease !important;
}
div[class*="st-key-sample_card_"] button p {
    color: var(--ink-900) !important;
    font-weight: 600 !important;
}
div[class*="st-key-sample_card_"] button:hover {
    background: var(--ink-900) !important;
    border-color: var(--ink-900) !important;
    color: #FFFFFF !important;
}
div[class*="st-key-sample_card_"] button:hover p {
    color: #FFFFFF !important;
}

/* 6. TYPOGRAPHY-FIRST KPI BLOCKS (NO DECORATIVE ICONS OR MARKETING PILLS) */
.bento-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.15rem 0 0.9rem 0;
}
.bento-kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 13px;
    padding: 0.95rem 1.15rem;
    box-shadow: var(--shadow-subtle);
}
.bk-label {
    font-size: 0.79rem;
    font-weight: 500;
    color: var(--ink-500);
    margin-bottom: 0.3rem;
}
.bk-value {
    font-size: 1.54rem;
    font-weight: 700;
    letter-spacing: -0.028em;
    color: var(--ink-900);
    line-height: 1.18;
}
.bk-sub {
    margin-top: 0.28rem;
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--ink-500);
}

.metric-grid-4 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.7rem;
    margin-bottom: 0.7rem;
}
.metric-card-v2 {
    background: #FFFFFF;
    border-radius: 13px;
    padding: 0.9rem 1.05rem;
    border: 1px solid var(--border-light);
    box-shadow: var(--shadow-subtle);
}
.mc2-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ink-500);
    margin-bottom: 0.24rem;
}
.mc2-value {
    font-size: 1.44rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink-900);
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.c-dish .mc2-value { font-size: 1.25rem; }
.c-kcal .mc2-value { color: var(--calo-text); }

.mc2-sub {
    font-size: 0.79rem;
    color: var(--ink-500);
    font-weight: 500;
    margin-top: 0.22rem;
    display: flex;
    align-items: center;
    gap: 0.35rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.conf-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.08rem 0.42rem;
    border-radius: 6px;
    background: #F1F5F9;
    color: var(--ink-700);
    font-size: 0.75rem;
    font-weight: 600;
    flex-shrink: 0;
}

/* 7. ENERGY PROGRESS & MACRO BREAKDOWN */
.energy-card {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 13px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.7rem;
    box-shadow: var(--shadow-subtle);
}
.ec-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.ec-title {
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--ink-900);
}
.ec-meta {
    font-size: 0.81rem;
    font-weight: 600;
    color: var(--ink-700);
    white-space: nowrap;
}
.ec-track {
    position: relative;
    height: 8px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}
.ec-fill {
    height: 100%;
    border-radius: 999px;
}

.macro-stack {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 0.82rem;
    padding: 0.3rem 0.1rem;
}
.ms-row-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.3rem;
}
.ms-name {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--ink-700);
    white-space: nowrap;
}
.ms-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.ms-val {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--ink-900);
    white-space: nowrap;
}
.ms-pct {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ink-500);
    margin-left: 0.24rem;
}
.ms-bar-bg {
    height: 6px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}
.ms-bar-fg {
    height: 100%;
    border-radius: 999px;
}

.zero-det-card {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 13px;
    padding: 1.05rem 1.2rem;
    box-shadow: var(--shadow-subtle);
}
.zdc-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--ink-900);
    margin-bottom: 0.3rem;
}
.zdc-body {
    font-size: 0.85rem;
    color: var(--ink-700);
    line-height: 1.52;
}

/* 8. VIEW 2 CALLOUTS, TABLE & MENU CARDS (ICON-FREE) */
.callout-card {
    border-radius: 11px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.5rem;
    border: 1px solid var(--border-light);
    background: #FFFFFF;
}
.callout-card.good    { background: #F0FDF4; border-color: #BBF7D0; }
.callout-card.warning { background: #FFF7ED; border-color: #FED7AA; }
.callout-card.tip     { background: #F8FAFC; border-color: var(--border-light); }
.callout-card.info    { background: #F8FAFC; border-color: var(--border-light); }

.callout-body {
    font-size: 0.85rem;
    color: var(--ink-900);
    line-height: 1.48;
}
.callout-body strong, .callout-body b {
    color: var(--ink-900);
    font-weight: 600;
}

.nv-table-wrap {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 13px;
    padding: 0.5rem 0.6rem;
    overflow-x: auto;
    box-shadow: var(--shadow-subtle);
    margin-top: 0.55rem;
}
.nv-table {
    display: table !important;
    width: 100% !important;
    border-collapse: collapse !important;
    border: none !important;
    margin: 0 !important;
    font-size: 0.84rem;
}
.nv-table thead { display: table-header-group !important; }
.nv-table tbody { display: table-row-group !important; }
.nv-table tr    { display: table-row !important; border: none !important; background: transparent !important; }
.nv-table th {
    display: table-cell !important;
    vertical-align: middle !important;
    background: #F8FAFC !important;
    color: var(--ink-500) !important;
    font-weight: 600 !important;
    font-size: 0.77rem !important;
    text-align: left !important;
    padding: 0.6rem 0.8rem !important;
    border: none !important;
    border-bottom: 1px solid var(--border-light) !important;
    white-space: nowrap;
}
.nv-table th:first-child { border-top-left-radius: 8px; }
.nv-table th:last-child  { border-top-right-radius: 8px; }
.nv-table td {
    display: table-cell !important;
    vertical-align: middle !important;
    padding: 0.64rem 0.8rem !important;
    color: var(--ink-900);
    border: none !important;
    border-bottom: 1px solid #F1F5F9 !important;
    font-variant-numeric: tabular-nums;
}
.nv-table tr:last-child td {
    border-bottom: none !important;
}
.nv-status-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.52rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
}
.nv-status-pill.ok   { background: #ECFDF5; color: var(--emerald-700); }
.nv-status-pill.high { background: #FFF7ED; color: var(--coral-700); }
.nv-status-pill.low  { background: #EFF6FF; color: var(--pro-text); }

.food-menu-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
    gap: 0.72rem;
    margin-top: 0.4rem;
}
.food-menu-card {
    background: #FFFFFF;
    border-radius: 13px;
    padding: 0.92rem 1.05rem;
    border: 1px solid var(--border-light);
    box-shadow: var(--shadow-subtle);
    transition: border-color 150ms ease;
}
.food-menu-card:hover {
    border-color: var(--border-strong);
}
.fmc-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.5rem;
    margin-bottom: 0.48rem;
}
.fmc-name {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--ink-900);
}
.fmc-sub {
    font-size: 0.78rem;
    color: var(--ink-500);
}
.fmc-cal-badge {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    color: var(--ink-900);
    font-weight: 600;
    font-size: 0.77rem;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    white-space: nowrap;
}
.fmc-bars {
    display: flex;
    flex-direction: column;
    gap: 0.34rem;
}
.fmc-bar-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.77rem;
}
.fmc-bar-lbl {
    width: 66px;
    font-weight: 500;
    color: var(--ink-500);
}
.fmc-bar-track {
    flex: 1;
    height: 5px;
    background: #F1F5F9;
    border-radius: 999px;
    overflow: hidden;
}
.fmc-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.fmc-bar-val {
    width: 42px;
    text-align: right;
    font-weight: 600;
    color: var(--ink-900);
    font-size: 0.77rem;
}

/* 9. CV STUDIO SWATCHES, CHIPS & HU MOMENTS */
.cv-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.35rem 0 0.7rem 0;
}
.cv-chip {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    border-radius: 6px;
    padding: 0.22rem 0.58rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--ink-700);
    font-variant-numeric: tabular-nums;
}
.cv-swatch-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.85rem;
}
.cv-swatch-card {
    background: #FFFFFF;
    border: 1px solid var(--border-light);
    border-radius: 9px;
    padding: 0.45rem;
    text-align: center;
}
.cv-swatch-box {
    width: 100%;
    height: 30px;
    border-radius: 6px;
    border: 1px solid rgba(15, 23, 42, 0.10);
    margin-bottom: 0.3rem;
}
.cv-swatch-hex {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--ink-900);
    font-variant-numeric: tabular-nums;
}
.cv-swatch-pct {
    font-size: 0.74rem;
    color: var(--ink-500);
    font-variant-numeric: tabular-nums;
}
.cv-hu-grid {
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    gap: 0.4rem;
    margin-top: 0.55rem;
}
.cv-hu-cell {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    border-radius: 8px;
    padding: 0.45rem 0.35rem;
    text-align: center;
    font-variant-numeric: tabular-nums;
}
.cv-hu-lbl {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--ink-500);
}
.cv-hu-val {
    font-size: 0.83rem;
    font-weight: 700;
    color: var(--ink-900);
    margin-top: 0.12rem;
}

.nv-footer {
    text-align: center;
    padding: 1.1rem 0 0.3rem;
    color: var(--ink-500);
    font-size: 0.80rem;
    border-top: 1px solid var(--border-light);
    margin-top: 1.6rem;
}
footer { visibility: hidden; }

@media (max-width: 960px) {
    .bento-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media (max-width: 768px) {
    .bento-kpi-grid,
    .metric-grid-4 {
        grid-template-columns: 1fr;
    }
    .mc2-value, .mc2-sub {
        white-space: normal;
    }
}
@media (prefers-reduced-motion: reduce) {
    .dish-photo-card:hover img {
        transform: none !important;
    }
}
</style>
"""
