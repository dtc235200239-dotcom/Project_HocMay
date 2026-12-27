"""Thành phần giao diện dùng chung cho web Cảnh báo người đi bộ."""
import html
import re
import streamlit as st

PALETTE = {
    "primary": "#0F172A",
    "sidebar": "#111827",
    "accent": "#0D9488",
    "accent_hover": "#0F766E",
    "bg": "#F1F5F9",
    "card": "#FFFFFF",
    "text": "#0F172A",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "high": "#DC2626",
    "medium": "#D97706",
    "low": "#16A34A",
}

# Icon dạng outline đồng bộ phong cách Lucide (stroke-width 1.85)
ICONS = {
    "shield_walk": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<circle cx="12" cy="8.5" r="1.4"/>'
        '<path d="M10.2 16.5l1.3-3.6 2 1.6v2"/>'
        '<path d="M9.5 12.6l1.7-1.6 2.1.8 1.4 1.3"/>'
        '</svg>'
    ),
    "alert": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
        '</svg>'
    ),
    "video": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"/>'
        '<rect x="2" y="6" width="14" height="12" rx="2"/>'
        '</svg>'
    ),
    "scan": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<circle cx="12" cy="9" r="2"/><path d="M9 17a3 3 0 0 1 6 0"/>'
        '</svg>'
    ),
    "route": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/>'
        '<circle cx="18" cy="5" r="3"/>'
        '</svg>'
    ),
    "cpu": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
        '</svg>'
    ),
    "shield_check": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
        '</svg>'
    ),
    "users": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
        '<circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
        '</svg>'
    ),
    "arrow_up_right": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M7 7h10v10"/><path d="M7 17 17 7"/>'
        '</svg>'
    ),
    "flame": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
        '<line x1="12" y1="16" x2="12.01" y2="16"/>'
        '</svg>'
    ),
    "clock": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'
        '</svg>'
    ),
    "check_circle": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>'
        '</svg>'
    ),
    "arrow_right": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>'
        '</svg>'
    ),
}

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
  font-family: 'Be Vietnam Pro', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

.block-container {
  max-width: 1400px;
  padding-top: 1.15rem !important;
  padding-bottom: 2.5rem !important;
}
footer { visibility: hidden; }

/* ====== SIDEBAR NAVY #111827 (260-280px) ====== */
[data-testid="stSidebar"] {
  background-color: #111827 !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 0.75rem;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] label {
  color: #E2E8F0 !important;
}

.ai-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 6px 2px 14px;
  border-bottom: 1px solid #1F2937;
  margin-bottom: 14px;
}
.ai-brand-logo {
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: rgba(13, 148, 136, 0.16);
  border: 1px solid rgba(13, 148, 136, 0.45);
  color: #2DD4BF;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.ai-brand-logo svg { width: 22px; height: 22px; }
.ai-brand-title {
  font-size: 17px;
  font-weight: 700;
  color: #F8FAFC;
  line-height: 1.2;
  letter-spacing: -0.01em;
}
.ai-brand-sub {
  font-size: 12.5px;
  color: #94A3B8;
  margin-top: 2px;
  line-height: 1.3;
}

.ai-sb-label {
  font-size: 11.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #64748B;
  margin: 14px 0 6px;
}

/* Nút menu dọc trong Sidebar: active nổi bật với nền teal nhạt + viền trái #0D9488 */
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  justify-content: flex-start !important;
  text-align: left !important;
  border-radius: 10px !important;
  padding: 0.6rem 0.9rem !important;
  font-size: 15px !important;
  font-weight: 500 !important;
  transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background-color: rgba(13, 148, 136, 0.16) !important;
  color: #5EEAD4 !important;
  border: 1px solid rgba(13, 148, 136, 0.25) !important;
  border-left: 3px solid #0D9488 !important;
  font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  background-color: transparent !important;
  color: #CBD5E1 !important;
  border: 1px solid transparent !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
  background-color: rgba(255, 255, 255, 0.06) !important;
  color: #F8FAFC !important;
}

.ai-sb-box {
  background: #1E293B;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 10px 12px;
}
.ai-kv {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 6px 0;
  font-size: 14px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
}
.ai-kv:last-child { border-bottom: none; padding-bottom: 0; }
.ai-kv-k { color: #94A3B8; }
.ai-kv-v {
  color: #F8FAFC;
  font-weight: 600;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.ai-kv-v.accent { color: #2DD4BF; }
.ai-kv-v.high { color: #FCA5A5; }
.ai-kv-v.med { color: #FCD34D; }

.ai-sb-status {
  margin-top: 12px;
  padding: 10px 12px;
  background: #0F172A;
  border: 1px solid #1E293B;
  border-radius: 12px;
  font-size: 13px;
  color: #94A3B8;
}
.ai-sb-status-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 3px 0;
}
.ai-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #E2E8F0;
  font-weight: 500;
}
.ai-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.ai-dot.ok { background: #16A34A; }
.ai-dot.warn { background: #D97706; }

/* ====== HEADER HIỆN ĐẠI, GỌN GÀNG ====== */
.ai-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px 18px;
  margin-bottom: 10px;
}
.ai-header-title {
  font-size: 28px;
  font-weight: 700;
  color: #0F172A;
  letter-spacing: -0.02em;
  line-height: 1.25;
  margin: 0;
}
.ai-header-sub {
  font-size: 15px;
  color: #64748B;
  margin: 4px 0 0;
  line-height: 1.45;
}
.ai-tech-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  padding-top: 2px;
}
.ai-tech-badge {
  font-size: 12.5px;
  font-weight: 600;
  color: #0F172A;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 999px;
  padding: 4px 10px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.ai-tech-badge.accent {
  background: #F0FDFA;
  border-color: #99F6E4;
  color: #0F766E;
}

.ai-safety {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 9px 14px;
  background: #FEFCE8;
  border: 1px solid #FDE68A;
  border-left: 4px solid #D97706;
  border-radius: 12px;
  font-size: 14.5px;
  color: #854D0E;
  margin-bottom: 16px;
}
.ai-safety-icon {
  color: #D97706;
  width: 18px;
  height: 18px;
  flex-shrink: 0;
  display: flex;
}
.ai-safety-icon svg { width: 18px; height: 18px; }

/* ====== CARD CHUNG & HIỆU ỨNG HOVER ====== */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
  transition: box-shadow 0.18s ease, border-color 0.18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
  border-color: #CBD5E1 !important;
}
/* Giữ sidebar box không dính style card nền trắng */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: transparent;
  border-color: #334155 !important;
  box-shadow: none;
}

.ai-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding-bottom: 10px;
  margin-bottom: 12px;
  border-bottom: 1px solid #E2E8F0;
}
.ai-card-title-wrap {
  display: flex;
  align-items: center;
  gap: 9px;
}
.ai-card-icon {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: #F0FDFA;
  border: 1px solid #CCFBF1;
  color: #0D9488;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.ai-card-icon svg { width: 17px; height: 17px; }
.ai-card-title {
  font-size: 17px;
  font-weight: 700;
  color: #0F172A;
  line-height: 1.25;
}
.ai-card-cap {
  font-size: 13.5px;
  color: #64748B;
  margin-top: 1px;
}
.ai-card-tag {
  font-size: 12.5px;
  font-weight: 600;
  color: #475569;
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 999px;
  padding: 3px 10px;
  white-space: nowrap;
}

/* ====== UPLOAD ZONE ====== */
[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed #CBD5E1 !important;
  background: #F8FAFC !important;
  border-radius: 12px !important;
  padding: 16px !important;
  transition: border-color 0.18s ease, background-color 0.18s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: #0D9488 !important;
  background: #F0FDFA !important;
}

.ai-file-meta {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 12px 14px;
  margin-bottom: 10px;
}
.ai-file-name {
  font-size: 15px;
  font-weight: 700;
  color: #0F172A;
  word-break: break-word;
  margin-bottom: 8px;
}
.ai-file-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.ai-file-stat {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 9px;
  padding: 7px 10px;
}
.ai-file-stat-k { font-size: 12px; color: #64748B; }
.ai-file-stat-v { font-size: 15px; font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }

/* ====== AI PROCESSING PIPELINE 4 BƯỚC ====== */
.ai-pipe-wrap {
  margin-top: 14px;
}
.ai-pipe-heading {
  font-size: 14px;
  font-weight: 700;
  color: #475569;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin: 0 0 10px 2px;
}
.ai-pipeline {
  display: grid;
  grid-template-columns: 1fr 24px 1fr 24px 1fr 24px 1fr;
  align-items: stretch;
  gap: 6px;
}
.ai-step {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 14px 15px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.ai-step:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
  border-color: #99F6E4;
}
.ai-step-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
}
.ai-step-num {
  font-size: 12.5px;
  font-weight: 700;
  color: #0D9488;
  background: #F0FDFA;
  border: 1px solid #CCFBF1;
  border-radius: 999px;
  padding: 2px 9px;
  font-variant-numeric: tabular-nums;
}
.ai-step-icon {
  color: #0F172A;
  width: 20px;
  height: 20px;
  display: flex;
}
.ai-step-icon svg { width: 20px; height: 20px; }
.ai-step-title {
  font-size: 15.5px;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 3px;
}
.ai-step-tech {
  font-size: 13.5px;
  font-weight: 600;
  color: #0D9488;
  margin-bottom: 6px;
}
.ai-step-desc {
  font-size: 13.5px;
  color: #64748B;
  line-height: 1.45;
}
.ai-pipe-arrow {
  display: flex;
  align-items: center;
  justify-content: center;
  color: #94A3B8;
}
.ai-pipe-arrow svg { width: 18px; height: 18px; }

/* ====== KPI CARDS (5 CARD DỮ LIỆU THẬT) ====== */
.ai-kpi-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
.ai-kpi-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-top: 3px solid var(--kpi-tone, #0D9488);
  border-radius: 14px;
  padding: 13px 15px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
}
.ai-kpi-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
}
.ai-kpi-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.ai-kpi-label {
  font-size: 14px;
  font-weight: 600;
  color: #64748B;
}
.ai-kpi-ico {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: var(--kpi-bg, #F0FDFA);
  color: var(--kpi-tone, #0D9488);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.ai-kpi-ico svg { width: 16px; height: 16px; }
.ai-kpi-val {
  font-size: 32px;
  font-weight: 700;
  color: #0F172A;
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
}
.ai-kpi-sub {
  font-size: 12.5px;
  color: #64748B;
  margin-top: 4px;
}

/* ====== BADGE & DANH SÁCH CẢNH BÁO ====== */
.risk-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 700;
  white-space: nowrap;
}
.risk-pill.high { background: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }
.risk-pill.med  { background: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; }
.risk-pill.low  { background: #DCFCE7; color: #15803D; border: 1px solid #BBF7D0; }

.alert-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 10px;
}
.alert-item {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-left: 3px solid #64748B;
  border-radius: 10px;
  padding: 9px 11px;
  transition: background-color 0.15s ease;
}
.alert-item:hover { background: #F1F5F9; }
.alert-item.high { border-left-color: #DC2626; background: #FEF2F2; }
.alert-item.med  { border-left-color: #D97706; background: #FFFBEB; }
.alert-item-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
}
.alert-item-id { font-size: 14.5px; font-weight: 700; color: #0F172A; }
.alert-item-meta {
  font-size: 13.5px;
  color: #475569;
  font-variant-numeric: tabular-nums;
}

.risk-bar-track {
  display: flex;
  height: 10px;
  width: 100%;
  background: #E2E8F0;
  border-radius: 999px;
  overflow: hidden;
  gap: 1px;
  margin: 8px 0;
}
.risk-bar-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  font-size: 13px;
  color: #475569;
  font-variant-numeric: tabular-nums;
}

.ai-chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
}
.ai-chip {
  font-size: 13px;
  color: #475569;
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 999px;
  padding: 3px 10px;
  font-variant-numeric: tabular-nums;
}

/* ====== MODEL COMPARISON CARDS ====== */
.ai-model-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 16px 18px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  height: 100%;
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.ai-model-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.07);
}
.ai-model-card.best {
  border-color: #0D9488;
  border-top: 3px solid #0D9488;
  background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 36%);
}
.ai-model-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  margin-bottom: 6px;
}
.ai-model-name {
  font-size: 18px;
  font-weight: 700;
  color: #0F172A;
}
.ai-model-role {
  font-size: 13.5px;
  color: #64748B;
  margin-bottom: 12px;
  line-height: 1.4;
  min-height: 36px;
}
.ai-best-tag {
  font-size: 12px;
  font-weight: 700;
  color: #0F766E;
  background: #CCFBF1;
  border: 1px solid #99F6E4;
  border-radius: 999px;
  padding: 3px 9px;
  white-space: nowrap;
}
.ai-role-tag {
  font-size: 12px;
  font-weight: 600;
  color: #475569;
  background: #F1F5F9;
  border: 1px solid #E2E8F0;
  border-radius: 999px;
  padding: 3px 9px;
  white-space: nowrap;
}
.ai-metric-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 6px 0;
  border-bottom: 1px dashed #E2E8F0;
  font-size: 14.5px;
}
.ai-metric-row:last-child { border-bottom: none; padding-bottom: 0; }
.ai-metric-k { color: #64748B; }
.ai-metric-v {
  font-weight: 700;
  color: #0F172A;
  font-variant-numeric: tabular-nums;
}
.ai-metric-std { font-size: 12.5px; font-weight: 500; color: #64748B; margin-left: 3px; }

/* ====== RESPONSIVE 1366x768 / TABLET / MOBILE ====== */
@media (max-width: 1100px) {
  .ai-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .ai-pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .ai-pipe-arrow { display: none; }
}
@media (max-width: 680px) {
  .ai-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ai-pipeline { grid-template-columns: 1fr; }
  .ai-header-title { font-size: 22px; }
  .ai-kpi-val { font-size: 26px; }
}

/* ==========================================
   PREMIUM DASHBOARD UI - VERSION 2.0
   ========================================== */

:root {
    --ui-primary: #0D9488;
    --ui-primary-dark: #0F766E;
    --ui-navy: #0F172A;
    --ui-bg: #F1F5F9;
    --ui-card: #FFFFFF;
    --ui-border: #E2E8F0;
    --ui-text: #0F172A;
    --ui-muted: #64748B;
}

/* ===== MAIN LAYOUT ===== */

.stApp {
    background: #F1F5F9 !important;
}

[data-testid="stMainBlockContainer"],
section.main .block-container {
    max-width: 1600px !important;
    padding: 3.8rem 2rem 2rem !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stMain"] {
    container-type: inline-size;
}

/* ===== SIDEBAR ===== */

[data-testid="stSidebar"] {
    background: #0F172A !important;
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebarContent"] {
    padding: 12px 8px !important;
}

.ai-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 0 20px;
    border-bottom: 1px solid #334155;
}

.ai-brand-logo {
    width: 44px !important;
    height: 44px !important;
    flex-shrink: 0;
    background: #134E4A !important;
    color: #5EEAD4 !important;
    border: 1px solid #0D9488;
    border-radius: 12px !important;
}

.ai-brand-title {
    color: #F8FAFC !important;
    font-size: 17px !important;
    font-weight: 750 !important;
}

.ai-brand-sub {
    color: #94A3B8 !important;
    font-size: 12px !important;
    line-height: 1.5;
}

.ai-sb-label {
    color: #94A3B8 !important;
    font-size: 11px !important;
    letter-spacing: 1.2px;
    font-weight: 700;
    margin: 16px 0 8px !important;
}

.ai-sb-box {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 10px 12px !important;
}

.ai-kv {
    padding: 9px 0 !important;
}

.ai-sb-status {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
}

/* ===== PREMIUM HEADER ===== */

.ai-header {
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-start !important;
    justify-content: flex-start !important;
    gap: 12px !important;
    background: linear-gradient(
        120deg,
        #0F172A 0%,
        #134E4A 100%
    ) !important;
    padding: 24px 28px !important;
    border: 1px solid #1E4D50;
    border-radius: 16px !important;
    margin: 0 0 14px !important;
    overflow: visible !important;
    box-sizing: border-box;
}

.ai-header > div {
    min-width: 0;
    max-width: 100%;
}

.ai-header-eyebrow {
    color: #5EEAD4 !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.ai-header-title {
    color: #FFFFFF !important;
    font-size: clamp(23px, 2.2vw, 32px) !important;
    font-weight: 800 !important;
    line-height: 1.35 !important;
    letter-spacing: -0.7px;
    padding: 0 !important;
    margin: 0 !important;
    overflow-wrap: anywhere;
}

.ai-header-sub {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    margin: 8px 0 0 !important;
}

.ai-tech-group {
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 8px !important;
    width: 100%;
    height: auto !important;
    padding: 0 !important;
    overflow: visible !important;
    position: static !important;
}

.ai-tech-badge {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    position: static !important;
    height: auto !important;
    min-height: 28px;
    line-height: 1.4 !important;
    padding: 5px 12px !important;
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.16) !important;
    color: #E2E8F0 !important;
    border-radius: 7px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    white-space: nowrap;
    box-shadow: none !important;
}

.ai-tech-badge.accent {
    background: #115E59 !important;
    border-color: #14B8A6 !important;
    color: #CCFBF1 !important;
}

/* ===== SAFETY NOTICE ===== */

.ai-safety {
    display: block !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 4px 0 12px !important;
    color: #475569 !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    line-height: 1.5 !important;
}

.ai-safety-icon {
    display: none !important;
}

/* ===== CONTENT CARDS ===== */

[data-testid="stMain"]
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"]
[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: #FFFFFF !important;
    border-radius: 14px !important;
}

[data-testid="stMain"]
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #E2E8F0 !important;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
}

.ai-card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding-bottom: 12px !important;
    margin-bottom: 14px !important;
}

.ai-card-title-wrap {
    min-width: 0;
    flex: 1 1 240px;
}

.ai-card-icon {
    width: 38px !important;
    height: 38px !important;
    border-radius: 10px !important;
    background: #F0FDFA !important;
    color: #0D9488 !important;
}

.ai-card-title {
    font-size: 18px !important;
    font-weight: 750 !important;
    color: #0F172A !important;
}

.ai-card-cap {
    font-size: 13px !important;
    color: #64748B !important;
    line-height: 1.6;
}

/* ===== VIDEO UPLOAD ===== */

[data-testid="stFileUploaderDropzone"] {
    min-height: 110px !important;
    padding: 20px !important;
    background: #F0FDFA !important;
    border: 2px dashed #99D5CE !important;
    border-radius: 12px !important;
    transition: background 0.2s, border-color 0.2s;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: #CCFBF1 !important;
    border-color: #0D9488 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #FFFFFF !important;
    color: #0F766E !important;
    border: 1px solid #99D5CE !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

/* ===== BUTTONS ===== */

[data-testid="stMain"] .stButton button,
[data-testid="stMain"] .stDownloadButton button {
    min-height: 42px !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    transition: background 0.2s, border-color 0.2s;
}

[data-testid="stMain"]
button[kind="primary"]:not(:disabled) {
    background: #0D9488 !important;
    color: #FFFFFF !important;
    border: 1px solid #0D9488 !important;
    box-shadow: 0 3px 10px rgba(13,148,136,0.15);
}

[data-testid="stMain"]
button[kind="primary"]:hover:not(:disabled) {
    background: #0F766E !important;
    border-color: #0F766E !important;
}

[data-testid="stMain"]
.stButton button:disabled {
    background: #E2E8F0 !important;
    color: #64748B !important;
    box-shadow: none !important;
}

button:focus-visible {
    outline: 2px solid #0D9488 !important;
    outline-offset: 3px;
}

/* ===== AI PIPELINE ===== */

.ai-pipe-wrap {
    margin-top: 12px !important;
}

.ai-pipe-heading {
    font-size: 12px !important;
    font-weight: 750 !important;
    letter-spacing: 1.2px !important;
    color: #475569 !important;
    margin-bottom: 14px !important;
}

.ai-pipeline {
    display: grid !important;
    grid-template-columns:
        minmax(0,1fr) 18px
        minmax(0,1fr) 18px
        minmax(0,1fr) 18px
        minmax(0,1fr);
    align-items: stretch !important;
    gap: 8px !important;
}

.ai-step {
    min-width: 0;
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 2px 8px rgba(15,23,42,0.04);
}

.ai-step:hover {
    transform: none !important;
    border-color: #99D5CE !important;
    box-shadow: 0 5px 16px rgba(15,23,42,0.06);
}

.ai-step-top {
    margin-bottom: 14px !important;
}

.ai-step-num {
    color: #0F766E !important;
    background: #CCFBF1 !important;
    border: none !important;
    border-radius: 7px !important;
    padding: 5px 9px !important;
    font-size: 12px !important;
}

.ai-step-icon {
    color: #0D9488 !important;
    width: 22px !important;
    height: 22px !important;
}

.ai-step-title {
    font-size: 15px !important;
    font-weight: 750 !important;
    color: #0F172A !important;
    line-height: 1.5;
}

.ai-step-tech {
    color: #0F766E !important;
    font-size: 13px !important;
    font-weight: 650 !important;
    margin: 6px 0 !important;
}

.ai-step-desc {
    color: #64748B !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
    overflow-wrap: anywhere;
}

.ai-pipe-arrow {
    color: #94A3B8 !important;
}

/* ===== KPI CARDS ===== */

.ai-kpi-grid {
    display: grid !important;
    grid-template-columns: repeat(5,minmax(0,1fr));
    align-items: stretch;
    gap: 12px !important;
}

.ai-kpi-card {
    min-width: 0;
    min-height: 115px;
    background: #FFFFFF !important;
    border-radius: 13px !important;
    border: 1px solid #E2E8F0 !important;
    border-top: 3px solid var(--kpi-tone,#0D9488) !important;
    padding: 16px !important;
    box-shadow: 0 3px 10px rgba(15,23,42,0.04);
}

.ai-kpi-card:hover {
    transform: none !important;
}

.ai-kpi-top {
    align-items: flex-start !important;
}

.ai-kpi-label {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #475569 !important;
}

.ai-kpi-ico {
    width: 34px !important;
    height: 34px !important;
    border-radius: 9px !important;
}

.ai-kpi-val {
    font-size: 34px !important;
    font-weight: 800 !important;
    color: var(--kpi-tone,#0F172A) !important;
    letter-spacing: -1px;
    overflow-wrap: anywhere;
}

.ai-kpi-sub {
    color: #64748B !important;
    font-size: 12px !important;
    line-height: 1.5;
}

/* ===== MODEL COMPARISON ===== */

.ai-model-card {
    min-width: 0;
    height: auto !important;
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-top: 3px solid #94A3B8 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 3px 12px rgba(15,23,42,0.04);
}

.ai-model-card.best {
    border-color: #99D5CE !important;
    border-top: 3px solid #0D9488 !important;
    background: linear-gradient(
        180deg,#F0FDFA 0%,#FFFFFF 45%
    ) !important;
}

.ai-model-card:hover {
    transform: none !important;
}

.ai-model-top {
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-start !important;
    gap: 8px !important;
    margin-bottom: 12px !important;
}

.ai-model-name {
    color: #0F172A !important;
    font-size: 19px !important;
    font-weight: 750 !important;
    line-height: 1.4;
    overflow-wrap: anywhere;
}

.ai-model-role {
    font-size: 13px !important;
    line-height: 1.65 !important;
    color: #64748B !important;
    min-height: 85px;
}

.ai-best-tag {
    background: #CCFBF1 !important;
    color: #0F766E !important;
    border: 1px solid #99F6E4 !important;
    padding: 5px 10px !important;
    border-radius: 7px !important;
    font-size: 11px !important;
    white-space: normal !important;
}

.ai-role-tag {
    background: #F1F5F9 !important;
    color: #475569 !important;
    padding: 5px 10px !important;
    border-radius: 7px !important;
    font-size: 11px !important;
    white-space: normal !important;
}

.ai-metric-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 11px 0 !important;
    border-bottom: 1px solid #E2E8F0 !important;
}

.ai-metric-row:last-child {
    border-bottom: none !important;
}

.ai-metric-k {
    color: #64748B !important;
    font-size: 13px !important;
}

.ai-metric-v {
    font-size: 16px !important;
    font-weight: 750 !important;
    color: #0F172A !important;
    font-variant-numeric: tabular-nums;
}

.ai-metric-std {
    color: #64748B !important;
    font-size: 11px !important;
    font-weight: 500 !important;
}

/* ===== VIDEO AND TABLE ===== */

[data-testid="stVideo"] {
    background: #0F172A;
    border-radius: 12px !important;
    overflow: hidden;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px !important;
    overflow: hidden;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: #475569 !important;
    opacity: 1 !important;
    font-size: 13px !important;
    line-height: 1.6;
}

/* ===== RESPONSIVE CONTENT ===== */

@container (max-width: 1050px) {
    .ai-pipeline {
        grid-template-columns: repeat(2,minmax(0,1fr));
        gap: 12px !important;
    }

    .ai-pipe-arrow {
        display: none !important;
    }

    .ai-kpi-grid {
        grid-template-columns: repeat(3,minmax(0,1fr));
    }

    .ai-model-role {
        min-height: 0;
    }
}

@container (max-width: 600px) {
    .ai-pipeline {
        grid-template-columns: 1fr;
    }

    .ai-kpi-grid {
        grid-template-columns: repeat(2,minmax(0,1fr));
    }

    .ai-header {
        padding: 20px !important;
    }

    .ai-header-title {
        font-size: 23px !important;
    }

    .ai-kpi-val {
        font-size: 27px !important;
    }
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding: 3.5rem 1rem 1.5rem !important;
    }

    .ai-file-grid {
        grid-template-columns: 1fr !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    .ai-step,
    .ai-model-card,
    .ai-kpi-card,
    .stApp button {
        transition: none !important;
        transform: none !important;
    }
}

/* ===== HƯỚNG DẪN ĐỌC KẾT QUẢ: POPOVER SÁNG, CHỮ ĐẬM MÀU ===== */
[data-baseweb="popover"]:has([data-testid="stPopoverBody"]),
[data-testid="stPopoverBody"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-radius: 14px !important;
}

[data-testid="stPopoverBody"] {
    border: 1px solid #E2E8F0 !important;
    box-sizing: border-box;
}

/* Streamlit Markdown: không ghi đè span để giữ badge màu gốc. */
[data-testid="stPopoverBody"] :is(h1, h2, h3, h4, p, li, strong, em, th, td),
[data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] :is(h1, h2, h3, h4, p, li, strong, em, th, td) {
    color: #0F172A !important;
}

[data-testid="stPopoverBody"] table {
    width: 100%;
    max-width: 100%;
    background: #FFFFFF !important;
    border-collapse: collapse;
    font-size: 13px;
}

[data-testid="stPopoverBody"] th,
[data-testid="stPopoverBody"] td {
    border: 1px solid #E2E8F0 !important;
    padding: 10px 12px !important;
    line-height: 1.6;
    text-align: left;
    vertical-align: top;
    overflow-wrap: anywhere;
    background-color: #FFFFFF !important;
}

[data-testid="stPopoverBody"] th {
    background-color: #F1F5F9 !important;
    font-weight: 700 !important;
}

[data-testid="stPopoverBody"] tr:hover td {
    background-color: #F8FAFC !important;
}


/* ===== HEADER TỐI GIẢN, GIỮ GRADIENT NAVY – TEAL ===== */
.ai-header {
    display: block !important;
    background: linear-gradient(120deg, #0F172A 0%, #134E4A 100%) !important;
    padding: 22px 28px !important;
    margin: 0 0 10px !important;
    border: 1px solid #1E4D50 !important;
    border-radius: 16px !important;
    box-shadow: none !important;
    box-sizing: border-box;
}
.ai-header-title {
    color: #FFFFFF !important;
    font-size: clamp(24px, 2.15vw, 32px) !important;
    font-weight: 750 !important;
    line-height: 1.35 !important;
    letter-spacing: -0.4px !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow-wrap: break-word;
}
.ai-header-sub {
    font-size: 14px !important;
    line-height: 1.6 !important;
    color: #CBD5E1 !important;
    margin: 6px 0 0 !important;
}
.ai-header-eyebrow, .ai-tech-group {
    display: none !important;
}
@media (max-width: 768px) {
    .ai-header { padding: 18px 20px !important; }
}

/* ===== KHUNG TẢI VIDEO: CHỈ CẦN ui_components.py ===== */
/* Hỗ trợ cả container gốc không có key lẫn container có key traffic_upload. */
.st-key-traffic_upload,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .ai-upload-head):has(> [data-testid="stElementContainer"] [data-testid="stFileUploader"]),
[data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .ai-upload-head) {
    background-color: #FFFFFF !important;
    border-color: #E2E8F0 !important;
    border-radius: 12px !important;
}
.ai-card-head.ai-upload-head {
    border-bottom: none !important;
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
    gap: 10px !important;
}
.ai-upload-head .ai-card-icon {
    width: 36px !important;
    height: 36px !important;
    flex-shrink: 0;
}
.ai-upload-head .ai-card-title {
    font-size: 17px !important;
    line-height: 1.4 !important;
}
.ai-upload-head .ai-card-cap {
    font-size: 13px !important;
    line-height: 1.6 !important;
}

/* Chỉ tác động tới uploader trên trang có tiêu đề tải video. */
.stApp:has(.ai-upload-head) [data-testid="stFileUploader"] {
    min-width: 0;
    width: 100%;
    background: transparent !important;
}
.stApp:has(.ai-upload-head) [data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 6px 0 0 !important;
    min-height: 0 !important;
    border-radius: 0 !important;
    transition: none !important;
}
.stApp:has(.ai-upload-head) [data-testid="stFileUploaderDropzone"]:hover {
    background: transparent !important;
    border-color: transparent !important;
}
.stApp:has(.ai-upload-head) [data-testid="stFileUploaderDropzone"] button {
    border-radius: 8px !important;
}
/* Ẩn label bị lặp về mặt thị giác; vẫn giữ cho trình đọc màn hình. */
.stApp:has(.ai-upload-head) [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    clip-path: inset(50%) !important;
    white-space: nowrap !important;
    border: 0 !important;
}
@media (max-width: 768px) {
    .ai-header-title { font-size: 24px !important; }
    .ai-header-sub { font-size: 13px !important; }
}

/* Chừa khoảng dưới để ô ghi chú không đè viền khung video */
.ai-chip-row { padding-bottom: 16px; }

/* ===== KHOẢNG CÁCH TỔNG THỂ ===== */
/* Chỉ cố định bề rộng khi thanh bên đang mở; lúc ẩn thì nội dung chính giãn hết màn hình. */
.stApp:not(:has([data-testid="stExpandSidebarButton"])) [data-testid="stSidebar"] {
    min-width: 268px !important;
    max-width: 280px !important;
}

/* Nút thu gọn nằm cùng hàng với tên web, không chiếm riêng một hàng trống. */
[data-testid="stSidebarHeader"] {
    position: absolute !important;
    top: 18px;
    right: 10px;
    z-index: 2;
    width: auto !important;
    height: auto !important;
    padding: 0 !important;
    margin: 0 !important;
}
[data-testid="stSidebarUserContent"] { padding-top: 6px !important; }
.ai-brand { padding: 4px 30px 14px 0 !important; margin-bottom: 4px !important; gap: 10px !important; }
.ai-brand-title { font-size: 16px !important; white-space: nowrap; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }

/* Nút điều hướng: hình và chữ sát lề trái. */
[data-testid="stSidebar"] .stButton button > div {
    width: 100%;
    justify-content: flex-start !important;
}

/* Thanh công cụ trong suốt, không đẩy nội dung và không chặn chuột. */
[data-testid="stHeader"] { pointer-events: none; }
[data-testid="stHeader"] button,
[data-testid="stStatusWidget"] { pointer-events: auto; }
.ai-header { padding: 18px 26px !important; }

@media (min-width: 769px) {
    [data-testid="stMainBlockContainer"] { padding-top: 0.4rem !important; }
    /* Khi ẩn thanh bên, chừa một dải hẹp cho nút mở lại. */
    .stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"] {
        max-width: none !important;
        padding-left: 3.25rem !important;
    }
    .stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stToolbar"] { padding-left: 0 !important; margin-left: -6px; }
}

/* Video xem trước vừa màn hình để thấy ngay nút bắt đầu phân tích. */
.st-key-upload_preview video { max-height: 330px; object-fit: contain; }

</style>
"""


def inject_styles():
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_sidebar_brand():
    st.markdown(
        '<div class="ai-brand">'
        f'<div class="ai-brand-logo" aria-hidden="true">{ICONS["shield_walk"]}</div>'
        '<div>'
        '<div class="ai-brand-title">Cảnh báo người đi bộ</div>'
        '<div class="ai-brand-sub">Giám sát an toàn giao thông</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_header(is_compare=None):
    """Tiêu đề gọn: hỗ trợ cả lời gọi cũ và lời gọi có is_compare."""
    if is_compare is None:
        is_compare = st.session_state.get("page") == "So sánh mô hình"
    if is_compare:
        title = "So sánh mô hình học máy"
        subtitle = "Đánh giá hiệu năng các mô hình trên cùng điều kiện thực nghiệm."
    else:
        title = "Dự đoán ý định băng qua đường"
        subtitle = (
            "Phân tích hành vi người đi bộ và đánh giá "
            "nguy cơ va chạm bằng trí tuệ nhân tạo."
        )
    st.markdown(
        '<div class="ai-header">'
        f'<h1 class="ai-header-title">{html.escape(title)}</h1>'
        f'<p class="ai-header-sub">{html.escape(subtitle)}</p>'
        '</div>'
        '<div class="ai-safety">'
        'Kết quả chỉ phục vụ nghiên cứu và học tập, '
        'không sử dụng để điều khiển phương tiện trong thực tế.'
        '</div>',
        unsafe_allow_html=True,
    )


def render_ai_pipeline():
    steps = [
        (
            "01",
            "Phát hiện người đi bộ",
            "YOLO11s",
            "scan",
            "Nhận diện và định vị người đi bộ "
            "trong khung hình giao thông.",
        ),
        (
            "02",
            "Theo dõi đối tượng",
            "ByteTrack",
            "route",
            "Duy trì ID qua các khung hình "
            "và loại bỏ người đang đi xe máy.",
        ),
        (
            "03",
            "Dự đoán ý định",
            "GRU",
            "cpu",
            "Phân tích chuỗi 16 frame để "
            "ước lượng xác suất băng qua đường.",
        ),
        (
            "04",
            "Đánh giá nguy cơ",
            "TTC + Risk Rules",
            "shield_check",
            "Kết hợp xác suất, TTC, vị trí và "
            "chuyển động nền để phân loại rủi ro.",
        ),
    ]

    chunks = []

    for idx, (num, title, tech, icon_key, desc) in enumerate(steps):
        if idx > 0:
            chunks.append(
                '<div class="ai-pipe-arrow" aria-hidden="true">'
                f'{ICONS["arrow_right"]}'
                '</div>'
            )

        chunks.append(
            '<div class="ai-step">'
            '<div class="ai-step-top">'
            f'<span class="ai-step-num">{num}</span>'
            '<span class="ai-step-icon" aria-hidden="true">'
            f'{ICONS[icon_key]}</span>'
            '</div>'
            f'<div class="ai-step-title">{html.escape(title)}</div>'
            f'<div class="ai-step-tech">{html.escape(tech)}</div>'
            f'<div class="ai-step-desc">{html.escape(desc)}</div>'
            '</div>'
        )

    st.markdown(
        '<div class="ai-pipe-wrap">'
        '<div class="ai-pipe-heading">Quy trình xử lý AI</div>'
        f'<div class="ai-pipeline">{"".join(chunks)}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

def render_card_header(title: str, subtitle: str = "", icon_key: str = "video", tag: str = ""):
    # Rút gọn riêng card tải video mà không phải chỉnh lời gọi ở app.py.
    is_upload = title.strip() == "Phân tích video giao thông" and icon_key == "video"
    if is_upload:
        duration = re.search(r"tối đa\s+(\d+(?:[.,]\d+)?)\s*(?:giây|s)\b", subtitle, flags=re.IGNORECASE)
        formats = tag.replace("·", ",") if tag else "MP4, MOV, AVI"
        formats = ", ".join(part.strip() for part in formats.split(",") if part.strip())
        limit = f" · tối đa {duration.group(1)} giây" if duration else ""
        subtitle = f"Kéo thả hoặc chọn video ({formats}{limit})"
        tag = ""
    head_class = "ai-card-head ai-upload-head" if is_upload else "ai-card-head"
    ico = ICONS.get(icon_key, ICONS["video"])
    sub_html = f'<div class="ai-card-cap">{html.escape(subtitle)}</div>' if subtitle else ""
    tag_html = f'<span class="ai-card-tag">{html.escape(tag)}</span>' if tag else ""
    st.markdown(
        f'<div class="{head_class}">'
        '<div class="ai-card-title-wrap">'
        f'<div class="ai-card-icon" aria-hidden="true">{ico}</div>'
        f'<div><div class="ai-card-title">{html.escape(title)}</div>{sub_html}</div>'
        '</div>'
        f'{tag_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def render_kpi_cards(items: list[dict]):
    """Hiển thị hàng 5 KPI card từ dữ liệu thực tế."""
    cards = []
    for item in items:
        tone = item["tone"]
        bg = item["bg"]
        ico = ICONS[item["icon"]]
        cards.append(
            f'<div class="ai-kpi-card" style="--kpi-tone:{tone};--kpi-bg:{bg};">'
            '<div class="ai-kpi-top">'
            f'<span class="ai-kpi-label">{html.escape(item["label"])}</span>'
            f'<span class="ai-kpi-ico" aria-hidden="true">{ico}</span>'
            '</div>'
            f'<div class="ai-kpi-val">{html.escape(str(item["value"]))}</div>'
            f'<div class="ai-kpi-sub">{html.escape(item["sub"])}</div>'
            '</div>'
        )
    st.markdown(f'<div class="ai-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
