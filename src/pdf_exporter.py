"""Executive PDF exporter for NetPulse AI Incident Reports."""

from __future__ import annotations

import re
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


SEVERITY_RGB: dict[str, tuple[int, int, int]] = {
    "Critical": (220, 38, 38),
    "Warning": (217, 119, 6),
    "Normal": (16, 185, 129),
}


def sanitize_pdf_text(text: str) -> str:
    """Normalize Unicode punctuation and strip unsupported glyphs for Helvetica latin-1 rendering."""
    replacements = {
        "\u2022": "-",
        "\u2014": "-",
        "\u2013": "-",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u2026": "...",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="ignore").decode("latin-1")


def _strip_markdown_inline(text: str) -> str:
    """Remove inline markdown formatting tokens while preserving readable text."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"`(.*?)`", r"\1", cleaned)
    return sanitize_pdf_text(cleaned).strip()


class NetPulseIncidentPDF(FPDF):
    """Branded executive PDF template for NetPulse AI NOC incident briefs."""

    def __init__(self, incident_id: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.incident_id = sanitize_pdf_text(incident_id)
        self.alias_nb_pages()
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(left=14, top=14, right=14)

    def header(self) -> None:
        if self.page_no() == 1:
            self.set_fill_color(10, 17, 34)
            self.rect(0, 0, 210, 26, style="F")
            self.set_fill_color(6, 182, 212)
            self.rect(0, 25.2, 210, 1.2, style="F")

            self.set_xy(14, 6)
            self.set_font("Helvetica", "B", 16)
            self.set_text_color(248, 250, 252)
            self.cell(120, 7, "NetPulse AI", new_x=XPos.RIGHT, new_y=YPos.TOP)

            self.set_font("Helvetica", "B", 10)
            self.set_text_color(103, 232, 249)
            self.cell(0, 7, self.incident_id, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

            self.set_x(14)
            self.set_font("Helvetica", "", 9)
            self.set_text_color(148, 163, 184)
            self.cell(
                0,
                5,
                "Predictive Data Center & Smart City NOC Intelligence - Executive Incident Report",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            self.set_y(31)
        else:
            self.set_font("Helvetica", "B", 8)
            self.set_text_color(100, 116, 139)
            self.cell(0, 6, f"NetPulse AI | {self.incident_id}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(2)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(203, 213, 225)
        self.line(14, self.get_y(), 196, self.get_y())
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            130,
            6,
            "NetPulse AI - Smart City ICCC & Data Center Operations",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.cell(0, 6, f"Page {self.page_no()} / {{nb}}", align="R")


def _render_markdown_table(pdf: NetPulseIncidentPDF, table_lines: list[str]) -> None:
    """Render a Markdown pipe table cleanly inside PDF page width."""
    parsed_rows: list[list[str]] = []
    for raw_line in table_lines:
        stripped = raw_line.strip().strip("|")
        cells = [_strip_markdown_inline(cell) for cell in stripped.split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            continue
        if any(cells):
            parsed_rows.append(cells)

    if not parsed_rows:
        return

    num_cols = max(len(r) for r in parsed_rows)
    usable_width = 182.0
    col_width = usable_width / max(1, num_cols)

    pdf.ln(2)
    for row_idx, cells in enumerate(parsed_rows):
        padded = cells + [""] * (num_cols - len(cells))
        is_header = row_idx == 0
        if is_header:
            pdf.set_fill_color(15, 23, 42)
            pdf.set_text_color(248, 250, 252)
            pdf.set_font("Helvetica", "B", 8.5)
        else:
            fill_rgb = (241, 245, 249) if row_idx % 2 == 1 else (255, 255, 255)
            pdf.set_fill_color(*fill_rgb)
            pdf.set_text_color(30, 41, 59)
            pdf.set_font("Helvetica", "", 8.5)

        pdf.set_draw_color(203, 213, 225)
        for cell_val in padded:
            display = cell_val[:42] + ("..." if len(cell_val) > 42 else "")
            pdf.cell(col_width, 6.5, display, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.ln(6.5)
    pdf.ln(3)


def _render_markdown_body(pdf: NetPulseIncidentPDF, report_markdown: str) -> None:
    """Parse Gemini incident report Markdown into clean structured PDF blocks."""
    lines = report_markdown.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            pdf.ln(2.5)
            idx += 1
            continue

        # Markdown pipe table block
        if line.startswith("|") and "|" in line[1:]:
            table_block: list[str] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_block.append(lines[idx].strip())
                idx += 1
            _render_markdown_table(pdf, table_block)
            continue

        # Headings (# / ## / ###) or standalone **Bold Section**
        heading_match = re.match(r"^(#{1,4})\s+(.*)$", line)
        standalone_bold = re.match(r"^\*\*(.+?)\*\*:?$", line)
        if heading_match or standalone_bold:
            heading_text = _strip_markdown_inline(heading_match.group(2) if heading_match else standalone_bold.group(1))
            pdf.ln(2.5)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.set_text_color(14, 116, 144)
            pdf.multi_cell(0, 6.5, heading_text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_draw_color(203, 213, 225)
            pdf.line(14, pdf.get_y(), 196, pdf.get_y())
            pdf.ln(2)
            idx += 1
            continue

        # Bullet or numbered list items
        bullet_match = re.match(r"^[-*]\s+(.*)$", line)
        numbered_match = re.match(r"^(\d+[.)])\s+(.*)$", line)
        if bullet_match:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(30, 41, 59)
            pdf.set_x(17)
            pdf.multi_cell(0, 5.5, f"- {_strip_markdown_inline(bullet_match.group(1))}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            idx += 1
            continue
        if numbered_match:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(30, 41, 59)
            pdf.set_x(17)
            pdf.multi_cell(
                0,
                5.5,
                f"{numbered_match.group(1)} {_strip_markdown_inline(numbered_match.group(2))}",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            idx += 1
            continue

        # Standard paragraph
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, _strip_markdown_inline(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        idx += 1


def build_incident_report_pdf(
    report: dict[str, Any],
    telemetry: dict[str, Any],
    prediction: dict[str, Any],
    manager_name: str = "NOC Operations Manager",
    cluster_id: str = "ICCC-CORE-01",
) -> bytes:
    """Render an executive NetPulse AI Incident Report as PDF bytes."""
    incident_id = str(report.get("incident_id", "INC-UNKNOWN"))
    severity = sanitize_pdf_text(str(report.get("severity", "P3 - INFO")))
    generated_at = sanitize_pdf_text(str(report.get("generated_at", "")))
    status = str(prediction.get("predicted_status", "Normal"))
    risk_score = float(prediction.get("risk_score", 0.0))
    decision_source = sanitize_pdf_text(str(prediction.get("decision_source", "ML Predictive Engine")))

    pdf = NetPulseIncidentPDF(incident_id=incident_id)
    pdf.add_page()

    # Executive Metadata Summary Card
    sev_rgb = SEVERITY_RGB.get(status, (6, 182, 212))
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    card_y = pdf.get_y()
    pdf.rect(14, card_y, 182, 26, style="DF")

    pdf.set_xy(18, card_y + 3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*sev_rgb)
    pdf.cell(90, 5.5, f"SEVERITY: {severity} ({status.upper()})", new_x=XPos.RIGHT, new_y=YPos.TOP)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5.5, f"RISK SCORE: {risk_score:.1f} / 100", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(18)
    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(92, 5, f"Cluster / Site: {sanitize_pdf_text(cluster_id)}", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(0, 5, f"Generated: {generated_at}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(18)
    pdf.cell(92, 5, f"Recipient: {sanitize_pdf_text(manager_name)}", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(0, 5, f"Engine: {decision_source}", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_y(card_y + 30)

    # Compact Live Telemetry Snapshot Table
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(14, 116, 144)
    pdf.cell(0, 6, "Live Telemetry Snapshot", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    telemetry_rows = [
        ("CPU Usage", f"{float(telemetry.get('cpu_usage_pct', 0.0)):.1f}%", "Memory Usage", f"{float(telemetry.get('memory_usage_pct', 0.0)):.1f}%"),
        ("Server Temp", f"{float(telemetry.get('server_temp_c', 0.0)):.1f} °C", "Bandwidth Util", f"{float(telemetry.get('bandwidth_util_pct', 0.0)):.1f}%"),
        ("Packet Loss", f"{float(telemetry.get('packet_loss_pct', 0.0)):.2f}%", "Network Latency", f"{float(telemetry.get('network_latency_ms', 0.0)):.1f} ms"),
        ("RTSP Streams", f"{int(telemetry.get('active_camera_streams', 0))}", "UPS Load", f"{float(telemetry.get('ups_load_pct', 0.0)):.1f}%"),
    ]
    pdf.set_draw_color(203, 213, 225)
    for row_idx, (k1, v1, k2, v2) in enumerate(telemetry_rows):
        fill_rgb = (241, 245, 249) if row_idx % 2 == 0 else (255, 255, 255)
        pdf.set_fill_color(*fill_rgb)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(42, 6, k1, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(49, 6, sanitize_pdf_text(v1), border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(42, 6, k2, border=1, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(49, 6, sanitize_pdf_text(v2), border=1, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)

    # Render AI-Generated Incident Report Body
    report_markdown = str(report.get("report_markdown", ""))
    _render_markdown_body(pdf, report_markdown)

    return bytes(pdf.output())
