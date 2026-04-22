from __future__ import annotations

import re
import unicodedata
from typing import Any

from utils.parser import DEFAULT_LAYOUT_PROFILE

SECTION_HEADINGS = {
    "PROFESSIONAL SUMMARY",
    "SKILLS",
    "EXPERIENCE",
    "PROJECTS",
    "TRAINING",
    "CERTIFICATIONS",
    "EDUCATION",
}
CONTACT_MARKERS = (" Email:", " Mobile:", " Phone:", " GitHub:", " Github:")
DATE_RANGE_PATTERN = re.compile(
    r"(.+?)\s+((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{4}\s*[–-]\s*(?:Present|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{4}))$",
    flags=re.IGNORECASE,
)


def resume_text_to_pdf_bytes(
    text: str,
    title: str = "Resume",
    layout_profile: dict[str, Any] | None = None,
) -> bytes:
    style = _coerce_layout_profile(layout_profile)
    target_page_count = max(1, int(round(style.get("page_count", 1))))
    page_streams, style = _render_with_page_target(text, style, target_page_count)

    objects: list[bytes] = []

    def add_object(data: str | bytes) -> int:
        payload = data.encode("latin-1") if isinstance(data, str) else data
        objects.append(payload)
        return len(objects)

    catalog_num = add_object("<< /Type /Catalog /Pages 2 0 R >>")
    pages_num = add_object("<< /Type /Pages /Kids [] /Count 0 >>")
    font_regular_num = add_object("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_num = add_object("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_refs: list[str] = []
    for page_stream in page_streams:
        content_obj = add_object(
            f"<< /Length {len(page_stream)} >>\nstream\n".encode("latin-1")
            + page_stream
            + b"\nendstream"
        )
        page_obj = add_object(
            (
                "<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 {style['page_width']} {style['page_height']}] "
                f"/Resources << /Font << /F1 {font_regular_num} 0 R /F2 {font_bold_num} 0 R >> >> "
                f"/Contents {content_obj} 0 R >>"
            )
        )
        page_refs.append(f"{page_obj} 0 R")

    objects[pages_num - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >>".encode("latin-1")
    )

    pdf = bytearray()
    pdf.extend(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]

    for index, payload in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("latin-1"))
        pdf.extend(payload)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            "trailer\n"
            f"<< /Size {len(objects) + 1} /Root {catalog_num} 0 R >>\n"
            "startxref\n"
            f"{xref_offset}\n"
            "%%EOF"
        ).encode("latin-1")
    )
    return bytes(pdf)


def _render_with_page_target(
    text: str,
    base_style: dict[str, float],
    target_page_count: int,
) -> tuple[list[bytes], dict[str, float]]:
    style = dict(base_style)
    page_streams = _render_resume_pages(text, style)

    if len(page_streams) <= target_page_count:
        return page_streams, style

    for _ in range(6):
        style = _shrink_style(style)
        page_streams = _render_resume_pages(text, style)
        if len(page_streams) <= target_page_count:
            break

    return page_streams, style


def _render_resume_pages(text: str, style: dict[str, float]) -> list[bytes]:
    pages: list[list[str]] = []
    commands: list[str] = ["BT"]
    y = style["top_margin"]
    current_section = ""
    in_header = True
    header_line_index = 0

    def new_page() -> None:
        nonlocal commands, y
        commands.append("ET")
        pages.append(commands)
        commands = ["BT"]
        y = style["top_margin"]

    def ensure_space(line_count: int = 1, font_size: float | None = None) -> None:
        nonlocal y
        effective_height = max(style["line_height"], (font_size or style["body_font_size"]) + 2.0)
        if y - (effective_height * line_count) < style["bottom_margin"]:
            new_page()

    def emit(text_value: str, x: float, y_value: float, font: str, font_size: float) -> None:
        safe_text = _escape_pdf_text(text_value)
        commands.append(f"/{font} {round(font_size, 1)} Tf")
        commands.append(f"1 0 0 1 {round(x, 1)} {round(y_value, 1)} Tm")
        commands.append(f"({safe_text}) Tj")

    def render_wrapped(
        text_value: str,
        x: float,
        font: str,
        font_size: float,
        max_width: float,
        extra_indent: float = 0.0,
        gap_after: float | None = None,
    ) -> None:
        nonlocal y
        wrapped_lines = _wrap_text(text_value, max_width=max_width, font_size=font_size, bold=font == "F2")
        for index, wrapped in enumerate(wrapped_lines):
            ensure_space(font_size=font_size)
            line_x = x if index == 0 else x + extra_indent
            emit(wrapped, line_x, y, font, font_size)
            y -= style["line_height"]
        y -= gap_after if gap_after is not None else 1.6

    def render_header_line(line: str) -> None:
        nonlocal y, header_line_index
        if header_line_index == 0:
            ensure_space(font_size=style["name_font_size"])
            emit(line, style["left_margin"], y, "F2", style["name_font_size"])
            y -= style["name_font_size"] * 0.65
        else:
            left_text, right_text = _split_contact_line(line)
            if right_text:
                right_width = _estimate_text_width(right_text, style["contact_font_size"])
                right_x = max(
                    style["left_margin"] + 180,
                    style["page_width"] - style["right_margin"] - right_width,
                )
                available_width = max(140.0, right_x - style["left_margin"] - 12.0)
                left_lines = _wrap_text(
                    left_text,
                    max_width=available_width,
                    font_size=style["contact_font_size"],
                    bold=False,
                )
                ensure_space(line_count=max(1, len(left_lines)), font_size=style["contact_font_size"])
                emit(left_lines[0], style["left_margin"], y, "F1", style["contact_font_size"])
                emit(right_text, right_x, y, "F1", style["contact_font_size"])
                y -= style["line_height"] - 1.5
                for wrapped in left_lines[1:]:
                    ensure_space(font_size=style["contact_font_size"])
                    emit(wrapped, style["left_margin"], y, "F1", style["contact_font_size"])
                    y -= style["line_height"] - 1.5
                y -= 1.0
            else:
                render_wrapped(
                    line,
                    x=style["left_margin"],
                    font="F1",
                    font_size=style["contact_font_size"],
                    max_width=style["page_width"] - style["left_margin"] - style["right_margin"],
                    gap_after=0.8,
                )
        header_line_index += 1

    def render_section_heading(line: str) -> None:
        nonlocal y, current_section
        current_section = line.upper()
        y -= max(6.0, style["section_gap"] * 0.45)
        ensure_space(font_size=style["section_font_size"])
        emit(current_section, style["left_margin"], y, "F2", style["section_font_size"])
        y -= style["line_height"] + 2.5

    def render_bullet(line: str) -> None:
        nonlocal y
        bullet_text = _strip_bullet(line)
        wrapped_lines = _wrap_text(
            bullet_text,
            max_width=style["page_width"] - style["bullet_indent"] - style["right_margin"],
            font_size=style["body_font_size"],
            bold=False,
        )
        for index, wrapped in enumerate(wrapped_lines):
            ensure_space(font_size=style["body_font_size"])
            if index == 0:
                emit("-", style["bullet_x"], y, "F1", style["body_font_size"])
            emit(wrapped, style["bullet_indent"], y, "F1", style["body_font_size"])
            y -= style["line_height"]
        y -= 1.0

    def render_entry_line(line: str) -> None:
        nonlocal y
        left_text, right_text = _split_date_range(line)
        if right_text:
            right_width = _estimate_text_width(right_text, style["body_font_size"])
            right_x = max(
                style["left_margin"] + 220,
                style["page_width"] - style["right_margin"] - right_width,
            )
            left_max_width = max(180.0, right_x - style["left_margin"] - 14.0)
            wrapped_left = _wrap_text(left_text, left_max_width, style["body_font_size"], bold=True)
            ensure_space(line_count=max(1, len(wrapped_left)), font_size=style["body_font_size"])
            emit(wrapped_left[0], style["left_margin"], y, "F2", style["body_font_size"])
            emit(right_text, right_x, y, "F1", style["body_font_size"])
            y -= style["line_height"]
            for wrapped in wrapped_left[1:]:
                ensure_space(font_size=style["body_font_size"])
                emit(wrapped, style["left_margin"], y, "F2", style["body_font_size"])
                y -= style["line_height"]
            y -= 1.0
            return

        font = "F2" if line.lower().startswith("tech:") else "F1"
        render_wrapped(
            line,
            x=style["left_margin"],
            font=font,
            font_size=style["body_font_size"],
            max_width=style["page_width"] - style["left_margin"] - style["right_margin"],
        )

    for raw_line in text.splitlines():
        line = _sanitize_pdf_line(raw_line).strip()
        if not line:
            if not in_header:
                y -= max(4.0, style["line_height"] * 0.25)
            continue

        if in_header and header_line_index == 0:
            render_header_line(line)
            continue

        if in_header and not _looks_like_heading(line):
            render_header_line(line)
            continue

        in_header = False

        if _looks_like_heading(line):
            render_section_heading(line)
            continue

        if current_section == "SKILLS":
            if not _is_bullet_line(line):
                line = f"- {line}"
            render_bullet(line)
            continue

        if _is_bullet_line(line):
            render_bullet(line)
            continue

        render_entry_line(line)

    commands.append("ET")
    pages.append(commands)
    return [("\n".join(page_commands)).encode("latin-1") for page_commands in pages]


def _coerce_layout_profile(layout_profile: dict[str, Any] | None) -> dict[str, float]:
    style = {key: float(value) for key, value in DEFAULT_LAYOUT_PROFILE.items()}

    if not isinstance(layout_profile, dict):
        return style

    for key in style:
        raw_value = layout_profile.get(key)
        if raw_value in (None, ""):
            continue
        try:
            style[key] = float(raw_value)
        except (TypeError, ValueError):
            continue

    style["page_width"] = max(420.0, style["page_width"])
    style["page_height"] = max(595.0, style["page_height"])
    style["page_count"] = max(1.0, round(style["page_count"]))
    style["left_margin"] = max(32.0, min(style["left_margin"], style["page_width"] * 0.2))
    style["right_margin"] = max(32.0, min(style["right_margin"], style["page_width"] * 0.2))
    style["top_margin"] = min(style["page_height"] - 32.0, max(style["page_height"] - 90.0, style["top_margin"]))
    style["bottom_margin"] = max(42.0, min(style["bottom_margin"], style["page_height"] * 0.18))
    style["bullet_x"] = max(style["left_margin"], min(style["bullet_x"], style["left_margin"] + 8.0))
    style["bullet_indent"] = max(style["left_margin"] + 10.0, min(style["bullet_indent"], style["left_margin"] + 26.0))
    style["line_height"] = max(style["body_font_size"] + 1.5, style["line_height"])
    style["section_gap"] = max(style["line_height"] + 6.0, style["section_gap"])
    return style


def _shrink_style(style: dict[str, float]) -> dict[str, float]:
    shrunk = dict(style)
    scale = 0.95
    for key in ("contact_font_size", "section_font_size", "body_font_size", "line_height", "section_gap"):
        shrunk[key] = round(shrunk[key] * scale, 2)
    shrunk["name_font_size"] = round(max(20.0, shrunk["name_font_size"] * 0.975), 2)
    shrunk["left_margin"] = round(max(42.0, shrunk["left_margin"] - 1.0), 2)
    shrunk["right_margin"] = round(max(42.0, shrunk["right_margin"] - 1.0), 2)
    shrunk["bullet_x"] = round(max(shrunk["left_margin"], shrunk["bullet_x"] - 1.0), 2)
    shrunk["bullet_indent"] = round(max(shrunk["left_margin"] + 8.0, shrunk["bullet_indent"] - 1.5), 2)
    return shrunk


def _split_contact_line(line: str) -> tuple[str, str | None]:
    for marker in CONTACT_MARKERS:
        if marker in line:
            left, right = line.split(marker, 1)
            return left.strip(), f"{marker.strip()} {right.strip()}".replace("Github:", "GitHub:")
    return line, None


def _split_date_range(line: str) -> tuple[str, str | None]:
    match = DATE_RANGE_PATTERN.match(line)
    if not match:
        return line, None
    return match.group(1).strip(), match.group(2).strip()


def _wrap_text(text: str, max_width: float, font_size: float, bold: bool) -> list[str]:
    normalized = _sanitize_pdf_line(text).strip()
    if not normalized:
        return [""]

    words = normalized.split()
    lines: list[str] = []
    current = words[0]

    for word in words[1:]:
        candidate = f"{current} {word}"
        if _estimate_text_width(candidate, font_size, bold) <= max_width:
            current = candidate
            continue
        lines.append(current)
        current = word

    lines.append(current)
    return lines


def _estimate_text_width(text: str, font_size: float, bold: bool = False) -> float:
    width_factor = 0.56 if bold else 0.52
    punctuation_penalty = text.count("I") + text.count("l") + text.count(".") + text.count(",")
    return max(1.0, (len(text) * font_size * width_factor) - (punctuation_penalty * font_size * 0.12))


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    return stripped in SECTION_HEADINGS or (stripped.isupper() and len(stripped) <= 40)


def _is_bullet_line(line: str) -> bool:
    return bool(re.match(r"^[-*•]", line.strip()))


def _strip_bullet(line: str) -> str:
    return re.sub(r"^[-*•\s]+", "", line).strip()


def _escape_pdf_text(text: str) -> str:
    sanitized = _sanitize_pdf_line(text)
    return sanitized.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _sanitize_pdf_line(text: str) -> str:
    translated = text.translate(
        {
            0x00A0: ord(" "),
            0x00AD: None,
            0x2007: ord(" "),
            0x2009: ord(" "),
            0x200A: ord(" "),
            0x200B: None,
            0x200C: None,
            0x200D: None,
            0x2010: ord("-"),
            0x2011: ord("-"),
            0x2012: ord("-"),
            0x2013: ord("-"),
            0x2014: ord("-"),
            0x2015: ord("-"),
            0x2018: ord("'"),
            0x2019: ord("'"),
            0x201A: ord("'"),
            0x201C: ord('"'),
            0x201D: ord('"'),
            0x201E: ord('"'),
            0x2022: ord("-"),
            0x2023: ord("-"),
            0x2026: "...",
            0x202F: ord(" "),
            0x2032: ord("'"),
            0x2033: ord('"'),
            0x2043: ord("-"),
            0x2212: ord("-"),
            0x25E6: ord("-"),
            0xFEFF: None,
        }
    )
    normalized = unicodedata.normalize("NFKD", translated)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.encode("latin-1", "ignore").decode("latin-1")
