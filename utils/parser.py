from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from statistics import median
from typing import BinaryIO

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
DEFAULT_LAYOUT_PROFILE = {
    "page_count": 1,
    "page_width": 595.276,
    "page_height": 841.89,
    "left_margin": 54.0,
    "right_margin": 54.0,
    "top_margin": 780.0,
    "bottom_margin": 56.0,
    "name_font_size": 24.0,
    "contact_font_size": 9.0,
    "section_font_size": 12.0,
    "body_font_size": 10.0,
    "line_height": 12.0,
    "section_gap": 21.0,
    "bullet_x": 55.5,
    "bullet_indent": 64.0,
}


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def extract_resume_text(uploaded_file) -> str:
    return extract_resume_document(uploaded_file)["text"]


def extract_resume_document(uploaded_file) -> dict[str, object]:
    filename = uploaded_file.filename or ""
    file_extension = Path(filename).suffix.lower()

    if file_extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a PDF or TXT resume.")

    if file_extension == ".pdf":
        try:
            uploaded_file.stream.seek(0)
            pdf_bytes = uploaded_file.stream.read()
            text, layout_profile = extract_text_and_layout_from_pdf(BytesIO(pdf_bytes))
        except (PdfReadError, OSError, ValueError) as exc:
            raise ValueError(
                "The uploaded PDF could not be read. Please upload a valid text-based PDF or paste your resume text."
            ) from exc
        return {
            "text": text,
            "layout_profile": layout_profile,
            "source_pdf_base64": base64.b64encode(pdf_bytes).decode("ascii"),
        }

    uploaded_file.stream.seek(0)
    return {"text": extract_text_from_txt(uploaded_file.read()), "layout_profile": None}


def extract_text_from_pdf(stream: BinaryIO) -> str:
    return extract_text_and_layout_from_pdf(stream)[0]


def extract_text_and_layout_from_pdf(stream: BinaryIO) -> tuple[str, dict[str, float]]:
    stream.seek(0)
    reader = PdfReader(stream)
    pages = [_extract_page_text(page) for page in reader.pages]
    first_page = reader.pages[0] if reader.pages else None
    layout_profile = infer_pdf_layout_profile(first_page) if first_page is not None else dict(DEFAULT_LAYOUT_PROFILE)
    layout_profile["page_count"] = max(1, len(reader.pages))
    return normalize_text("\n".join(pages)), layout_profile


def extract_text_from_txt(raw_bytes: bytes) -> str:
    if not raw_bytes:
        return ""

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return normalize_text(raw_bytes.decode(encoding))
        except UnicodeDecodeError:
            continue

    return normalize_text(raw_bytes.decode(errors="ignore"))


def normalize_text(text: str) -> str:
    cleaned_lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(cleaned_lines).strip()


def infer_pdf_layout_profile(page) -> dict[str, float]:
    profile = dict(DEFAULT_LAYOUT_PROFILE)

    page_width = float(page.mediabox[2]) - float(page.mediabox[0])
    page_height = float(page.mediabox[3]) - float(page.mediabox[1])
    profile["page_width"] = round(page_width, 3)
    profile["page_height"] = round(page_height, 3)

    fragments: list[dict[str, float | str]] = []

    def visitor(text, _cm, tm, _font_dict, font_size):
        stripped = (text or "").strip()
        if not stripped:
            return
        fragments.append(
            {
                "x": float(tm[4]),
                "y": float(tm[5]),
                "font_size": float(font_size),
                "text": stripped,
            }
        )

    try:
        page.extract_text(visitor_text=visitor)
    except TypeError:
        return profile

    if not fragments:
        return profile

    left_candidates = [
        fragment["x"]
        for fragment in fragments
        if 24 <= float(fragment["x"]) <= page_width * 0.22
    ]
    if left_candidates:
        profile["left_margin"] = round(min(left_candidates), 1)
        profile["bullet_x"] = round(min(x for x in left_candidates if x >= profile["left_margin"]), 1)

    top_candidates = [fragment["y"] for fragment in fragments if float(fragment["y"]) > page_height * 0.7]
    if top_candidates:
        profile["top_margin"] = round(min(page_height - 36, max(top_candidates)), 1)

    name_sizes = [fragment["font_size"] for fragment in fragments if float(fragment["font_size"]) >= 16]
    if name_sizes:
        profile["name_font_size"] = round(max(name_sizes), 1)

    section_sizes = [
        fragment["font_size"]
        for fragment in fragments
        if str(fragment["text"]).isupper() and 10 <= float(fragment["font_size"]) <= 15
    ]
    if section_sizes:
        profile["section_font_size"] = round(max(section_sizes), 1)

    body_sizes = [fragment["font_size"] for fragment in fragments if 8 <= float(fragment["font_size"]) <= 11.5]
    if body_sizes:
        profile["body_font_size"] = round(median(body_sizes), 1)

    contact_sizes = [
        fragment["font_size"]
        for fragment in fragments
        if float(fragment["y"]) > page_height * 0.82 and float(fragment["font_size"]) < profile["name_font_size"]
    ]
    if contact_sizes:
        profile["contact_font_size"] = round(median(contact_sizes), 1)
    else:
        profile["contact_font_size"] = round(max(8.5, profile["body_font_size"] - 1), 1)

    body_x_positions = [
        fragment["x"]
        for fragment in fragments
        if float(fragment["x"]) >= profile["left_margin"] + 8 and float(fragment["x"]) <= page_width * 0.3
    ]
    if body_x_positions:
        profile["bullet_indent"] = round(max(profile["left_margin"] + 10, median(body_x_positions)), 1)
    else:
        profile["bullet_indent"] = round(profile["left_margin"] + 10, 1)

    profile["right_margin"] = round(max(42.0, profile["left_margin"]), 1)
    profile["line_height"] = round(max(profile["body_font_size"] + 2, 11.5), 1)
    profile["section_gap"] = round(profile["line_height"] + 9, 1)
    profile["bottom_margin"] = round(max(48.0, profile["bottom_margin"]), 1)
    return profile


def _extract_page_text(page) -> str:
    fragments: list[dict[str, float | str]] = []

    def visitor(text, _cm, tm, _font_dict, font_size):
        cleaned = (text or "").replace("\xa0", " ").strip()
        if not cleaned:
            return
        fragments.append(
            {
                "x": float(tm[4]),
                "y": float(tm[5]),
                "font_size": float(font_size),
                "text": cleaned,
            }
        )

    try:
        page.extract_text(visitor_text=visitor)
    except TypeError:
        return page.extract_text() or ""

    if not fragments:
        return page.extract_text() or ""

    grouped_lines: list[list[dict[str, float | str]]] = []
    for fragment in sorted(fragments, key=lambda item: (-float(item["y"]), float(item["x"]))):
        if not grouped_lines:
            grouped_lines.append([fragment])
            continue

        last_line = grouped_lines[-1]
        last_y = float(last_line[0]["y"])
        if abs(float(fragment["y"]) - last_y) <= 2.5:
            last_line.append(fragment)
        else:
            grouped_lines.append([fragment])

    rendered_lines = [_merge_line_fragments(line) for line in grouped_lines]
    return "\n".join(line for line in rendered_lines if line.strip())


def _merge_line_fragments(line_fragments: list[dict[str, float | str]]) -> str:
    pieces = []
    previous_end = None

    for fragment in sorted(line_fragments, key=lambda item: float(item["x"])):
        text = str(fragment["text"]).strip()
        if not text:
            continue

        x = float(fragment["x"])
        font_size = float(fragment["font_size"])
        if previous_end is not None:
            gap = x - previous_end
            needs_space = gap > max(3.5, font_size * 0.22)
            previous_text = pieces[-1] if pieces else ""
            if needs_space and not previous_text.endswith(("-", "/", "(")) and text not in {".", ",", ")", ":"}:
                pieces.append(" ")

        pieces.append(text)
        previous_end = x + (len(text) * font_size * 0.44)

    merged = "".join(pieces)
    merged = merged.replace("• ", "•").replace("•", "• ")
    merged = " ".join(merged.split())
    return merged.strip()
