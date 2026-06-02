"""
Multi-format document parser.

Supports PDF, DOCX, Markdown, TXT, HTML, PPTX, XLSX, CSV formats.
Outputs structured text with preserved code blocks, tables, and formulas.
"""

from __future__ import annotations

import io
import re
import hashlib
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum

from loguru import logger


class Format(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    HTML = "html"
    PPTX = "pptx"
    XLSX = "xlsx"
    CSV = "csv"


@dataclass
class ParsedElement:
    """A parsed element from a document."""
    type: str  # "text", "code", "table", "formula", "heading", "list", "image_caption"
    content: str
    page: Optional[int] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Result of parsing a document."""
    filename: str
    format: Format
    elements: list[ParsedElement]
    raw_text: str = ""
    page_count: int = 0
    metadata: dict = field(default_factory=dict)
    document_id: str = ""

    def __post_init__(self):
        if not self.document_id:
            self.document_id = hashlib.sha256(
                f"{self.filename}{self.raw_text[:100]}".encode()
            ).hexdigest()[:16]


class DocumentParser:
    """
    Multi-format document parser with structure preservation.

    Usage:
        parser = DocumentParser()
        doc = await parser.parse("document.pdf", file_bytes)
    """

    # Code block patterns
    CODE_PATTERNS = [
        re.compile(r"```(\w+)?\n(.*?)```", re.DOTALL),         # Markdown fenced
        re.compile(r"~~~(\w+)?\n(.*?)~~~", re.DOTALL),         # Markdown tilde
    ]

    # Formula patterns (LaTeX)
    FORMULA_PATTERNS = [
        re.compile(r"\$\$(.+?)\$\$", re.DOTALL),               # Display math
        re.compile(r"\$(.+?)\$"),                               # Inline math
        re.compile(r"\\begin\{equation\}(.+?)\\end\{equation\}", re.DOTALL),
        re.compile(r"\\begin\{align\}(.+?)\\end\{align\}", re.DOTALL),
    ]

    # Table patterns
    TABLE_MARKDOWN_PATTERN = re.compile(
        r"\|.+?\|[\r\n]+\|[-| :]+\|[\r\n]+(?:\|.+?\|[\r\n]+)*"
    )

    def __init__(self):
        self._init_parsers()

    def _init_parsers(self):
        """Lazy-import format-specific parsers."""
        self._pdf_parser = None
        self._docx_parser = None

    async def parse(
        self,
        filename: str,
        content: bytes,
        format: Optional[Format] = None,
    ) -> ParsedDocument:
        """Parse a document from bytes. Auto-detects format from extension."""
        if format is None:
            format = self._detect_format(filename)

        logger.info(f"Parsing {filename} as {format.value} ({len(content)} bytes)")

        if format == Format.PDF:
            elements, raw_text, pages = await self._parse_pdf(content)
        elif format == Format.DOCX:
            elements, raw_text, pages = await self._parse_docx(content)
        elif format == Format.MD:
            elements, raw_text, pages = self._parse_markdown(content)
        elif format == Format.HTML:
            elements, raw_text, pages = self._parse_html(content)
        elif format == Format.PPTX:
            elements, raw_text, pages = await self._parse_pptx(content)
        elif format == Format.XLSX:
            elements, raw_text, pages = await self._parse_xlsx(content)
        elif format == Format.CSV:
            elements, raw_text, pages = self._parse_csv(content)
        else:  # TXT fallback
            elements, raw_text, pages = self._parse_text(content)

        return ParsedDocument(
            filename=filename,
            format=format,
            elements=elements,
            raw_text=raw_text,
            page_count=pages,
            metadata={"original_size_bytes": len(content)},
        )

    def _detect_format(self, filename: str) -> Format:
        """Detect format from file extension."""
        ext = Path(filename).suffix.lower().lstrip(".")
        mapping = {
            "pdf": Format.PDF,
            "docx": Format.DOCX,
            "doc": Format.DOCX,
            "txt": Format.TXT,
            "md": Format.MD,
            "markdown": Format.MD,
            "html": Format.HTML,
            "htm": Format.HTML,
            "pptx": Format.PPTX,
            "ppt": Format.PPTX,
            "xlsx": Format.XLSX,
            "xls": Format.XLSX,
            "csv": Format.CSV,
        }
        return mapping.get(ext, Format.TXT)

    # ─── PDF Parser ───────────────────────────────────────────────────────

    async def _parse_pdf(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse PDF using pdfplumber for text + table extraction."""
        import pdfplumber

        elements: list[ParsedElement] = []
        full_text_parts: list[str] = []

        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text:
                    full_text_parts.append(text)
                    elements.append(ParsedElement(
                        type="text",
                        content=text,
                        page=page_num,
                    ))

                # Extract tables
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    if table:
                        table_text = self._table_to_text(table)
                        elements.append(ParsedElement(
                            type="table",
                            content=table_text,
                            page=page_num,
                            metadata={"table_index": table_idx},
                        ))

            page_count = len(pdf.pages)

        full_text = "\n\n".join(full_text_parts)
        return elements, full_text, page_count

    # ─── DOCX Parser ──────────────────────────────────────────────────────

    async def _parse_docx(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse DOCX, preserving structure."""
        from docx import Document

        elements: list[ParsedElement] = []
        doc = Document(io.BytesIO(content))

        for para in doc.paragraphs:
            if not para.text.strip():
                continue
            style = para.style.name if para.style else "Normal"

            elem_type = "text"
            if style.startswith("Heading"):
                elem_type = "heading"
            elif any(run.font.code for run in para.runs if run.font):
                elem_type = "code"

            elements.append(ParsedElement(
                type=elem_type,
                content=para.text,
                metadata={"style": style},
            ))

        # Extract tables
        for table_idx, table in enumerate(doc.tables):
            table_data = [[cell.text for cell in row.cells] for row in table.rows]
            table_text = self._table_to_text(table_data)
            elements.append(ParsedElement(
                type="table",
                content=table_text,
                metadata={"table_index": table_idx},
            ))

        full_text = "\n\n".join(e.content for e in elements)
        return elements, full_text, len(doc.paragraphs) // 40 or 1

    # ─── Markdown Parser ──────────────────────────────────────────────────

    def _parse_markdown(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse Markdown with code/table/formula preservation."""
        text = content.decode("utf-8", errors="replace")
        elements: list[ParsedElement] = []

        # Extract code blocks first (replace with placeholders to avoid splitting)
        code_blocks = []
        for pattern in self.CODE_PATTERNS:
            for match in pattern.finditer(text):
                lang = match.group(1) or ""
                code = match.group(2)
                code_blocks.append((match.start(), match.end(), lang, code))

        # Extract formulas
        formula_blocks = []
        for pattern in self.FORMULA_PATTERNS:
            for match in pattern.finditer(text):
                formula_blocks.append((match.start(), match.end(), match.group(0)))

        # Extract tables
        table_blocks = []
        for match in self.TABLE_MARKDOWN_PATTERN.finditer(text):
            table_blocks.append((match.start(), match.end(), match.group(0)))

        # Build ordered elements by position
        all_specials = sorted(
            [(s, e, "code", c) for s, e, _, c in code_blocks]
            + [(s, e, "formula", f) for s, e, f in formula_blocks]
            + [(s, e, "table", t) for s, e, t in table_blocks],
            key=lambda x: x[0],
        )

        pos = 0
        for start, end, etype, content in all_specials:
            # Text before this special element
            if start > pos:
                before = text[pos:start].strip()
                if before:
                    for para in before.split("\n\n"):
                        para = para.strip()
                        if para:
                            elem_type = "heading" if para.startswith("#") else "text"
                            elements.append(ParsedElement(type=elem_type, content=para))
            elements.append(ParsedElement(type=etype, content=content.strip()))
            pos = end

        # Remaining text
        if pos < len(text):
            remaining = text[pos:].strip()
            if remaining:
                for para in remaining.split("\n\n"):
                    para = para.strip()
                    if para:
                        elements.append(ParsedElement(type="text", content=para))

        full_text = text
        return elements, full_text, 1

    # ─── HTML Parser ──────────────────────────────────────────────────────

    def _parse_html(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse HTML, extracting meaningful text."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(content, "lxml")
        elements: list[ParsedElement] = []

        # Remove script, style tags
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        # Extract code blocks
        for code_tag in soup.find_all(["code", "pre"]):
            code_text = code_tag.get_text()
            if code_text.strip():
                elements.append(ParsedElement(
                    type="code",
                    content=code_text.strip(),
                    metadata={"tag": code_tag.name},
                ))

        # Extract tables
        for table_tag in soup.find_all("table"):
            rows = []
            for tr in table_tag.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                rows.append(cells)
            if rows:
                elements.append(ParsedElement(
                    type="table",
                    content=self._table_to_text(rows),
                ))

        # Get body text
        body = soup.find("body") or soup
        full_text = body.get_text(separator="\n", strip=True)

        # Split remaining text into paragraphs
        text_only = body.get_text(separator="\n\n", strip=True)
        for para in text_only.split("\n\n"):
            para = para.strip()
            if para and len(para) > 10:
                # Check if we already captured this as code/table
                if not any(para in e.content for e in elements):
                    elements.append(ParsedElement(type="text", content=para))

        return elements, full_text, 1

    # ─── PPTX Parser ──────────────────────────────────────────────────────

    async def _parse_pptx(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse PowerPoint files."""
        from pptx import Presentation

        prs = Presentation(io.BytesIO(content))
        elements: list[ParsedElement] = []
        full_text_parts: list[str] = []

        for slide_num, slide in enumerate(prs.slides, 1):
            slide_texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()
                    if text:
                        slide_texts.append(text)
                if shape.has_table:
                    table = shape.table
                    table_data = [[cell.text for cell in row.cells] for row in table.rows]
                    elements.append(ParsedElement(
                        type="table",
                        content=self._table_to_text(table_data),
                        page=slide_num,
                    ))

            slide_text = "\n".join(slide_texts)
            if slide_text:
                elements.append(ParsedElement(
                    type="text",
                    content=slide_text,
                    page=slide_num,
                ))
                full_text_parts.append(slide_text)

        full_text = "\n\n".join(full_text_parts)
        return elements, full_text, len(prs.slides)

    # ─── XLSX / CSV Parsers ───────────────────────────────────────────────

    async def _parse_xlsx(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse Excel files."""
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True)
        elements: list[ParsedElement] = []
        full_text_parts: list[str] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [[str(cell.value or "") for cell in row] for row in ws.iter_rows()]
            if rows:
                table_text = self._table_to_text(rows)
                elements.append(ParsedElement(
                    type="table",
                    content=table_text,
                    metadata={"sheet": sheet_name},
                ))
                full_text_parts.append(f"[Sheet: {sheet_name}]\n{table_text}")

        full_text = "\n\n".join(full_text_parts)
        return elements, full_text, len(wb.sheetnames)

    def _parse_csv(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse CSV files."""
        text = content.decode("utf-8", errors="replace")
        lines = text.splitlines()

        if not lines:
            return [], "", 0

        rows = [line.split(",") for line in lines]
        table_text = self._table_to_text(rows)
        elements = [ParsedElement(type="table", content=table_text)]

        return elements, text, 1

    # ─── Plain Text ───────────────────────────────────────────────────────

    def _parse_text(self, content: bytes) -> tuple[list[ParsedElement], str, int]:
        """Parse plain text files."""
        text = content.decode("utf-8", errors="replace")
        elements = [ParsedElement(type="text", content=text)]
        return elements, text, 1

    # ─── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _table_to_text(table: list[list[str]]) -> str:
        """Convert a 2D table list to markdown-style text."""
        if not table:
            return ""
        lines = []
        # Header row
        lines.append("| " + " | ".join(str(c) for c in table[0]) + " |")
        lines.append("|" + "|".join(" --- " for _ in table[0]) + "|")
        # Data rows
        for row in table[1:]:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)


# Singleton
_parser_instance: Optional[DocumentParser] = None


def get_parser() -> DocumentParser:
    """Return the singleton DocumentParser."""
    global _parser_instance
    if _parser_instance is None:
        _parser_instance = DocumentParser()
    return _parser_instance
