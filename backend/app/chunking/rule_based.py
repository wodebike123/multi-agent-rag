"""
Rule-based chunking strategy.

Preserves structure for code blocks, formulas, and tables.
Each special element type gets its own chunk with type-specific sizing.
"""

from __future__ import annotations

import re
from typing import Optional

from app.models.schemas import DocumentChunk, ChunkType
from app.parsing.parser import ParsedDocument, ParsedElement


class RuleBasedChunker:
    """
    Chunker that uses rules to split documents while preserving structure.

    Rules:
    - Code blocks → code chunks (larger size, no split)
    - Formulas → formula chunks (preserve LaTeX integrity)
    - Tables → table chunks (keep table as unit)
    - Headings → heading chunks (start new section)
    - Text → standard text chunks
    """

    def __init__(
        self,
        text_chunk_size: int = 512,
        text_chunk_overlap: int = 64,
        code_chunk_size: int = 1024,
    ):
        self.text_chunk_size = text_chunk_size
        self.text_chunk_overlap = text_chunk_overlap
        self.code_chunk_size = code_chunk_size

    def chunk(self, parsed_doc: ParsedDocument) -> list[DocumentChunk]:
        """
        Apply rule-based chunking to a parsed document.

        Args:
            parsed_doc: The parsed document with typed elements.

        Returns:
            List of DocumentChunk objects.
        """
        chunks: list[DocumentChunk] = []

        for elem in parsed_doc.elements:
            element_type = self._map_element_type(elem.type)

            if element_type == ChunkType.CODE:
                chunks.extend(self._chunk_code(elem, parsed_doc.document_id))
            elif element_type == ChunkType.TABLE:
                chunks.append(self._chunk_table(elem, parsed_doc.document_id))
            elif element_type == ChunkType.FORMULA:
                chunks.append(self._chunk_formula(elem, parsed_doc.document_id))
            elif element_type == ChunkType.HEADING:
                chunks.append(self._chunk_heading(elem, parsed_doc.document_id))
            else:
                chunks.extend(self._chunk_text(elem, parsed_doc.document_id))

        # Assign chunk indices
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def _map_element_type(self, elem_type: str) -> ChunkType:
        """Map parsed element type string to ChunkType enum."""
        mapping = {
            "code": ChunkType.CODE,
            "table": ChunkType.TABLE,
            "formula": ChunkType.FORMULA,
            "heading": ChunkType.HEADING,
            "list": ChunkType.LIST,
            "text": ChunkType.TEXT,
        }
        return mapping.get(elem_type, ChunkType.TEXT)

    def _chunk_code(
        self, elem: ParsedElement, doc_id: str
    ) -> list[DocumentChunk]:
        """Chunk code blocks. Large blocks are split at function/class boundaries."""
        code = elem.content
        chunks: list[DocumentChunk] = []

        if len(code) <= self.code_chunk_size:
            chunks.append(DocumentChunk(
                document_id=doc_id,
                content=code,
                chunk_type=ChunkType.CODE,
                metadata={
                    **elem.metadata,
                    "code_length": len(code),
                },
            ))
        else:
            # Split at logical boundaries (double newlines = function/class breaks)
            segments = re.split(r"\n\n(?=\S)", code)
            current = ""
            for seg in segments:
                if len(current) + len(seg) > self.code_chunk_size and current:
                    chunks.append(DocumentChunk(
                        document_id=doc_id,
                        content=current.strip(),
                        chunk_type=ChunkType.CODE,
                        metadata={**elem.metadata, "code_length": len(current)},
                    ))
                    current = seg
                else:
                    current = current + "\n\n" + seg if current else seg

            if current.strip():
                chunks.append(DocumentChunk(
                    document_id=doc_id,
                    content=current.strip(),
                    chunk_type=ChunkType.CODE,
                    metadata={**elem.metadata, "code_length": len(current)},
                ))

        return chunks

    def _chunk_table(
        self, elem: ParsedElement, doc_id: str
    ) -> DocumentChunk:
        """Create a dedicated table chunk (keep table as single unit)."""
        return DocumentChunk(
            document_id=doc_id,
            content=elem.content,
            chunk_type=ChunkType.TABLE,
            metadata={
                **elem.metadata,
                "table_size": len(elem.content),
            },
        )

    def _chunk_formula(
        self, elem: ParsedElement, doc_id: str
    ) -> DocumentChunk:
        """Create a dedicated formula chunk (preserve LaTeX)."""
        return DocumentChunk(
            document_id=doc_id,
            content=elem.content,
            chunk_type=ChunkType.FORMULA,
            metadata={
                **elem.metadata,
                "is_latex": "$" in elem.content or "\\" in elem.content,
            },
        )

    def _chunk_heading(
        self, elem: ParsedElement, doc_id: str
    ) -> DocumentChunk:
        """Create a heading chunk."""
        return DocumentChunk(
            document_id=doc_id,
            content=elem.content,
            chunk_type=ChunkType.HEADING,
            metadata={
                **elem.metadata,
                "level": elem.content.count("#") if elem.content.startswith("#") else 1,
            },
        )

    def _chunk_text(
        self, elem: ParsedElement, doc_id: str
    ) -> list[DocumentChunk]:
        """Split text into overlapping chunks of configured size."""
        text = elem.content
        chunks: list[DocumentChunk] = []

        if len(text) <= self.text_chunk_size:
            chunks.append(DocumentChunk(
                document_id=doc_id,
                content=text,
                chunk_type=ChunkType.TEXT,
                metadata={**elem.metadata},
            ))
            return chunks

        # Sentence-aware splitting
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        current_chunk = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) > self.text_chunk_size and current_chunk:
                chunks.append(DocumentChunk(
                    document_id=doc_id,
                    content=current_chunk.strip(),
                    chunk_type=ChunkType.TEXT,
                    metadata={**elem.metadata},
                ))
                # Overlap: keep tail of previous chunk
                overlap_tail = current_chunk[-self.text_chunk_overlap:]
                current_chunk = overlap_tail + " " + sentence if overlap_tail else sentence
            else:
                current_chunk = f"{current_chunk} {sentence}" if current_chunk else sentence

        if current_chunk.strip():
            chunks.append(DocumentChunk(
                document_id=doc_id,
                content=current_chunk.strip(),
                chunk_type=ChunkType.TEXT,
                metadata={**elem.metadata},
            ))

        return chunks
