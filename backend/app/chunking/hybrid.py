"""
Hybrid chunking: combines rule-based and semantic chunking.

Strategy:
1. Parse document into structured elements (rule-based types: code/table/formula/heading/text).
2. Apply rule-based chunking to preserve special elements.
3. Apply semantic chunking to long text sections for better topic coherence.
4. Merge chunks maintaining element-type boundaries.
"""

from __future__ import annotations

from typing import Optional, Callable

from loguru import logger

from app.models.schemas import DocumentChunk, ChunkType
from app.parsing.parser import ParsedDocument
from app.chunking.rule_based import RuleBasedChunker
from app.chunking.semantic import SemanticChunker


class HybridChunker:
    """
    Hybrid chunking that preserves code/table/formula structure while
    applying semantic boundaries to narrative text.
    """

    def __init__(
        self,
        embedding_fn: Optional[Callable] = None,
        text_chunk_size: int = 512,
        text_chunk_overlap: int = 64,
        code_chunk_size: int = 1024,
        semantic_threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1024,
    ):
        self.rule_chunker = RuleBasedChunker(
            text_chunk_size=text_chunk_size,
            text_chunk_overlap=text_chunk_overlap,
            code_chunk_size=code_chunk_size,
        )
        self.semantic_chunker = SemanticChunker(
            embedding_fn=embedding_fn,
            similarity_threshold=semantic_threshold,
            min_chunk_size=min_chunk_size,
            max_chunk_size=max_chunk_size,
        )
        self.embedding_fn = embedding_fn

    async def chunk(self, parsed_doc: ParsedDocument) -> list[DocumentChunk]:
        """
        Apply hybrid chunking.

        Steps:
        1. Use rule-based chunking to get initial chunks with structure preservation.
        2. For TEXT chunks that exceed max size, re-chunk with semantic boundaries.
        3. Reorder and label all chunks.

        Args:
            parsed_doc: Parsed document from DocumentParser.

        Returns:
            List of DocumentChunk objects.
        """
        logger.info(
            f"Hybrid chunking: {parsed_doc.filename} "
            f"({len(parsed_doc.elements)} elements)"
        )

        # Step 1: Rule-based chunking
        rule_chunks = self.rule_chunker.chunk(parsed_doc)

        # Step 2: Re-chunk large TEXT chunks semantically
        final_chunks: list[DocumentChunk] = []
        for chunk in rule_chunks:
            if chunk.chunk_type == ChunkType.TEXT and len(chunk.content) > 800:
                # Apply semantic chunking on large text blocks
                try:
                    semantic_chunks = await self.semantic_chunker.chunk(
                        chunk.content,
                        chunk.document_id,
                    )
                    # Transfer metadata from parent chunk
                    for sc in semantic_chunks:
                        sc.metadata["parent_chunking"] = "rule_based"
                        sc.metadata.update({
                            k: v for k, v in chunk.metadata.items()
                            if k not in sc.metadata
                        })
                        sc.page_number = chunk.page_number
                        sc.section_title = chunk.section_title
                    final_chunks.extend(semantic_chunks)
                except Exception as e:
                    logger.warning(f"Semantic chunking failed for segment: {e}")
                    final_chunks.append(chunk)
            else:
                # Code, table, formula, heading, and small text → keep as-is
                chunk.metadata["chunking_method"] = "rule_based"
                final_chunks.append(chunk)

        # Step 3: Index and label
        for i, chunk in enumerate(final_chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chunks"] = len(final_chunks)
            chunk.metadata["chunking_strategy"] = "hybrid"

        # Summary statistics
        type_counts = {}
        for chunk in final_chunks:
            t = chunk.chunk_type.value
            type_counts[t] = type_counts.get(t, 0) + 1

        logger.info(
            f"Produced {len(final_chunks)} chunks: {type_counts}"
        )

        return final_chunks
