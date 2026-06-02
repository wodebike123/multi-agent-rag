"""
Knowledge extraction from parsed documents.

Extracts entities and relations for the Neo4j knowledge graph.
Uses LLM-assisted extraction with structured output parsing.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from loguru import logger

from app.models.schemas import (
    ParsedDocument,
    KnowledgeEntity,
    KnowledgeRelation,
    DocumentChunk,
)


class KnowledgeExtractor:
    """
    Extracts entities and relations from document chunks.

    Supports:
    - Named entity recognition (via LLM)
    - Code entity extraction (classes, functions, variables)
    - Formula entity extraction
    - Relation extraction between entities
    - Key concept extraction
    """

    # Prompt for LLM-based entity extraction
    ENTITY_EXTRACTION_PROMPT = """Extract key entities and their relations from the document text below.

Output a JSON object with "entities" and "relations" arrays.

Entity format:
  {{"name": "entity name", "type": "concept|person|technology|code_class|code_function|formula|dataset|metric|other", "properties": {{"description": "..."}} }}

Relation format:
  {{"source": "entity name A", "target": "entity name B", "type": "relates_to|cites|depends_on|implements|uses|defines|derives_from|compares_to", "weight": 0.0-1.0 }}

Rules:
- Extract 5-15 meaningful entities. Skip generic terms.
- For code: extract class names, function signatures, important variables.
- For formulas: extract the formula name (e.g., "Bayes Theorem") and key variables.
- Relations should be directional and meaningful.
- Weight represents confidence/importance (0.5 = uncertain, 1.0 = certain).

Document text:
{text}

Output ONLY valid JSON, no explanation:"""

    def __init__(self, llm_service=None):
        self._llm = llm_service

    async def extract_from_chunks(
        self,
        chunks: list[DocumentChunk],
        document_id: str,
    ) -> tuple[list[KnowledgeEntity], list[KnowledgeRelation]]:
        """
        Extract entities and relations from a list of chunks.

        Args:
            chunks: Document chunks to process.
            document_id: Parent document identifier.

        Returns:
            Tuple of (entities, relations).
        """
        all_entities: list[KnowledgeEntity] = []
        all_relations: list[KnowledgeRelation] = []
        seen_entity_names: set[str] = set()

        # Group chunks by type for specialized extraction
        code_chunks = [c for c in chunks if c.chunk_type.value == "code"]
        formula_chunks = [c for c in chunks if c.chunk_type.value == "formula"]
        text_chunks = [c for c in chunks if c.chunk_type.value in ("text", "heading")]

        # 1. Rule-based extraction from code chunks
        for chunk in code_chunks:
            entities = self._extract_code_entities(chunk)
            for entity in entities:
                if entity.name not in seen_entity_names:
                    all_entities.append(entity)
                    seen_entity_names.add(entity.name)

        # 2. Rule-based extraction from formula chunks
        for chunk in formula_chunks:
            entities = self._extract_formula_entities(chunk)
            for entity in entities:
                if entity.name not in seen_entity_names:
                    all_entities.append(entity)
                    seen_entity_names.add(entity.name)

        # 3. LLM-assisted extraction from text chunks (batched)
        if text_chunks and self._llm:
            combined_text = "\n\n".join(c.content for c in text_chunks[:20])
            try:
                entities, relations = await self._llm_extract(combined_text)
                for entity in entities:
                    if entity.name not in seen_entity_names:
                        all_entities.append(entity)
                        seen_entity_names.add(entity.name)
                all_relations.extend(relations)
            except Exception as e:
                logger.warning(f"LLM extraction failed: {e}, falling back to rule-based")
                # Fallback: rule-based key concept extraction
                entities, relations = self._rule_extract_concepts(text_chunks)
                for entity in entities:
                    if entity.name not in seen_entity_names:
                        all_entities.append(entity)
                        seen_entity_names.add(entity.name)
                all_relations.extend(relations)
        elif text_chunks:
            # No LLM available, use rule-based
            entities, relations = self._rule_extract_concepts(text_chunks)
            for entity in entities:
                if entity.name not in seen_entity_names:
                    all_entities.append(entity)
                    seen_entity_names.add(entity.name)
            all_relations.extend(relations)

        # Set source chunk IDs on entities
        for entity in all_entities:
            entity.source_chunk_ids = [chunk.chunk_id for chunk in chunks]

        logger.info(
            f"Extracted {len(all_entities)} entities and "
            f"{len(all_relations)} relations from {document_id}"
        )
        return all_entities, all_relations

    def _extract_code_entities(self, chunk: DocumentChunk) -> list[KnowledgeEntity]:
        """Rule-based extraction of code entities."""
        import re

        entities: list[KnowledgeEntity] = []

        # Python class: class ClassName
        class_matches = re.findall(r"(?:^|\n)class\s+(\w+)", chunk.content)
        for name in class_matches:
            entities.append(KnowledgeEntity(
                name=name,
                entity_type="code_class",
                properties={"language": "python", "source_chunk_id": chunk.chunk_id},
            ))

        # Python function: def function_name
        func_matches = re.findall(r"(?:^|\n)def\s+(\w+)", chunk.content)
        for name in func_matches[:20]:
            entities.append(KnowledgeEntity(
                name=name,
                entity_type="code_function",
                properties={"language": "python", "source_chunk_id": chunk.chunk_id},
            ))

        # JS/TS: function name, const name = () =>
        js_func = re.findall(
            r"(?:function\s+(\w+)|const\s+(\w+)\s*=\s*(?:\(|[a-z]+ =>))",
            chunk.content,
        )
        for g1, g2 in js_func:
            name = g1 or g2
            if name:
                entities.append(KnowledgeEntity(
                    name=name,
                    entity_type="code_function",
                    properties={"language": "javascript/typescript"},
                ))

        return entities

    def _extract_formula_entities(self, chunk: DocumentChunk) -> list[KnowledgeEntity]:
        """Rule-based extraction of formula entities."""
        import re

        entities: list[KnowledgeEntity] = []

        # Look for formula names: "Bayes' Theorem:", "E = mc²", named equations
        # Match LaTeX label patterns
        label_matches = re.findall(r"\\label\{([^}]+)\}", chunk.content)
        for label in label_matches:
            entities.append(KnowledgeEntity(
                name=label,
                entity_type="formula",
                properties={"latex_label": label},
            ))

        # Match equation environment names
        # Also look for variable definitions
        var_matches = re.findall(
            r"where\s+\$?([A-Za-z_]\w*)\$?\s*(?:is|denotes|represents)",
            chunk.content,
        )
        for var_name in var_matches[:10]:
            entities.append(KnowledgeEntity(
                name=var_name,
                entity_type="formula",
                properties={"role": "variable"},
            ))

        return entities

    async def _llm_extract(
        self, text: str
    ) -> tuple[list[KnowledgeEntity], list[KnowledgeRelation]]:
        """Use LLM to extract entities and relations from text."""
        prompt = self.ENTITY_EXTRACTION_PROMPT.format(text=text[:8000])

        response = await self._llm.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=2000,
        )

        # Parse JSON response
        try:
            # Strip markdown code fences if present
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]

            data = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM extraction response as JSON")
            return [], []

        entities = []
        for ent_data in data.get("entities", []):
            entities.append(KnowledgeEntity(
                name=ent_data["name"],
                entity_type=ent_data.get("type", "concept"),
                properties=ent_data.get("properties", {}),
            ))

        relations = []
        for rel_data in data.get("relations", []):
            relations.append(KnowledgeRelation(
                source_entity_id=rel_data["source"],
                target_entity_id=rel_data["target"],
                relation_type=rel_data.get("type", "relates_to"),
                weight=rel_data.get("weight", 0.5),
            ))

        return entities, relations

    def _rule_extract_concepts(
        self, text_chunks: list[DocumentChunk]
    ) -> tuple[list[KnowledgeEntity], list[KnowledgeRelation]]:
        """Rule-based key concept extraction (fallback when LLM unavailable)."""
        import re
        from collections import Counter

        entities: list[KnowledgeEntity] = []
        combined = " ".join(c.content for c in text_chunks)
        words = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b", combined)
        word_counts = Counter(words)

        # Top capitalized phrases as concepts
        for phrase, count in word_counts.most_common(20):
            if count >= 2 and len(phrase) > 5:
                entities.append(KnowledgeEntity(
                    name=phrase,
                    entity_type="concept",
                    properties={"frequency": count},
                ))

        # Generate simple co-occurrence relations
        relations: list[KnowledgeRelation] = []
        entity_names = [e.name for e in entities]
        for i in range(len(entity_names)):
            for j in range(i + 1, min(i + 4, len(entity_names))):
                relations.append(KnowledgeRelation(
                    source_entity_id=entity_names[i],
                    target_entity_id=entity_names[j],
                    relation_type="co_occurs_with",
                    weight=0.3,
                ))

        return entities, relations
