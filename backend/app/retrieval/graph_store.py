"""
Neo4j knowledge graph integration.

Stores entities and relations for graph-based retrieval.
Supports entity linking, path traversal, and subgraph extraction.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable, AuthError
from loguru import logger

from app.config import get_settings
from app.models.schemas import (
    KnowledgeEntity,
    KnowledgeRelation,
    DocumentChunk,
    RetrievalResult,
    RetrievalSource,
)


class Neo4jGraphStore:
    """
    Neo4j graph database wrapper for knowledge graph retrieval.

    Schema:
    - Nodes: Entity, Document, Chunk
    - Relations: RELATES_TO, CITED_IN, APPEARS_IN, DEPENDS_ON, etc.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        settings = get_settings()
        self.uri = uri or settings.neo4j.uri
        self.user = user or settings.neo4j.user
        self.password = password or settings.neo4j.password
        self._driver: Optional[Driver] = None

    @property
    def driver(self) -> Driver:
        """Lazy-init Neo4j driver."""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                max_connection_lifetime=3600,
            )
        return self._driver

    async def ensure_schema(self) -> None:
        """Create constraints and indexes."""
        constraints = [
            "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
        ]
        indexes = [
            "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
            "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)",
        ]

        async with self.driver.session() as session:
            for constraint in constraints:
                try:
                    await session.run(constraint)
                except Exception:
                    pass  # Already exists
            for index in indexes:
                try:
                    await session.run(index)
                except Exception:
                    pass

        logger.debug("Neo4j schema ensured")

    async def upsert_entities(
        self,
        entities: list[KnowledgeEntity],
        document_id: str,
    ) -> int:
        """
        Merge entities into the graph and link them to their source document.

        Returns count of entities upserted.
        """
        await self.ensure_schema()

        cypher = """
        MERGE (e:Entity {entity_id: $entity_id})
        ON CREATE SET
            e.name = $name,
            e.entity_type = $entity_type,
            e.created_at = datetime(),
            e.source_chunk_ids = $source_chunk_ids
        ON MATCH SET
            e.source_chunk_ids = apoc.coll.union(e.source_chunk_ids, $source_chunk_ids)
        WITH e
        MERGE (d:Document {document_id: $document_id})
        ON CREATE SET d.name = $document_id
        MERGE (d)-[:CONTAINS_ENTITY]->(e)
        SET e += $properties
        RETURN e.entity_id
        """

        count = 0
        async with self.driver.session() as session:
            for entity in entities:
                try:
                    await session.run(
                        cypher,
                        entity_id=entity.entity_id,
                        name=entity.name,
                        entity_type=entity.entity_type,
                        source_chunk_ids=entity.source_chunk_ids,
                        document_id=document_id,
                        properties=entity.properties,
                    )
                    count += 1
                except Exception as e:
                    logger.warning(f"Failed to upsert entity {entity.name}: {e}")

        logger.info(f"Upserted {count} entities for document {document_id}")
        return count

    async def upsert_relations(self, relations: list[KnowledgeRelation]) -> int:
        """
        Create relations between entities in the graph.

        Returns count of relations created.
        """
        cypher = """
        MATCH (a:Entity {name: $source_name})
        MATCH (b:Entity {name: $target_name})
        MERGE (a)-[r:RELATES_TO {type: $rel_type}]->(b)
        ON CREATE SET r.weight = $weight, r.created_at = datetime()
        ON MATCH SET r.weight = (r.weight + $weight) / 2
        RETURN r
        """

        count = 0
        async with self.driver.session() as session:
            for rel in relations:
                try:
                    result = await session.run(
                        cypher,
                        source_name=rel.source_entity_id,
                        target_name=rel.target_entity_id,
                        rel_type=rel.relation_type,
                        weight=rel.weight,
                    )
                    if await result.single():
                        count += 1
                except Exception as e:
                    logger.warning(f"Failed to upsert relation {rel.source_entity_id}->{rel.target_entity_id}: {e}")

        logger.info(f"Upserted {count} relations")
        return count

    async def link_chunks_to_entities(
        self,
        chunks: list[DocumentChunk],
        entities: list[KnowledgeEntity],
    ) -> int:
        """Link document chunks to their extracted entities (based on name overlap)."""
        count = 0
        cypher = """
        MATCH (e:Entity {entity_id: $entity_id})
        MERGE (c:Chunk {chunk_id: $chunk_id})
        ON CREATE SET c.content = $content, c.document_id = $document_id
        MERGE (c)-[:MENTIONS]->(e)
        """

        async with self.driver.session() as session:
            for entity in entities:
                entity_name_lower = entity.name.lower()
                for chunk in chunks:
                    if entity_name_lower in chunk.content.lower():
                        try:
                            await session.run(
                                cypher,
                                entity_id=entity.entity_id,
                                chunk_id=chunk.chunk_id,
                                content=chunk.content[:2000],
                                document_id=chunk.document_id,
                            )
                            count += 1
                        except Exception:
                            pass

        logger.info(f"Linked {count} chunk-entity pairs")
        return count

    async def search(
        self,
        query: str,
        top_k: int = 100,
        score_threshold: float = 0.7,
        **kwargs,
    ) -> list[RetrievalResult]:
        """
        Graph-based retrieval: find entities matching the query and traverse
        to get related chunks.

        Strategy:
        1. Full-text search on entity names.
        2. Traverse outgoing relations to find related entities.
        3. Collect chunks linked to found entities.
        4. Rank by entity match score + relation weights.
        """
        t0 = time.perf_counter()

        cypher = """
        // Step 1: Match entities by name (fuzzy / fulltext)
        CALL db.index.fulltext.queryNodes('entity_name', $query)
        YIELD node AS entity, score AS entityScore
        WHERE entityScore > $scoreThreshold

        // Step 2: Collect connected entities via relations
        OPTIONAL MATCH (entity)-[r:RELATES_TO]-(related:Entity)
        WITH entity, entityScore, collect(DISTINCT {
            name: related.name,
            type: related.entity_type,
            weight: r.weight
        }) AS relatedEntities

        // Step 3: Get chunks that mention these entities
        MATCH (c:Chunk)-[:MENTIONS]->(entity)
        WITH entity, entityScore, relatedEntities, c
        RETURN
            c.chunk_id AS chunkId,
            c.content AS content,
            c.document_id AS documentId,
            entity.name AS entityName,
            entity.entity_type AS entityType,
            entityScore AS score,
            relatedEntities
        ORDER BY entityScore DESC
        LIMIT $topK
        """

        results: list[RetrievalResult] = []
        try:
            async with self.driver.session() as session:
                cursor = await session.run(
                    cypher,
                    query=query,
                    topK=top_k,
                    scoreThreshold=score_threshold,
                )
                async for record in cursor:
                    results.append(RetrievalResult(
                        chunk_id=record.get("chunkId", ""),
                        document_id=record.get("documentId", ""),
                        content=record.get("content", "")[:2000],
                        score=float(record.get("score", 0.0)),
                        source=RetrievalSource.GRAPH,
                        metadata={
                            "entity_name": record.get("entityName"),
                            "entity_type": record.get("entityType"),
                            "related_entities": record.get("relatedEntities", []),
                        },
                    ))
        except (ServiceUnavailable, AuthError) as e:
            logger.error(f"Neo4j search failed: {e}")
            return []
        except Exception as e:
            logger.warning(f"Neo4j search degraded: {e}")
            # Fallback: simple entity name matching via basic query
            return await self._fallback_search(query, top_k, score_threshold)

        latency = (time.perf_counter() - t0) * 1000
        logger.debug(f"Neo4j graph search: {len(results)} results in {latency:.1f}ms")
        return results

    async def _fallback_search(
        self, query: str, top_k: int, score_threshold: float
    ) -> list[RetrievalResult]:
        """Fallback: basic entity name search without fulltext index."""
        cypher = """
        MATCH (e:Entity)
        WHERE e.name CONTAINS $query OR toLower(e.name) CONTAINS toLower($query)
        MATCH (c:Chunk)-[:MENTIONS]->(e)
        RETURN c.chunk_id AS chunkId, c.content AS content, c.document_id AS documentId,
               e.name AS entityName, e.entity_type AS entityType, 0.5 AS score
        LIMIT $topK
        """
        results: list[RetrievalResult] = []
        try:
            async with self.driver.session() as session:
                cursor = await session.run(cypher, query=query, topK=top_k)
                async for record in cursor:
                    results.append(RetrievalResult(
                        chunk_id=record.get("chunkId", ""),
                        document_id=record.get("documentId", ""),
                        content=record.get("content", "")[:2000],
                        score=float(record.get("score", 0.5)),
                        source=RetrievalSource.GRAPH,
                        metadata={
                            "entity_name": record.get("entityName"),
                            "entity_type": record.get("entityType"),
                        },
                    ))
        except Exception as e:
            logger.error(f"Neo4j fallback search also failed: {e}")

        return results

    async def delete_document(self, document_id: str) -> int:
        """Remove a document and its orphaned entities from the graph."""
        cypher = """
        MATCH (d:Document {document_id: $document_id})
        OPTIONAL MATCH (d)-[:CONTAINS_ENTITY]->(e:Entity)
        DETACH DELETE d, e
        """
        async with self.driver.session() as session:
            result = await session.run(cypher, document_id=document_id)
            summary = await result.consume()
            return summary.counters.nodes_deleted

    async def health_check(self) -> dict:
        """Check Neo4j connectivity."""
        try:
            async with self.driver.session() as session:
                await session.run("RETURN 1")
            return {"status": "healthy", "uri": self.uri}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


# Singleton
_store_instance: Optional[Neo4jGraphStore] = None


def get_graph_store() -> Neo4jGraphStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = Neo4jGraphStore()
    return _store_instance
