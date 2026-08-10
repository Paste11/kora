from __future__ import annotations

from typing import Any

from core.audit_log import AuditLog
from knowledge.graph import KnowledgeGraph


class KnowledgeManager:
    def __init__(
        self,
        graph: KnowledgeGraph | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self.graph = graph or KnowledgeGraph()
        self.audit = audit_log or AuditLog()

    def add_entity(
        self,
        name: str,
        entity_type: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entity = self.graph.add_entity(
            name=name,
            entity_type=entity_type,
            description=description,
            metadata=metadata,
        )

        self.audit.record(
            action="add_entity",
            status="completed",
            module="knowledge",
            details={
                "entity_id": entity["id"],
                "name": entity["name"],
                "entity_type": entity["entity_type"],
            },
        )

        return entity

    def connect(
        self,
        source_name: str,
        relationship_type: str,
        target_name: str,
        # None means "link to whatever entity already has this name",
        # which is what a caller who names a thing without typing it
        # almost always intends. See KnowledgeGraph._entity_for_link.
        source_type: str | None = None,
        target_type: str | None = None,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        relationship = self.graph.add_relationship(
            source_name=source_name,
            relationship_type=relationship_type,
            target_name=target_name,
            source_type=source_type,
            target_type=target_type,
            confidence=confidence,
            metadata=metadata,
        )

        self.audit.record(
            action="add_relationship",
            status="completed",
            module="knowledge",
            details={
                "relationship_id": relationship["id"],
                "source": relationship["source_name"],
                "relationship_type": (
                    relationship["relationship_type"]
                ),
                "target": relationship["target_name"],
            },
        )

        return relationship

    def search(
        self,
        query: str,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        results = self.graph.search_entities(
            query=query,
            entity_type=entity_type,
            limit=limit,
        )

        self.audit.record(
            action="search_knowledge",
            status="completed",
            module="knowledge",
            details={
                "query": query,
                "results": len(results),
            },
        )

        return results

    def related(
        self,
        entity_name: str,
        relationship_type: str | None = None,
        direction: str = "outgoing",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        results = self.graph.related_to(
            entity_name=entity_name,
            relationship_type=relationship_type,
            direction=direction,
            limit=limit,
        )

        self.audit.record(
            action="recall_relationships",
            status="completed",
            module="knowledge",
            details={
                "entity_name": entity_name,
                "relationship_type": relationship_type,
                "direction": direction,
                "results": len(results),
            },
        )

        return results

    def entity_count(self) -> int:
        return self.graph.count_entities()

    def relationship_count(self) -> int:
        return self.graph.count_relationships()