"""OpenSearch query builder from extracted intents and entities."""

from dataclasses import dataclass
from typing import Optional

from ..pipeline.entity_extractor import Entity
from .schema import SchemaConfig


@dataclass
class EntityGroup:
    """Groups an entity with its associated operators."""
    
    bool_op: str  # AND, OR, NOT (default: AND)
    comp_op: str  # EQ, NEQ, GT, LT, GTE, LTE (default: EQ)
    entity: Entity


class QueryBuilder:
    """
    Builds OpenSearch queries from intents and entities.
    
    Supports:
    - Multiple entities with AND/OR/NOT boolean operators
    - Comparison operators (=, !=, <, >, <=, >=)
    - Time range filters
    - Count and aggregation queries
    """

    def __init__(self, schema: Optional[SchemaConfig] = None):
        """
        Initialize the query builder.

        Args:
            schema: Schema configuration for field mappings
        """
        self.schema = schema or SchemaConfig()

    def build(self, intent: str, entities: list[Entity]) -> dict:
        """
        Build OpenSearch query from intent and entities.

        Args:
            intent: Query intent (SEARCH, COUNT, AGGREGATE, STATUS)
            entities: List of extracted entities

        Returns:
            OpenSearch query dictionary
        """
        # Group entities with their operators
        groups = self._group_entities_with_operators(entities)
        
        # Extract resource types for index selection
        resource_types = self._extract_resource_types(entities)
        
        # Build base query
        if intent == "SEARCH":
            return self._build_search_query(groups, resource_types)
        elif intent == "COUNT":
            return self._build_count_query(groups, resource_types)
        elif intent == "AGGREGATE":
            return self._build_aggregate_query(groups, resource_types, entities)
        elif intent == "STATUS":
            return self._build_status_query(groups, resource_types, entities)
        else:
            # Default to search
            return self._build_search_query(groups, resource_types)

    def _group_entities_with_operators(self, entities: list[Entity]) -> list[EntityGroup]:
        """
        Group entities with their preceding boolean and comparison operators.
        
        Processes entities in order, tracking operator state.
        """
        groups = []
        current_bool_op = "AND"  # Default boolean operator
        
        for entity in entities:
            if entity.type == "BOOL_OP":
                # Update current boolean operator
                current_bool_op = entity.normalized_value or entity.value.upper()
            elif entity.type == "COMP_OP":
                # Comparison operators are handled via entity.comp_op
                continue
            elif entity.type in ("RESOURCE_TYPE",):
                # Resource types don't need grouping, they affect index selection
                continue
            else:
                # Create group for this entity
                groups.append(EntityGroup(
                    bool_op=current_bool_op,
                    comp_op=entity.comp_op,
                    entity=entity,
                ))
                # Reset to AND after using NOT
                if current_bool_op == "NOT":
                    current_bool_op = "AND"
        
        return groups

    def _extract_resource_types(self, entities: list[Entity]) -> list[str]:
        """Extract resource types from entities."""
        types = []
        for entity in entities:
            if entity.type == "RESOURCE_TYPE":
                normalized = entity.normalized_value or self.schema.get_resource_type(entity.value)
                if normalized and normalized not in types:
                    types.append(normalized)
        
        # Default to all types if none specified
        if not types:
            types = self.schema.get_all_resource_types()
        
        return types

    def _build_search_query(
        self,
        groups: list[EntityGroup],
        resource_types: list[str],
    ) -> dict:
        """Build a search query."""
        indices = self.schema.get_indices(resource_types)
        bool_query = self._build_bool_query(groups, resource_types)
        
        query = {
            "index": indices[0] if len(indices) == 1 else indices,
            "body": {
                "query": bool_query,
            },
        }
        
        return query

    def _build_count_query(
        self,
        groups: list[EntityGroup],
        resource_types: list[str],
    ) -> dict:
        """Build a count query."""
        query = self._build_search_query(groups, resource_types)
        query["body"]["size"] = 0
        query["body"]["track_total_hits"] = True
        return query

    def _build_aggregate_query(
        self,
        groups: list[EntityGroup],
        resource_types: list[str],
        entities: list[Entity],
    ) -> dict:
        """Build an aggregation query."""
        query = self._build_count_query(groups, resource_types)
        
        # Find field to aggregate by
        agg_field = None
        for entity in entities:
            if entity.type == "FIELD_NAME":
                agg_field = entity.normalized_value or entity.value
                break
        
        # Default to status aggregation
        if not agg_field:
            agg_field = "status"
        
        # Get field path
        field_path = self.schema.get_common_field(agg_field, resource_types)
        
        query["body"]["aggs"] = {
            f"by_{agg_field}": {
                "terms": {
                    "field": field_path,
                    "size": 100,
                }
            }
        }
        
        return query

    def _build_status_query(
        self,
        groups: list[EntityGroup],
        resource_types: list[str],
        entities: list[Entity],
    ) -> dict:
        """Build a query for specific resource status."""
        # Find resource ID
        resource_id = None
        for entity in entities:
            if entity.type == "RESOURCE_ID":
                resource_id = entity.normalized_value or entity.value
                break
        
        if resource_id:
            # Add ID filter to groups
            id_entity = Entity(
                type="RESOURCE_ID",
                value=resource_id,
                position=0,
                normalized_value=resource_id,
            )
            groups.append(EntityGroup(
                bool_op="AND",
                comp_op="EQ",
                entity=id_entity,
            ))
        
        query = self._build_search_query(groups, resource_types)
        query["body"]["size"] = 1
        query["body"]["_source"] = ["status", "name", "id"]
        
        return query

    def _build_bool_query(
        self,
        groups: list[EntityGroup],
        resource_types: list[str],
    ) -> dict:
        """
        Build OpenSearch bool query from entity groups.
        
        Maps:
        - AND + EQ -> must
        - OR -> should
        - NOT or NEQ -> must_not
        - GT/LT/GTE/LTE -> range queries
        """
        must_clauses = []
        should_clauses = []
        must_not_clauses = []
        
        for group in groups:
            clause = self._build_clause(group.entity, group.comp_op, resource_types)
            if clause is None:
                continue
            
            # Route to appropriate bool section
            if group.bool_op == "NOT" or group.comp_op == "NEQ":
                must_not_clauses.append(clause)
            elif group.bool_op == "OR":
                should_clauses.append(clause)
            else:  # AND or default
                must_clauses.append(clause)
        
        # Build bool query
        bool_query = {"bool": {}}
        
        if must_clauses:
            bool_query["bool"]["must"] = must_clauses
        
        if should_clauses:
            bool_query["bool"]["should"] = should_clauses
            # Require at least one should match if no must clauses
            if not must_clauses:
                bool_query["bool"]["minimum_should_match"] = 1
        
        if must_not_clauses:
            bool_query["bool"]["must_not"] = must_not_clauses
        
        # Handle empty query
        if not bool_query["bool"]:
            bool_query = {"match_all": {}}
        
        return bool_query

    def _build_clause(
        self,
        entity: Entity,
        comp_op: str,
        resource_types: list[str],
    ) -> Optional[dict]:
        """
        Build a single query clause for an entity.

        Args:
            entity: The entity to build clause for
            comp_op: Comparison operator (EQ, NEQ, GT, LT, GTE, LTE)
            resource_types: Active resource types for field resolution

        Returns:
            OpenSearch query clause or None
        """
        entity_type = entity.type
        value = entity.normalized_value if entity.normalized_value is not None else entity.value
        
        if entity_type == "STATUS":
            field = self.schema.get_common_field("status", resource_types)
            normalized_status = self.schema.normalize_status(str(value))
            
            if comp_op in ("GT", "LT", "GTE", "LTE"):
                # Range doesn't make sense for status
                return {"term": {field: normalized_status}}
            else:
                return {"term": {field: normalized_status}}
        
        elif entity_type == "TAG":
            field = self.schema.get_common_field("tags", resource_types)
            return {"term": {field: value}}
        
        elif entity_type == "RESOURCE_ID":
            # Try both id and name fields
            id_field = self.schema.get_common_field("id", resource_types)
            name_field = self.schema.get_common_field("name", resource_types)
            
            return {
                "bool": {
                    "should": [
                        {"term": {id_field: value}},
                        {"term": {name_field: value}},
                    ],
                    "minimum_should_match": 1,
                }
            }
        
        elif entity_type == "TIME_RANGE":
            timestamp_field = self.schema.get_timestamp_field()
            # Value should be like "now-1h"
            return {"range": {timestamp_field: {"gte": value}}}
        
        elif entity_type == "NUMBER":
            # Number needs a field to apply to - check previous entities
            # This is handled by field_name + number combination
            # For now, skip standalone numbers
            return None
        
        elif entity_type == "FIELD_NAME":
            # Field names are used with numbers for range queries
            # This is handled in combination with NUMBER entities
            return None
        
        return None

    def build_field_range_clause(
        self,
        field_name: str,
        comp_op: str,
        value: float,
        resource_types: list[str],
    ) -> dict:
        """
        Build a range clause for field comparison.

        Args:
            field_name: Field to compare
            comp_op: Comparison operator
            value: Numeric value
            resource_types: Resource types for field resolution

        Returns:
            Range query clause
        """
        field_path = self.schema.get_common_field(field_name, resource_types)
        
        op_map = {
            "GT": "gt",
            "LT": "lt",
            "GTE": "gte",
            "LTE": "lte",
            "EQ": None,  # Use term query
        }
        
        range_op = op_map.get(comp_op)
        
        if range_op:
            return {"range": {field_path: {range_op: value}}}
        else:
            return {"term": {field_path: value}}


def build_query(
    intent: str,
    entities: list[Entity],
    schema_config_path: Optional[str] = None,
) -> dict:
    """
    Convenience function to build OpenSearch query.

    Args:
        intent: Query intent
        entities: Extracted entities
        schema_config_path: Path to schema configuration

    Returns:
        OpenSearch query dictionary
    """
    schema = SchemaConfig(schema_config_path)
    builder = QueryBuilder(schema)
    return builder.build(intent, entities)
