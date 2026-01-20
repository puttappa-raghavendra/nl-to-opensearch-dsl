"""OpenSearch query templates for common patterns."""

from typing import Optional


class QueryTemplates:
    """Pre-built OpenSearch query templates for common patterns."""

    @staticmethod
    def match_all() -> dict:
        """Match all documents."""
        return {"match_all": {}}

    @staticmethod
    def term_query(field: str, value: str) -> dict:
        """Exact term match."""
        return {"term": {field: value}}

    @staticmethod
    def terms_query(field: str, values: list[str]) -> dict:
        """Match any of the terms."""
        return {"terms": {field: values}}

    @staticmethod
    def range_query(
        field: str,
        gte: Optional[float] = None,
        gt: Optional[float] = None,
        lte: Optional[float] = None,
        lt: Optional[float] = None,
    ) -> dict:
        """Range query for numeric/date fields."""
        range_params = {}
        if gte is not None:
            range_params["gte"] = gte
        if gt is not None:
            range_params["gt"] = gt
        if lte is not None:
            range_params["lte"] = lte
        if lt is not None:
            range_params["lt"] = lt
        return {"range": {field: range_params}}

    @staticmethod
    def time_range_query(
        field: str = "@timestamp",
        time_expr: str = "now-1h",
    ) -> dict:
        """Time-based range query."""
        return {"range": {field: {"gte": time_expr}}}

    @staticmethod
    def bool_query(
        must: Optional[list] = None,
        should: Optional[list] = None,
        must_not: Optional[list] = None,
        minimum_should_match: Optional[int] = None,
    ) -> dict:
        """Boolean query combining clauses."""
        query = {"bool": {}}
        
        if must:
            query["bool"]["must"] = must
        if should:
            query["bool"]["should"] = should
            if minimum_should_match is not None:
                query["bool"]["minimum_should_match"] = minimum_should_match
            elif not must:
                query["bool"]["minimum_should_match"] = 1
        if must_not:
            query["bool"]["must_not"] = must_not
        
        return query

    @staticmethod
    def search_body(
        query: dict,
        size: int = 10,
        source: Optional[list[str]] = None,
        sort: Optional[list] = None,
    ) -> dict:
        """Build complete search body."""
        body = {"query": query}
        
        if size is not None:
            body["size"] = size
        if source is not None:
            body["_source"] = source
        if sort is not None:
            body["sort"] = sort
        
        return body

    @staticmethod
    def count_body(query: dict) -> dict:
        """Build count query body."""
        return {
            "query": query,
            "size": 0,
            "track_total_hits": True,
        }

    @staticmethod
    def aggregation_body(
        query: dict,
        agg_name: str,
        agg_field: str,
        agg_type: str = "terms",
        agg_size: int = 100,
    ) -> dict:
        """Build aggregation query body."""
        body = {
            "query": query,
            "size": 0,
            "aggs": {
                agg_name: {
                    agg_type: {
                        "field": agg_field,
                        "size": agg_size,
                    }
                }
            },
        }
        return body

    @staticmethod
    def multi_terms_aggregation(
        query: dict,
        agg_name: str,
        fields: list[str],
        size: int = 100,
    ) -> dict:
        """Multi-field terms aggregation."""
        return {
            "query": query,
            "size": 0,
            "aggs": {
                agg_name: {
                    "multi_terms": {
                        "terms": [{"field": f} for f in fields],
                        "size": size,
                    }
                }
            },
        }


# Common query patterns as functions
def resource_status_query(
    index: str,
    resource_type: str,
    status: str,
) -> dict:
    """Query for resources with specific status."""
    return {
        "index": index,
        "body": QueryTemplates.search_body(
            QueryTemplates.term_query(f"{resource_type}.status", status)
        ),
    }


def resource_with_tags_query(
    index: str,
    resource_type: str,
    tags: list[str],
    match_all: bool = True,
) -> dict:
    """Query for resources with specific tags."""
    tag_field = f"{resource_type}.tags"
    
    if match_all:
        # All tags must match
        clauses = [QueryTemplates.term_query(tag_field, tag) for tag in tags]
        query = QueryTemplates.bool_query(must=clauses)
    else:
        # Any tag matches
        query = QueryTemplates.terms_query(tag_field, tags)
    
    return {
        "index": index,
        "body": QueryTemplates.search_body(query),
    }


def count_by_status_query(
    index: str,
    resource_type: str,
    status: Optional[str] = None,
    time_range: Optional[str] = None,
) -> dict:
    """Count resources, optionally filtered by status and time."""
    clauses = []
    
    if status:
        clauses.append(QueryTemplates.term_query(f"{resource_type}.status", status))
    
    if time_range:
        clauses.append(QueryTemplates.time_range_query("@timestamp", time_range))
    
    if clauses:
        query = QueryTemplates.bool_query(must=clauses)
    else:
        query = QueryTemplates.match_all()
    
    return {
        "index": index,
        "body": QueryTemplates.count_body(query),
    }


def status_distribution_query(
    index: str,
    resource_type: str,
) -> dict:
    """Get distribution of resources by status."""
    return {
        "index": index,
        "body": QueryTemplates.aggregation_body(
            query=QueryTemplates.match_all(),
            agg_name="status_distribution",
            agg_field=f"{resource_type}.status",
        ),
    }
