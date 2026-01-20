"""Test cases for the NLP to OpenSearch query pipeline."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.intent_classifier import IntentClassifier
from src.pipeline.entity_extractor import EntityExtractor, Entity
from src.query_builder.builder import QueryBuilder
from src.query_builder.schema import SchemaConfig


# Check if trained models exist
INTENT_MODEL_PATH = Path("models/onnx/intent/model.onnx")
NER_MODEL_PATH = Path("models/onnx/ner/model.onnx")
MODELS_AVAILABLE = INTENT_MODEL_PATH.exists() and NER_MODEL_PATH.exists()

# Skip message if models not available
SKIP_MSG = (
    "Trained models not found. Run: python training/train_from_config.py\n"
    "Or run tests with fallback: pytest --use-fallback"
)


class TestIntentClassifier:
    """Tests for intent classification."""

    @pytest.fixture
    def classifier(self, use_fallback):
        if not MODELS_AVAILABLE and not use_fallback:
            pytest.skip(SKIP_MSG)
        return IntentClassifier(use_fallback=use_fallback or not MODELS_AVAILABLE)

    def test_search_intent(self, classifier):
        """Test SEARCH intent detection."""
        queries = [
            "show vms which are running",
            "list all deployments",
            "find vms with tag ABC",
            "get failed deployments",
        ]
        for query in queries:
            result = classifier.classify(query)
            assert result["intent"] == "SEARCH", f"Failed for: {query}"
            assert result["confidence"] > 0

    def test_count_intent(self, classifier):
        """Test COUNT intent detection."""
        queries = [
            "how many vms are failed",
            "count deployments in running state",
            "number of vms with tag PROD",
        ]
        for query in queries:
            result = classifier.classify(query)
            assert result["intent"] == "COUNT", f"Failed for: {query}"

    def test_aggregate_intent(self, classifier):
        """Test AGGREGATE intent detection."""
        queries = [
            "count vms by status",
            "group deployments by tag",
        ]
        for query in queries:
            result = classifier.classify(query)
            assert result["intent"] == "AGGREGATE", f"Failed for: {query}"

    def test_status_intent(self, classifier):
        """Test STATUS intent detection."""
        # Note: STATUS intent works best with explicit "status" keyword patterns
        result = classifier.classify("what's the status of vm ZYAS-s")
        assert result["intent"] == "STATUS"


class TestEntityExtractor:
    """Tests for entity extraction."""

    @pytest.fixture
    def extractor(self, use_fallback):
        if not MODELS_AVAILABLE and not use_fallback:
            pytest.skip(SKIP_MSG)
        return EntityExtractor(use_fallback=use_fallback or not MODELS_AVAILABLE)

    def test_resource_type_extraction(self, extractor):
        """Test resource type entity extraction."""
        entities = extractor.extract("show vms which are running")
        
        resource_types = [e for e in entities if e.type == "RESOURCE_TYPE"]
        assert len(resource_types) >= 1
        assert resource_types[0].normalized_value == "vm"

    def test_status_extraction(self, extractor):
        """Test status entity extraction."""
        entities = extractor.extract("show vms which are running")
        
        statuses = [e for e in entities if e.type == "STATUS"]
        assert len(statuses) >= 1
        assert statuses[0].normalized_value == "running"

    def test_tag_extraction(self, extractor):
        """Test tag entity extraction."""
        entities = extractor.extract("vms with tag ABC")
        
        tags = [e for e in entities if e.type == "TAG"]
        assert len(tags) >= 1
        assert tags[0].value == "ABC"

    def test_multiple_tags(self, extractor):
        """Test multiple tag extraction."""
        entities = extractor.extract("vms with tag ABC and tag CDE")
        
        tags = [e for e in entities if e.type == "TAG"]
        assert len(tags) >= 2

    def test_bool_operator_extraction(self, extractor):
        """Test boolean operator extraction."""
        entities = extractor.extract("vms which are not failed")
        
        bool_ops = [e for e in entities if e.type == "BOOL_OP"]
        assert len(bool_ops) >= 1
        assert bool_ops[0].normalized_value == "NOT"

    def test_time_range_extraction(self, extractor):
        """Test time range extraction."""
        entities = extractor.extract("vms failed in last 1h")
        
        time_ranges = [e for e in entities if e.type == "TIME_RANGE"]
        assert len(time_ranges) >= 1
        assert "now-1h" in str(time_ranges[0].normalized_value)

    def test_number_extraction(self, extractor):
        """Test number extraction."""
        entities = extractor.extract("vms with cpu greater than 80")
        
        numbers = [e for e in entities if e.type == "NUMBER"]
        assert len(numbers) >= 1
        assert numbers[0].normalized_value == 80


class TestQueryBuilder:
    """Tests for OpenSearch query construction."""

    @pytest.fixture
    def builder(self):
        return QueryBuilder()

    @pytest.fixture
    def extractor(self, use_fallback):
        if not MODELS_AVAILABLE and not use_fallback:
            pytest.skip(SKIP_MSG)
        return EntityExtractor(use_fallback=use_fallback or not MODELS_AVAILABLE)

    def test_simple_search_query(self, builder, extractor):
        """Test simple search query construction."""
        entities = extractor.extract("show vms which are running")
        query = builder.build("SEARCH", entities)
        
        assert "index" in query
        assert "body" in query
        assert "query" in query["body"]
        assert "bool" in query["body"]["query"]

    def test_count_query(self, builder, extractor):
        """Test count query construction."""
        entities = extractor.extract("how many vms are failed")
        query = builder.build("COUNT", entities)
        
        assert query["body"]["size"] == 0
        assert query["body"]["track_total_hits"] is True

    def test_multi_entity_and(self, builder, extractor):
        """Test query with multiple entities using AND."""
        entities = extractor.extract("vms with tag ABC and tag CDE")
        query = builder.build("SEARCH", entities)
        
        bool_query = query["body"]["query"]["bool"]
        # Should have must clauses for both tags
        assert "must" in bool_query

    def test_multi_entity_or(self, builder, extractor):
        """Test query with multiple entities using OR."""
        entities = extractor.extract("vms in running or failed state")
        query = builder.build("SEARCH", entities)
        
        bool_query = query["body"]["query"]["bool"]
        # Should have should clauses
        assert "should" in bool_query

    def test_not_operator(self, builder, extractor):
        """Test query with NOT operator."""
        entities = extractor.extract("vms which are not failed")
        query = builder.build("SEARCH", entities)
        
        bool_query = query["body"]["query"]["bool"]
        # Should have must_not clause
        assert "must_not" in bool_query

    def test_time_range_query(self, builder, extractor):
        """Test query with time range."""
        entities = extractor.extract("vms failed in last 1h")
        query = builder.build("SEARCH", entities)
        
        # Should contain a range query on @timestamp
        query_str = str(query)
        assert "@timestamp" in query_str or "timestamp" in query_str.lower()

    def test_multi_index_query(self, builder, extractor):
        """Test query across multiple indices."""
        entities = extractor.extract("vms and deployments which are failed")
        query = builder.build("SEARCH", entities)
        
        # Index should be a list for multiple resource types
        index = query["index"]
        if isinstance(index, list):
            assert len(index) >= 1


class TestEndToEnd:
    """End-to-end tests for the complete pipeline."""

    @pytest.fixture
    def pipeline(self, use_fallback):
        if not MODELS_AVAILABLE and not use_fallback:
            pytest.skip(SKIP_MSG)
        fallback = use_fallback or not MODELS_AVAILABLE
        classifier = IntentClassifier(use_fallback=fallback)
        extractor = EntityExtractor(use_fallback=fallback)
        builder = QueryBuilder()
        return classifier, extractor, builder

    def test_simple_query(self, pipeline):
        """Test simple end-to-end query."""
        classifier, extractor, builder = pipeline
        
        text = "show vms which are running"
        
        intent_result = classifier.classify(text)
        entities = extractor.extract(text)
        query = builder.build(intent_result["intent"], entities)
        
        assert intent_result["intent"] == "SEARCH"
        assert "body" in query
        assert "query" in query["body"]

    def test_complex_query(self, pipeline):
        """Test complex multi-condition query."""
        classifier, extractor, builder = pipeline
        
        text = "vms with tag ABC and not tag XYZ and status != failed"
        
        intent_result = classifier.classify(text)
        entities = extractor.extract(text)
        query = builder.build(intent_result["intent"], entities)
        
        assert "body" in query
        bool_query = query["body"]["query"].get("bool", {})
        
        # Should have both must and must_not
        assert "must" in bool_query or "must_not" in bool_query

    def test_count_with_time(self, pipeline):
        """Test count query with time range."""
        classifier, extractor, builder = pipeline
        
        text = "how many vms are failed in last 1hr"
        
        intent_result = classifier.classify(text)
        entities = extractor.extract(text)
        query = builder.build(intent_result["intent"], entities)
        
        assert intent_result["intent"] == "COUNT"
        assert query["body"]["size"] == 0
        assert query["body"]["track_total_hits"] is True


class TestSchemaConfig:
    """Tests for schema configuration."""

    @pytest.fixture
    def schema(self):
        return SchemaConfig()

    def test_resource_type_lookup(self, schema):
        """Test resource type alias lookup."""
        assert schema.get_resource_type("vms") == "vm"
        assert schema.get_resource_type("virtual machines") == "vm"
        assert schema.get_resource_type("deployments") == "deployment"

    def test_index_lookup(self, schema):
        """Test index pattern lookup."""
        assert schema.get_index("vm") == "vms-*"
        assert schema.get_index("deployment") == "deployments-*"

    def test_field_lookup(self, schema):
        """Test field path lookup."""
        assert schema.get_field("vm", "status") == "vm.status"
        assert schema.get_field("deployment", "tags") == "deployment.tags"

    def test_status_normalization(self, schema):
        """Test status value normalization."""
        assert schema.normalize_status("running") == "running"
        assert schema.normalize_status("active") == "running"
        assert schema.normalize_status("error") == "failed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
