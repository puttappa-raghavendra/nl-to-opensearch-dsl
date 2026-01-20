"""FastAPI server for NLP to OpenSearch query conversion."""

import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .pipeline.intent_classifier import IntentClassifier
from .pipeline.entity_extractor import EntityExtractor, Entity
from .query_builder.builder import QueryBuilder
from .query_builder.schema import SchemaConfig


# Configuration from environment
CONFIG_DIR = os.environ.get("NLP_CONFIG_DIR", "config")
MODELS_DIR = os.environ.get("NLP_MODELS_DIR", "models/onnx")
INTENT_MODEL = os.environ.get("NLP_INTENT_MODEL", None)
NER_MODEL = os.environ.get("NLP_NER_MODEL", None)


# Request/Response models
class QueryRequest(BaseModel):
    """Request model for query conversion."""
    
    text: str = Field(..., description="Natural language query", min_length=1, max_length=500)
    include_entities: bool = Field(default=True, description="Include extracted entities in response")
    include_debug: bool = Field(default=False, description="Include debug information")


class EntityResponse(BaseModel):
    """Entity extraction result."""
    
    type: str
    value: str
    normalized_value: Optional[str] = None
    comp_op: str = "EQ"


class QueryResponse(BaseModel):
    """Response model for query conversion."""
    
    intent: str = Field(..., description="Detected intent")
    intent_confidence: float = Field(..., description="Intent detection confidence")
    entities: Optional[list[EntityResponse]] = Field(None, description="Extracted entities")
    opensearch_query: dict = Field(..., description="Generated OpenSearch query")
    debug: Optional[dict] = Field(None, description="Debug information")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    version: str
    models_loaded: dict


# Initialize FastAPI app
app = FastAPI(
    title="NLP to OpenSearch Query API",
    description="Convert natural language queries to OpenSearch queries using lightweight ML models",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components (initialized on startup)
intent_classifier: Optional[IntentClassifier] = None
entity_extractor: Optional[EntityExtractor] = None
query_builder: Optional[QueryBuilder] = None


@app.on_event("startup")
async def startup_event():
    """Initialize models and components on startup."""
    global intent_classifier, entity_extractor, query_builder
    
    # Resolve paths
    config_dir = Path(CONFIG_DIR)
    models_dir = Path(MODELS_DIR)
    
    # Schema configuration
    schema_config_path = config_dir / "schema.yaml"
    intents_config_path = config_dir / "intents.yaml"
    
    # Model paths
    intent_model_path = INTENT_MODEL
    ner_model_path = NER_MODEL
    
    if intent_model_path is None:
        potential_path = models_dir / "intent" / "model.onnx"
        if potential_path.exists():
            intent_model_path = str(potential_path)
    
    if ner_model_path is None:
        potential_path = models_dir / "ner" / "model.onnx"
        if potential_path.exists():
            ner_model_path = str(potential_path)
    
    # Initialize components
    print("Initializing NLP components...")
    
    intent_classifier = IntentClassifier(
        model_path=intent_model_path,
        config_path=str(intents_config_path) if intents_config_path.exists() else None,
    )
    print(f"Intent classifier initialized (ONNX: {intent_model_path is not None})")
    
    entity_extractor = EntityExtractor(
        model_path=ner_model_path,
        config_path=str(schema_config_path) if schema_config_path.exists() else None,
    )
    print(f"Entity extractor initialized (ONNX: {ner_model_path is not None})")
    
    schema = SchemaConfig(str(schema_config_path) if schema_config_path.exists() else None)
    query_builder = QueryBuilder(schema)
    print("Query builder initialized")
    
    print("All components ready!")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        models_loaded={
            "intent_classifier": intent_classifier is not None,
            "entity_extractor": entity_extractor is not None,
            "query_builder": query_builder is not None,
            "intent_onnx": intent_classifier.session is not None if intent_classifier else False,
            "ner_onnx": entity_extractor.session is not None if entity_extractor else False,
        },
    )


@app.post("/query", response_model=QueryResponse)
async def convert_query(request: QueryRequest):
    """
    Convert natural language query to OpenSearch query.

    This endpoint:
    1. Classifies the query intent (SEARCH, COUNT, AGGREGATE, STATUS)
    2. Extracts entities (resources, status, tags, operators, etc.)
    3. Builds the corresponding OpenSearch query
    """
    if not all([intent_classifier, entity_extractor, query_builder]):
        raise HTTPException(status_code=503, detail="Models not initialized")
    
    text = request.text.strip()
    
    # Step 1: Classify intent
    intent_result = intent_classifier.classify(text)
    intent = intent_result["intent"]
    confidence = intent_result["confidence"]
    
    # Step 2: Extract entities
    entities = entity_extractor.extract(text)
    
    # Step 3: Build OpenSearch query
    opensearch_query = query_builder.build(intent, entities)
    
    # Build response
    response = QueryResponse(
        intent=intent,
        intent_confidence=round(confidence, 4),
        opensearch_query=opensearch_query,
    )
    
    if request.include_entities:
        response.entities = [
            EntityResponse(
                type=e.type,
                value=e.value,
                normalized_value=str(e.normalized_value) if e.normalized_value is not None else None,
                comp_op=e.comp_op,
            )
            for e in entities
        ]
    
    if request.include_debug:
        response.debug = {
            "intent_scores": intent_result.get("scores", {}),
            "raw_entities": [e.to_dict() for e in entities],
        }
    
    return response


@app.get("/intents")
async def list_intents():
    """List supported intents."""
    if not intent_classifier:
        raise HTTPException(status_code=503, detail="Intent classifier not initialized")
    
    return {
        "intents": intent_classifier.get_intent_list(),
    }


@app.get("/entities")
async def list_entities():
    """List supported entity types."""
    if not entity_extractor:
        raise HTTPException(status_code=503, detail="Entity extractor not initialized")
    
    return {
        "entity_types": entity_extractor.get_entity_types(),
    }


def main():
    """Run the server."""
    import uvicorn
    
    host = os.environ.get("NLP_HOST", "0.0.0.0")
    port = int(os.environ.get("NLP_PORT", "8080"))
    workers = int(os.environ.get("NLP_WORKERS", "1"))
    
    uvicorn.run(
        "src.main:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
