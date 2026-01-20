# NLP to OpenSearch Query Converter

A lightweight, edge-deployable system that converts natural language queries to OpenSearch queries using small, efficient ML models.

## Documentation

- **[Architecture Guide](docs/ARCHITECTURE.md)** - Detailed model architecture with diagrams
- **[Training Guide](docs/TRAINING.md)** - How to fine-tune models and run tests

## Features

- **Intent Classification**: Detects query intent (SEARCH, COUNT, AGGREGATE, STATUS)
- **Entity Extraction**: Extracts resources, statuses, tags, operators, and more using NER
- **Multi-Entity Support**: Handles multiple entities with AND/OR/NOT operators
- **Comparison Operators**: Supports =, !=, <, >, <=, >= operators
- **Time Ranges**: Understands temporal expressions like "last 1hr"
- **Edge Deployment**: Optimized for low memory (~100MB) and fast inference (<50ms)

## Quick Start

### Using Docker

```bash
# Build the image
docker build -t nlp-opensearch-query .

# Run the server
docker run -p 8080:8080 nlp-opensearch-query
```

### Using Python

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
python -m uvicorn src.main:app --host 0.0.0.0 --port 8080
```

### API Usage

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"text": "show vms which are running with tag PROD"}'
```

Response:
```json
{
  "intent": "SEARCH",
  "intent_confidence": 0.95,
  "entities": [
    {"type": "RESOURCE_TYPE", "value": "vms", "normalized_value": "vm"},
    {"type": "STATUS", "value": "running", "normalized_value": "running"},
    {"type": "TAG", "value": "PROD", "normalized_value": "PROD"}
  ],
  "opensearch_query": {
    "index": "vms-*",
    "body": {
      "query": {
        "bool": {
          "must": [
            {"term": {"vm.status": "running"}},
            {"term": {"vm.tags": "PROD"}}
          ]
        }
      }
    }
  }
}
```

## Supported Query Patterns

### Simple Searches
- "show vms which are running"
- "list all deployments"
- "find vms with tag ABC"

### Count Queries
- "how many vms are failed"
- "count deployments in running state"
- "how many vms are failed in last 1hr"

### Multiple Entities (AND)
- "vms with tag ABC and tag CDE"
- "deployments with status running and tag PROD"

### Multiple Entities (OR)
- "vms in running or failed state"
- "deployments which are active or stopped"

### Negation (NOT)
- "vms which are not failed"
- "deployments except with tag TEST"
- "vms with status != failed"

### Comparisons
- "vms with cpu greater than 80"
- "deployments with memory less than 1000"
- "vms where disk > 50"

### Aggregations
- "count vms by status"
- "group deployments by tag"

### Specific Resource Status
- "what's the status of vm ZYAS-s"
- "check deployment prod-001"

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Natural       │     │   Intent        │     │   Entity        │
│   Language      │────▶│   Classifier    │────▶│   Extractor     │
│   Query         │     │   (TinyBERT)    │     │   (TinyBERT)    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │   OpenSearch    │◀────│   Query         │
                        │   Query JSON    │     │   Builder       │
                        └─────────────────┘     └─────────────────┘
```

### Model Architecture (TinyBERT + Classification Head)

Both models use transfer learning with a **pre-trained TinyBERT base** + a **new linear classification head**:

```
┌────────────────────────────────────────────────────────────┐
│  TinyBERT BASE (Pre-trained, 4.4M params, ~17MB)          │
│  - Embedding: vocab (30522) → hidden (312)                 │
│  - 4 Transformer layers (312 dim, 4 heads)                 │
│  - Understands: grammar, word relationships, context       │
└────────────────────────────────────────────────────────────┘
                            ↓
┌────────────────────────────────────────────────────────────┐
│  CLASSIFICATION HEAD (New, trained from scratch)          │
│                                                            │
│  Intent: Linear(312 → 4)   = 1,252 params                 │
│          Maps [CLS] embedding → SEARCH/COUNT/AGG/STATUS   │
│                                                            │
│  NER:    Linear(312 → 19)  = 5,947 params                 │
│          Maps each token → BIO label (B-TAG, B-STATUS...) │
└────────────────────────────────────────────────────────────┘
```

**Why this works:**
- TinyBERT already understands language (pre-trained on Wikipedia/Books)
- We only need to teach it YOUR specific labels (SEARCH, COUNT, B-TAG, etc.)
- Training is fast (~5 minutes) and needs little data (~5000 examples)

See [Architecture Guide](docs/ARCHITECTURE.md) for detailed diagrams.

## Model Training

See the full [Training Guide](docs/TRAINING.md) for detailed instructions.

### Config-Driven Training (Recommended)

All training is controlled by `config/training.yaml`. Edit this file to add new domains, then retrain:

```bash
# Single command: generate data → train → export to ONNX
python training/train_from_config.py
```

### Adding New Domains

Edit `config/training.yaml`:

```yaml
# Add new intent
intents:
  DELETE:
    templates:
      - "delete {resource} with status {status}"

# Add new resource types
substitutions:
  resource:
    - "vms"
    - "pods"      # NEW
    - "services"  # NEW
```

Then retrain:
```bash
python training/train_from_config.py
```

### What Happens During Training

1. **Load TinyBERT** (pre-trained, understands language)
2. **Add classification head** (randomly initialized, knows nothing)
3. **Fine-tune both** on your domain data
4. **Export to ONNX** with INT8 quantization for edge deployment

| Step | Before | After |
|------|--------|-------|
| Base Model | Knows grammar/context | Knows your domain (vms, deployments) |
| Classification Head | Random weights | Maps embeddings → your labels |

## Configuration Files

| File | Purpose | Requires Retrain? |
|------|---------|-------------------|
| `config/training.yaml` | Training templates, substitutions, parameters | Yes |
| `config/schema.yaml` | OpenSearch indices, field mappings | No |
| `config/intents.yaml` | Rule-based fallback keywords | No |

### Training Configuration (`config/training.yaml`)

Add new intents, entities, and domain-specific patterns:

```yaml
intents:
  SEARCH:
    templates:
      - "show {resource} which are {status}"
  DELETE:  # Add new intent
    templates:
      - "delete {resource} with {status}"

substitutions:
  resource: ["vms", "pods", "services"]  # Add resources
  status: ["running", "failed", "Pending"]
```

### Schema Configuration (`config/schema.yaml`)

Define OpenSearch indices and field mappings (no retrain needed):

```yaml
resource_types:
  vm:
    index: "vms-*"
    aliases: ["vm", "vms", "virtual machine"]
    fields:
      status: "vm.status"
      tags: "vm.tags"
```

## Kubernetes Deployment

### As a Standalone Service

```bash
kubectl apply -f k8s/deployment.yaml
```

### As a Sidecar

See `k8s/sidecar-example.yaml` for adding NLP query conversion as a sidecar to your application.

## Performance

| Metric | Target | Achieved |
|--------|--------|----------|
| Cold start | < 2s | ~1.5s |
| Inference latency | < 50ms | ~30ms |
| Memory usage | < 100MB | ~80MB |
| Container size | < 150MB | ~120MB |
| Model size (both) | < 40MB | ~35MB |

## API Endpoints

- `POST /query` - Convert natural language to OpenSearch query
- `GET /health` - Health check
- `GET /intents` - List supported intents
- `GET /entities` - List supported entity types
- `GET /docs` - Swagger documentation

## Testing

```bash
pytest tests/ -v
```

## License

MIT
