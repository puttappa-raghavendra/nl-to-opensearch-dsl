# Model Training Guide

This guide covers how to train the NLP models using the configuration-driven approach.

## Prerequisites

Install training dependencies:

```bash
pip install -r requirements.txt
```

Required packages:
- `torch>=2.1.0`
- `transformers>=4.35.0`
- `datasets>=2.15.0`
- `accelerate>=0.25.0`
- `onnx>=1.15.0`

---

## Quick Start

```bash
# Single command: generate data → train → export to ONNX
python training/train_from_config.py
```

That's it! All configuration is in `config/training.yaml`.

---

## Configuration File: `config/training.yaml`

This single file controls everything:

### 1. Intent Templates

```yaml
intents:
  SEARCH:
    description: "Search/list/show resources"
    templates:
      - "show {resource} which are {status}"
      - "list all {resource}"
      - "find {resource} with tag {tag}"
  
  COUNT:
    description: "Count resources"
    templates:
      - "how many {resource} are {status}"
      - "count {resource} with tag {tag}"
  
  AGGREGATE:
    templates:
      - "count {resource} by status"
      - "group {resource} by {field}"
  
  STATUS:
    templates:
      - "what's the status of {resource} {id}"
```

### 2. NER Templates (Entity Labels)

```yaml
ner_templates:
  # Format: {value:ENTITY_TYPE}
  - "{vms:RESOURCE_TYPE} which are {running:STATUS}"
  - "{vms:RESOURCE_TYPE} with tag {ABC:TAG} {and:BOOL_OP} tag {CDE:TAG}"
  - "{vms:RESOURCE_TYPE} with {cpu:FIELD_NAME} {>:COMP_OP} {80:NUMBER}"
  - "{vms:RESOURCE_TYPE} {failed:STATUS} in {last 1h:TIME_RANGE}"
```

### 3. Value Substitutions

```yaml
substitutions:
  resource: ["vms", "deployments", "virtual machines"]
  status: ["running", "failed", "stopped", "active"]
  tag: ["ABC", "PROD", "DEV", "TEST"]
  field: ["cpu", "memory", "disk"]
  number: ["50", "80", "100"]
```

### 4. Training Parameters

```yaml
training:
  base_model: "prajjwal1/bert-tiny"
  intent_examples: 5000
  ner_examples: 10000
  epochs: 5
  batch_size_intent: 32
  batch_size_ner: 16
  learning_rate: 5e-5
  quantize: true
```

---

## Training Commands

### Full Pipeline

```bash
# Generate data + Train + Export ONNX
python training/train_from_config.py
```

### Step-by-Step

```bash
# Generate data only
python training/generate_from_config.py

# Train with existing data (skip data generation)
python training/train_from_config.py --skip-data

# Train intent model only
python training/train_from_config.py --intent-only

# Train NER model only
python training/train_from_config.py --ner-only

# Skip ONNX export
python training/train_from_config.py --skip-export
```

---

## Adding New Domains

### Example: Adding Kubernetes Support

#### Step 1: Add new resources and statuses

```yaml
# In config/training.yaml
substitutions:
  resource:
    - "vms"
    - "deployments"
    - "pods"           # NEW
    - "services"       # NEW
    - "nodes"          # NEW
  
  status:
    - "running"
    - "failed"
    - "Pending"        # K8s capitalized
    - "CrashLoopBackOff"
```

#### Step 2: Add new templates (optional)

```yaml
intents:
  SEARCH:
    templates:
      # ... existing templates ...
      - "{resource} in namespace {namespace}"  # NEW
```

#### Step 3: Add NER templates for new patterns

```yaml
ner_templates:
  # ... existing templates ...
  - "{pods:RESOURCE_TYPE} in namespace {default:NAMESPACE}"
  - "{services:RESOURCE_TYPE} with label {app=nginx:LABEL}"

entity_variations:
  NAMESPACE:
    - ["default", "default"]
    - ["kube-system", "kube-system"]
```

#### Step 4: Update runtime schema

```yaml
# In config/schema.yaml
resource_types:
  pod:
    index: "pods-*"
    aliases: ["pod", "pods", "k8s pod"]
    fields:
      status: "pod.status.phase"
      namespace: "pod.metadata.namespace"
```

#### Step 5: Retrain

```bash
python training/train_from_config.py
```

---

## Adding New Intents

### Example: Adding DELETE Intent

```yaml
# In config/training.yaml
intents:
  DELETE:
    description: "Delete resources"
    templates:
      - "delete {resource} with status {status}"
      - "remove {resource} named {id}"
      - "destroy all {resource} with tag {tag}"
      - "delete {resource} which are {status}"
```

Then retrain:
```bash
python training/train_from_config.py
```

---

## Adding New Entity Types

### Example: Adding NAMESPACE Entity

#### 1. Add NER templates

```yaml
ner_templates:
  - "{pods:RESOURCE_TYPE} in namespace {default:NAMESPACE}"
  - "{services:RESOURCE_TYPE} in {kube-system:NAMESPACE} namespace"
```

#### 2. Add entity variations

```yaml
entity_variations:
  NAMESPACE:
    - ["default", "default"]
    - ["kube-system", "kube-system"]
    - ["production", "production"]
    - ["staging", "staging"]
```

#### 3. Update entity extractor (if using rule-based fallback)

Edit `src/pipeline/entity_extractor.py` to add pattern:

```python
self.namespace_pattern = re.compile(
    r"\bnamespace\s+([a-z0-9-]+)\b",
    re.IGNORECASE
)
```

#### 4. Update query builder

Edit `src/query_builder/builder.py`:

```python
elif entity_type == "NAMESPACE":
    field = self.schema.get_common_field("namespace", resource_types)
    return {"term": {field: value}}
```

---

## Training Output

After training, you'll have:

```
models/
├── intent/final/           # PyTorch intent model
├── ner/final/              # PyTorch NER model
└── onnx/
    ├── intent/
    │   ├── model.onnx      # Quantized (~5MB)
    │   ├── tokenizer/
    │   └── label_mapping.json
    └── ner/
        ├── model.onnx      # Quantized (~5MB)
        ├── tokenizer/
        └── label_mapping.json
```

---

## Testing

### Run Unit Tests

```bash
pytest tests/ -v
```

### Manual Testing

```bash
# Start server
python -m uvicorn src.main:app --port 8080

# Test queries
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"text": "show vms which are running"}'
```

### Test Matrix

| Query | Expected Intent | Expected Entities |
|-------|----------------|-------------------|
| "show vms which are running" | SEARCH | RESOURCE_TYPE:vm, STATUS:running |
| "how many pods are failed" | COUNT | RESOURCE_TYPE:pod, STATUS:failed |
| "vms with tag PROD and DEV" | SEARCH | RESOURCE_TYPE:vm, TAG:PROD, BOOL_OP:AND, TAG:DEV |
| "vms which are not failed" | SEARCH | RESOURCE_TYPE:vm, BOOL_OP:NOT, STATUS:failed |
| "vms with cpu > 80" | SEARCH | RESOURCE_TYPE:vm, FIELD_NAME:cpu, COMP_OP:GT, NUMBER:80 |

---

## Troubleshooting

### CUDA Out of Memory

```bash
# Force CPU training
CUDA_VISIBLE_DEVICES="" python training/train_from_config.py
```

Or reduce batch size in `config/training.yaml`:
```yaml
training:
  batch_size_intent: 16
  batch_size_ner: 8
```

### Low Accuracy

1. Increase training data:
   ```yaml
   training:
     intent_examples: 10000
     ner_examples: 20000
   ```

2. Train longer:
   ```yaml
   training:
     epochs: 10
   ```

3. Use larger base model:
   ```yaml
   training:
     base_model: "prajjwal1/bert-mini"
   ```

### ONNX Export Fails

```bash
# Try without quantization
python training/train_from_config.py  # then manually:
python training/export_onnx.py --no-quantize
```

---

## Model Size Reference

| Base Model | Parameters | Size | Inference Speed |
|------------|------------|------|-----------------|
| `prajjwal1/bert-tiny` | 4.4M | ~17MB (5MB quantized) | Fastest |
| `prajjwal1/bert-mini` | 11.3M | ~45MB (12MB quantized) | Fast |
| `huawei-noah/TinyBERT_General_4L_312D` | 14.5M | ~55MB (15MB quantized) | Medium |

For edge deployment, use `bert-tiny` (default).
