# System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           NLP Query Pipeline                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐           │
│  │   Natural    │    │  Step 1: Intent  │    │  Step 2: Entity  │           │
│  │   Language   │───▶│  Classification  │───▶│   Extraction     │           │
│  │   Query      │    │  (TinyBERT+Head) │    │  (TinyBERT+Head) │           │
│  └──────────────┘    └──────────────────┘    └──────────────────┘           │
│                              │                        │                      │
│                              │ Intent                 │ Entities             │
│                              ▼                        ▼                      │
│                      ┌───────────────────────────────────────┐              │
│                      │      Step 3: Query Builder            │              │
│                      │      (Deterministic Python)           │              │
│                      └───────────────────────────────────────┘              │
│                                       │                                      │
│                                       ▼                                      │
│                              ┌─────────────────┐                            │
│                              │  OpenSearch     │                            │
│                              │  JSON Query     │                            │
│                              └─────────────────┘                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Model Architecture Details

### Intent Classification Model

The intent classifier uses a **pre-trained TinyBERT base** with a **linear classification head**.

```
INPUT: "show vms which are running"
        ↓
┌───────────────────────────────────────────────────────────────┐
│                    TOKENIZER (WordPiece)                       │
│  "show vms which are running" → [101, 2265, 1058, 2015, ...]  │
└───────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────────┐
│                                                                │
│              TinyBERT BASE (Pre-trained - 4.4M params)        │
│                                                                │
│  ┌──────────────────────────────────────────────────────┐     │
│  │  Embedding Layer                                      │     │
│  │  - Token embeddings: vocab (30522) → hidden (312)    │     │
│  │  - Position embeddings: max_len (512) → hidden (312) │     │
│  └──────────────────────────────────────────────────────┘     │
│                          ↓                                     │
│  ┌──────────────────────────────────────────────────────┐     │
│  │  Transformer Layer 1-4                                │     │
│  │  - Multi-Head Attention (4 heads, 312 dim)           │     │
│  │  - Feed-Forward (312 → 1200 → 312)                   │     │
│  │  - Layer Norm + Residual                              │     │
│  └──────────────────────────────────────────────────────┘     │
│                          ↓                                     │
│  Output: [batch, seq_len, 312]                                │
│  Extract [CLS] token → [batch, 312]                           │
│                                                                │
└───────────────────────────────────────────────────────────────┘
        ↓
        │ [CLS] embedding: 312-dimensional vector
        ↓
┌───────────────────────────────────────────────────────────────┐
│                                                                │
│         CLASSIFICATION HEAD (Randomly Initialized)            │
│                                                                │
│  ┌──────────────────────────────────────────────────────┐     │
│  │  Dropout (p=0.1)                                      │     │
│  └──────────────────────────────────────────────────────┘     │
│                          ↓                                     │
│  ┌──────────────────────────────────────────────────────┐     │
│  │  Linear Layer: nn.Linear(312, 4)                     │     │
│  │  - Input:  312 dimensions ([CLS] embedding)          │     │
│  │  - Output: 4 dimensions (number of intents)          │     │
│  │  - Weights: 312 × 4 = 1,248 parameters               │     │
│  │  - Bias: 4 parameters                                 │     │
│  │  - Total: 1,252 trainable parameters in head         │     │
│  └──────────────────────────────────────────────────────┘     │
│                          ↓                                     │
│  Output logits: [0.85, 0.05, 0.08, 0.02]                      │
│                                                                │
└───────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────────┐
│  Softmax → argmax → "SEARCH" (index 0, 85% confidence)        │
└───────────────────────────────────────────────────────────────┘

INTENT LABELS:
  Index 0: SEARCH     - "show", "list", "find", "get"
  Index 1: COUNT      - "how many", "count", "number of"
  Index 2: AGGREGATE  - "group by", "aggregate", "by status"
  Index 3: STATUS     - "what's the status", "check"
```

### Entity Extraction (NER) Model

The NER model uses the **same TinyBERT base** but with a **token classification head** that predicts a label for **every token**.

```
INPUT: "vms with tag ABC and tag CDE"
        ↓
┌───────────────────────────────────────────────────────────────┐
│                    TOKENIZER (WordPiece)                       │
│  Tokens: [CLS] vms with tag ABC and tag CDE [SEP]             │
└───────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────────┐
│                                                                │
│              TinyBERT BASE (Pre-trained)                      │
│              (Same 4-layer architecture as above)             │
│                                                                │
│  Output: [batch, seq_len, 312]                                │
│          ALL token embeddings (not just [CLS])                │
│                                                                │
│  Token:   [CLS]  vms   with  tag   ABC   and   tag   CDE      │
│  Embed:   [h0]   [h1]  [h2]  [h3]  [h4]  [h5]  [h6]  [h7]     │
│           312d   312d  312d  312d  312d  312d  312d  312d     │
│                                                                │
└───────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────────┐
│                                                                │
│       TOKEN CLASSIFICATION HEAD (Randomly Initialized)        │
│                                                                │
│  ┌──────────────────────────────────────────────────────┐     │
│  │  Linear Layer: nn.Linear(312, 19)                    │     │
│  │  Applied to EACH token independently                 │     │
│  │  - Input:  312 dimensions (per token)                │     │
│  │  - Output: 19 dimensions (BIO labels)                │     │
│  │  - Weights: 312 × 19 = 5,928 parameters              │     │
│  │  - Bias: 19 parameters                                │     │
│  │  - Total: 5,947 trainable parameters in head         │     │
│  └──────────────────────────────────────────────────────┘     │
│                          ↓                                     │
│  Output per token: [seq_len, 19] logits                       │
│                                                                │
└───────────────────────────────────────────────────────────────┘
        ↓
┌───────────────────────────────────────────────────────────────┐
│  Per-token argmax → BIO Labels                                 │
│                                                                │
│  Token:   [CLS]  vms          with  tag  ABC    and       ... │
│  Label:   [PAD]  B-RESOURCE   O     O    B-TAG  B-BOOL_OP ... │
│                                                                │
└───────────────────────────────────────────────────────────────┘

BIO LABELS (19 total):
  0:  O               - Outside any entity
  1:  B-RESOURCE_TYPE - Begin Resource (vm, deployment)
  2:  I-RESOURCE_TYPE - Inside Resource (virtual machine)
  3:  B-STATUS        - Begin Status (running, failed)
  4:  I-STATUS        - Inside Status
  5:  B-TAG           - Begin Tag (ABC, PROD)
  6:  I-TAG           - Inside Tag
  7:  B-RESOURCE_ID   - Begin Resource ID (vm-123)
  8:  I-RESOURCE_ID   - Inside Resource ID
  9:  B-TIME_RANGE    - Begin Time (last 1hr)
  10: I-TIME_RANGE    - Inside Time
  11: B-COMP_OP       - Begin Comparison (>, <, !=)
  12: I-COMP_OP       - Inside Comparison (greater than)
  13: B-BOOL_OP       - Begin Boolean (and, or, not)
  14: I-BOOL_OP       - Inside Boolean
  15: B-NUMBER        - Begin Number (80, 100)
  16: I-NUMBER        - Inside Number
  17: B-FIELD_NAME    - Begin Field (cpu, memory)
  18: I-FIELD_NAME    - Inside Field
```

## Transfer Learning: Why TinyBERT + Linear Head?

```
BEFORE FINE-TUNING:
┌─────────────────────────────────────────────────────────────┐
│  TinyBERT Base (Pre-trained on Wikipedia + Books)           │
│  - Knows: grammar, word relationships, context              │
│  - Weights: 4.4M parameters (will be fine-tuned)           │
└─────────────────────────────────────────────────────────────┘
                            +
┌─────────────────────────────────────────────────────────────┐
│  Classification Head (Random Initialization)                 │
│  - Knows: NOTHING                                            │
│  - Weights: ~1,252 parameters (trained from scratch)        │
└─────────────────────────────────────────────────────────────┘

AFTER FINE-TUNING (5 epochs on 5,000 examples):
┌─────────────────────────────────────────────────────────────┐
│  TinyBERT Base (Fine-tuned)                                  │
│  - Knows: grammar + YOUR domain (vms, deployments, status)  │
│  - Weights: slightly adjusted for your task                 │
└─────────────────────────────────────────────────────────────┘
                            +
┌─────────────────────────────────────────────────────────────┐
│  Classification Head (Trained)                               │
│  - Knows: how to map embeddings → your labels               │
│  - Weights: optimized for SEARCH/COUNT/AGGREGATE/STATUS     │
└─────────────────────────────────────────────────────────────┘
```

### Model Size Breakdown

| Component | Parameters | Size (FP32) | Size (INT8 Quantized) |
|-----------|------------|-------------|----------------------|
| TinyBERT Base | 4.4M | ~17 MB | ~5 MB |
| Intent Head | 1,252 | ~5 KB | ~2 KB |
| NER Head | 5,947 | ~24 KB | ~8 KB |
| **Total (Intent Model)** | ~4.4M | ~17 MB | **~5 MB** |
| **Total (NER Model)** | ~4.4M | ~17 MB | **~5 MB** |
| **Both Models Combined** | ~8.8M | ~34 MB | **~10 MB** |

## Query Builder (Step 3) - Deterministic Logic

The query builder is **pure Python code** - no ML involved:

```
INPUT:
  Intent: "SEARCH"
  Entities: [
    {type: RESOURCE_TYPE, value: "vms", normalized: "vm"},
    {type: TAG, value: "ABC", comp_op: "EQ"},
    {type: BOOL_OP, value: "and", normalized: "AND"},
    {type: TAG, value: "CDE", comp_op: "EQ"}
  ]

PROCESSING:
  1. Group entities with operators:
     - TAG:ABC with bool_op=AND, comp_op=EQ → must clause
     - TAG:CDE with bool_op=AND, comp_op=EQ → must clause

  2. Resolve index from RESOURCE_TYPE:
     - "vm" → "vms-*"

  3. Build clauses based on operators:
     - AND + EQ  → bool.must: [term]
     - OR        → bool.should: [term]
     - NOT / NEQ → bool.must_not: [term]
     - GT/LT     → range query

OUTPUT:
  {
    "index": "vms-*",
    "body": {
      "query": {
        "bool": {
          "must": [
            {"term": {"vm.tags": "ABC"}},
            {"term": {"vm.tags": "CDE"}}
          ]
        }
      }
    }
  }
```

## Deployment Architecture

### Kubernetes Sidecar Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                         POD                                  │
│                                                              │
│   ┌─────────────────────┐    ┌─────────────────────┐        │
│   │   Main Application  │    │   NLP Query Sidecar │        │
│   │                     │    │                     │        │
│   │   Your API/Service  │◀──▶│  localhost:8080     │        │
│   │                     │    │                     │        │
│   │   - Receives NL     │    │  - TinyBERT Intent  │        │
│   │     queries         │    │  - TinyBERT NER     │        │
│   │   - Calls sidecar   │    │  - Query Builder    │        │
│   │   - Executes OS     │    │                     │        │
│   │     query           │    │  Memory: 64-128Mi   │        │
│   │                     │    │  CPU: 100-500m      │        │
│   └─────────────────────┘    └─────────────────────┘        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Resource Requirements

```yaml
resources:
  requests:
    memory: "64Mi"
    cpu: "100m"
  limits:
    memory: "128Mi"
    cpu: "500m"
```

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Cold start | < 2s | Model loading time |
| Inference latency | < 50ms | Per query |
| Memory usage | < 100MB | Runtime RAM |
| Container size | < 150MB | Docker image |
| Model size (both) | < 40MB | ONNX quantized |
