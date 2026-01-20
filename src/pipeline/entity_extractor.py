"""Entity extractor using TinyBERT NER with ONNX Runtime."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from .tokenizer import SharedTokenizer


@dataclass
class Entity:
    """Represents an extracted entity from text."""
    
    type: str  # RESOURCE_TYPE, STATUS, TAG, RESOURCE_ID, TIME_RANGE, COMP_OP, BOOL_OP, NUMBER, FIELD_NAME
    value: str
    position: int  # Word position in original text
    start_char: int = 0  # Character start position
    end_char: int = 0  # Character end position
    normalized_value: Optional[str] = None  # Normalized/canonical value
    comp_op: str = "EQ"  # Comparison operator for this entity (EQ, NEQ, GT, LT, GTE, LTE)
    
    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "value": self.value,
            "position": self.position,
            "normalized_value": self.normalized_value,
            "comp_op": self.comp_op,
        }


class EntityExtractor:
    """
    Entity extractor for natural language queries using BIO tagging.
    
    Extracts entities:
    - RESOURCE_TYPE: vm, deployment, etc.
    - STATUS: running, failed, stopped
    - TAG: resource tags
    - RESOURCE_ID: specific resource identifiers
    - TIME_RANGE: temporal expressions
    - COMP_OP: comparison operators (=, !=, <, >, etc.)
    - BOOL_OP: boolean operators (AND, OR, NOT)
    - NUMBER: numeric values
    - FIELD_NAME: field references (cpu, memory, etc.)
    """

    # Entity types with BIO tags
    ENTITY_TYPES = [
        "O",  # Outside
        "B-RESOURCE_TYPE", "I-RESOURCE_TYPE",
        "B-STATUS", "I-STATUS",
        "B-TAG", "I-TAG",
        "B-RESOURCE_ID", "I-RESOURCE_ID",
        "B-TIME_RANGE", "I-TIME_RANGE",
        "B-COMP_OP", "I-COMP_OP",
        "B-BOOL_OP", "I-BOOL_OP",
        "B-NUMBER", "I-NUMBER",
        "B-FIELD_NAME", "I-FIELD_NAME",
    ]

    # Default model paths
    DEFAULT_MODEL_PATH = "models/onnx/ner/model.onnx"
    DEFAULT_CONFIG_PATH = "config/schema.yaml"
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        use_onnx: bool = True,
        use_fallback: bool = False,
    ):
        """
        Initialize the entity extractor.

        Args:
            model_path: Path to ONNX NER model (auto-detects from default path if not provided)
            config_path: Path to schema config YAML
            use_onnx: Whether to use ONNX Runtime
            use_fallback: If True, use rule-based fallback when model not found.
                          If False (default), raise error when model not found.
        """
        self.use_onnx = use_onnx and ort is not None
        self.use_fallback = use_fallback
        self.session = None
        self.tokenizer = None
        
        # Auto-detect model path
        self.model_path = self._resolve_model_path(model_path)
        
        # Load config for normalization
        config_path = config_path or self._find_config_path()
        self.config = self._load_config(config_path)
        
        # Build label mappings
        self.label2id = {label: i for i, label in enumerate(self.ENTITY_TYPES)}
        self.id2label = {i: label for i, label in enumerate(self.ENTITY_TYPES)}
        
        # Load model
        if self.model_path and Path(self.model_path).exists():
            self._load_onnx_model(self.model_path)
        elif not self.use_fallback:
            raise FileNotFoundError(
                f"NER model not found. Expected at: {self.DEFAULT_MODEL_PATH}\n"
                "Train models first: python training/train_from_config.py\n"
                "Or use use_fallback=True for rule-based extraction."
            )
        
        # Compile regex patterns (for fallback or normalization)
        self._compile_patterns()
    
    def _resolve_model_path(self, model_path: Optional[str]) -> Optional[str]:
        """Resolve model path, checking default locations."""
        if model_path and Path(model_path).exists():
            return model_path
        
        # Check default path
        if Path(self.DEFAULT_MODEL_PATH).exists():
            return self.DEFAULT_MODEL_PATH
        
        # Check relative to script location
        script_dir = Path(__file__).parent.parent.parent
        default_path = script_dir / self.DEFAULT_MODEL_PATH
        if default_path.exists():
            return str(default_path)
        
        return model_path
    
    def _find_config_path(self) -> Optional[str]:
        """Find config file in default locations."""
        if Path(self.DEFAULT_CONFIG_PATH).exists():
            return self.DEFAULT_CONFIG_PATH
        
        script_dir = Path(__file__).parent.parent.parent
        default_path = script_dir / self.DEFAULT_CONFIG_PATH
        if default_path.exists():
            return str(default_path)
        
        return None

    def _load_config(self, config_path: Optional[str]) -> dict:
        """Load schema configuration from YAML."""
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        
        # Default config
        return {
            "resource_types": {
                "vm": {"aliases": ["vm", "vms", "virtual machine", "virtual machines"]},
                "deployment": {"aliases": ["deployment", "deployments", "cloudify"]},
            },
            "status_mappings": {
                "running": ["running", "active", "up"],
                "failed": ["failed", "error", "crashed"],
                "stopped": ["stopped", "terminated", "down"],
            },
            "bool_operators": {
                "AND": ["and", "with", "also"],
                "OR": ["or"],
                "NOT": ["not", "except", "excluding", "without"],
            },
            "comparison_operators": {
                "EQ": ["=", "equal", "equals", "is", "are"],
                "NEQ": ["!=", "not equal", "isn't", "aren't"],
                "GT": [">", "greater than", "more than", "above"],
                "LT": ["<", "less than", "fewer than", "below"],
                "GTE": [">=", "at least", "minimum"],
                "LTE": ["<=", "at most", "maximum"],
            },
        }

    def _compile_patterns(self):
        """Compile regex patterns for entity extraction."""
        # Resource type patterns
        self.resource_patterns = {}
        for rtype, data in self.config.get("resource_types", {}).items():
            aliases = data.get("aliases", [rtype])
            pattern = r"\b(" + "|".join(re.escape(a) for a in aliases) + r")\b"
            self.resource_patterns[rtype] = re.compile(pattern, re.IGNORECASE)
        
        # Status patterns
        self.status_patterns = {}
        for status, aliases in self.config.get("status_mappings", {}).items():
            pattern = r"\b(" + "|".join(re.escape(a) for a in aliases) + r")\b"
            self.status_patterns[status] = re.compile(pattern, re.IGNORECASE)
        
        # Boolean operator patterns
        self.bool_patterns = {}
        for op, aliases in self.config.get("bool_operators", {}).items():
            pattern = r"\b(" + "|".join(re.escape(a) for a in aliases) + r")\b"
            self.bool_patterns[op] = re.compile(pattern, re.IGNORECASE)
        
        # Comparison operator patterns
        self.comp_patterns = {}
        for op, aliases in self.config.get("comparison_operators", {}).items():
            # Handle special regex chars
            escaped = [re.escape(a) if len(a) <= 2 else r"\b" + re.escape(a) + r"\b" for a in aliases]
            pattern = r"(" + "|".join(escaped) + r")"
            self.comp_patterns[op] = re.compile(pattern, re.IGNORECASE)
        
        # Number pattern
        self.number_pattern = re.compile(r"\b(\d+(?:\.\d+)?)\b")
        
        # Time range patterns
        self.time_patterns = [
            (re.compile(r"\blast\s+(\d+)\s*(h|hr|hours?)\b", re.IGNORECASE), "now-{0}h"),
            (re.compile(r"\blast\s+(\d+)\s*(m|min|minutes?)\b", re.IGNORECASE), "now-{0}m"),
            (re.compile(r"\blast\s+(\d+)\s*(d|days?)\b", re.IGNORECASE), "now-{0}d"),
            (re.compile(r"\bpast\s+(\d+)\s*(h|hr|hours?)\b", re.IGNORECASE), "now-{0}h"),
            (re.compile(r"\byesterday\b", re.IGNORECASE), "now-1d"),
            (re.compile(r"\btoday\b", re.IGNORECASE), "now/d"),
        ]
        
        # Field name patterns
        self.field_patterns = re.compile(
            r"\b(cpu|memory|mem|disk|uptime|storage|network|bandwidth)\b",
            re.IGNORECASE
        )
        
        # Tag pattern (capitalized words that aren't other entities)
        self.tag_pattern = re.compile(r"\btag\s+([A-Z][A-Z0-9_-]*)\b", re.IGNORECASE)
        
        # Resource ID pattern (alphanumeric with dashes/underscores)
        self.resource_id_pattern = re.compile(
            r"\b(?:vm|deployment|resource)\s+([A-Za-z0-9][A-Za-z0-9_-]+)\b",
            re.IGNORECASE
        )

    def _load_onnx_model(self, model_path: str):
        """Load ONNX NER model."""
        if not self.use_onnx:
            return
            
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        
        self.tokenizer = SharedTokenizer()
        
        # Load label mapping from model directory
        model_dir = Path(model_path).parent
        label_mapping_path = model_dir / "label_mapping.json"
        if label_mapping_path.exists():
            import json
            with open(label_mapping_path, "r") as f:
                mapping = json.load(f)
            self.label2id = mapping.get("label2id", self.label2id)
            # Convert string keys to int for id2label
            id2label_raw = mapping.get("id2label", {})
            self.id2label = {int(k): v for k, v in id2label_raw.items()}

    def extract(self, text: str) -> list[Entity]:
        """
        Extract entities from text.

        Args:
            text: Natural language query

        Returns:
            List of Entity objects with types, values, and positions
        """
        # Use ONNX model if available
        if self.session is not None:
            return self._extract_onnx(text)
        
        # Fallback to rule-based extraction (only if enabled)
        if self.use_fallback:
            return self._extract_rules(text)
        
        raise RuntimeError(
            "No model loaded and fallback is disabled. "
            "Train models first: python training/train_from_config.py"
        )

    def _extract_onnx(self, text: str) -> list[Entity]:
        """Extract entities using ONNX NER model."""
        # Tokenize with word alignment
        encoding = self.tokenizer.tokenize_for_ner(text)
        words = encoding["words"]
        word_ids = encoding["word_ids"]
        
        # Prepare ONNX inputs
        ort_inputs = {
            "input_ids": np.array([encoding["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([encoding["attention_mask"]], dtype=np.int64),
        }
        
        # Check for token_type_ids
        input_names = [inp.name for inp in self.session.get_inputs()]
        if "token_type_ids" in input_names:
            token_type_ids = [0] * len(encoding["input_ids"])
            ort_inputs["token_type_ids"] = np.array([token_type_ids], dtype=np.int64)
        
        # Run inference
        outputs = self.session.run(None, ort_inputs)
        logits = outputs[0][0]  # [seq_len, num_labels]
        
        # Get predictions
        predictions = np.argmax(logits, axis=-1)
        
        # Convert to entities with word alignment
        entities = self._predictions_to_entities(words, word_ids, predictions, text)
        
        return entities

    def _predictions_to_entities(
        self,
        words: list[str],
        word_ids: list[Optional[int]],
        predictions: np.ndarray,
        original_text: str,
    ) -> list[Entity]:
        """Convert token predictions to entity objects with word alignment."""
        entities = []
        current_entity = None
        current_words = []
        current_positions = []
        
        prev_word_id = None
        
        for token_idx, (word_id, pred) in enumerate(zip(word_ids, predictions)):
            if word_id is None:
                continue
            
            # Skip if same word as previous token
            if word_id == prev_word_id:
                continue
            
            label = self.id2label.get(pred, "O")
            
            if label.startswith("B-"):
                # Save previous entity if exists
                if current_entity:
                    entities.append(self._finalize_entity(
                        current_entity, current_words, current_positions
                    ))
                
                # Start new entity
                entity_type = label[2:]  # Remove B- prefix
                current_entity = entity_type
                current_words = [words[word_id]]
                current_positions = [word_id]
                
            elif label.startswith("I-") and current_entity:
                entity_type = label[2:]
                if entity_type == current_entity:
                    current_words.append(words[word_id])
                    current_positions.append(word_id)
                else:
                    # Type mismatch, save current and start new
                    entities.append(self._finalize_entity(
                        current_entity, current_words, current_positions
                    ))
                    current_entity = entity_type
                    current_words = [words[word_id]]
                    current_positions = [word_id]
            else:
                # O label or orphan I-
                if current_entity:
                    entities.append(self._finalize_entity(
                        current_entity, current_words, current_positions
                    ))
                    current_entity = None
                    current_words = []
                    current_positions = []
            
            prev_word_id = word_id
        
        # Don't forget last entity
        if current_entity:
            entities.append(self._finalize_entity(
                current_entity, current_words, current_positions
            ))
        
        return entities

    def _finalize_entity(
        self,
        entity_type: str,
        words: list[str],
        positions: list[int],
    ) -> Entity:
        """Create final Entity object."""
        value = " ".join(words)
        normalized = self._normalize_value(entity_type, value)
        
        return Entity(
            type=entity_type,
            value=value,
            position=positions[0] if positions else 0,
            normalized_value=normalized,
        )

    def _normalize_value(self, entity_type: str, value: str):
        """Normalize entity value to canonical form."""
        value_lower = value.lower()
        
        if entity_type == "RESOURCE_TYPE":
            for rtype, data in self.config.get("resource_types", {}).items():
                if value_lower in [a.lower() for a in data.get("aliases", [])]:
                    return rtype
        
        elif entity_type == "STATUS":
            for status, aliases in self.config.get("status_mappings", {}).items():
                if value_lower in [a.lower() for a in aliases]:
                    return status
        
        elif entity_type == "BOOL_OP":
            for op, aliases in self.config.get("bool_operators", {}).items():
                if value_lower in [a.lower() for a in aliases]:
                    return op
        
        elif entity_type == "COMP_OP":
            for op, aliases in self.config.get("comparison_operators", {}).items():
                if value_lower in [a.lower() for a in aliases]:
                    return op
        
        elif entity_type == "TIME_RANGE":
            # Normalize time range expressions to OpenSearch format
            for pattern, fmt in self.time_patterns:
                match = pattern.search(value)
                if match:
                    if match.groups():
                        return fmt.format(match.group(1)) if "{0}" in fmt else fmt
                    else:
                        return fmt
            return value
        
        elif entity_type == "NUMBER":
            # Convert to numeric type
            try:
                if "." in value:
                    return float(value)
                return int(value)
            except ValueError:
                return value
        
        return value

    def _extract_rules(self, text: str) -> list[Entity]:
        """Rule-based entity extraction fallback."""
        entities = []
        words = text.split()
        text_lower = text.lower()
        
        # Track which character ranges have been matched
        matched_ranges = []
        
        def is_overlapping(start: int, end: int) -> bool:
            for ms, me in matched_ranges:
                if start < me and end > ms:
                    return True
            return False
        
        def word_position(char_pos: int) -> int:
            return len(text[:char_pos].split()) - 1 if char_pos > 0 else 0
        
        # Extract time ranges first (higher priority)
        for pattern, fmt in self.time_patterns:
            for match in pattern.finditer(text):
                if is_overlapping(match.start(), match.end()):
                    continue
                matched_ranges.append((match.start(), match.end()))
                
                if match.groups():
                    value = match.group(0)
                    normalized = fmt.format(match.group(1)) if "{0}" in fmt else fmt
                else:
                    value = match.group(0)
                    normalized = fmt
                
                entities.append(Entity(
                    type="TIME_RANGE",
                    value=value,
                    position=word_position(match.start()),
                    start_char=match.start(),
                    end_char=match.end(),
                    normalized_value=normalized,
                ))
        
        # Extract comparison operators
        for op, pattern in self.comp_patterns.items():
            for match in pattern.finditer(text):
                if is_overlapping(match.start(), match.end()):
                    continue
                # Skip common words when they're just connectors
                if match.group(0).lower() in ["is", "are"] and op == "EQ":
                    # Only match if followed by status/adjective
                    continue
                matched_ranges.append((match.start(), match.end()))
                entities.append(Entity(
                    type="COMP_OP",
                    value=match.group(0),
                    position=word_position(match.start()),
                    start_char=match.start(),
                    end_char=match.end(),
                    normalized_value=op,
                ))
        
        # Extract boolean operators
        for op, pattern in self.bool_patterns.items():
            for match in pattern.finditer(text):
                if is_overlapping(match.start(), match.end()):
                    continue
                # Skip "with" in "with tag" - it's a preposition
                if match.group(0).lower() == "with":
                    # Check if followed by "tag" or field name
                    after = text[match.end():match.end()+10].strip().lower()
                    if after.startswith("tag") or self.field_patterns.match(after):
                        continue
                matched_ranges.append((match.start(), match.end()))
                entities.append(Entity(
                    type="BOOL_OP",
                    value=match.group(0),
                    position=word_position(match.start()),
                    start_char=match.start(),
                    end_char=match.end(),
                    normalized_value=op,
                ))
        
        # Extract resource types
        for rtype, pattern in self.resource_patterns.items():
            for match in pattern.finditer(text):
                if is_overlapping(match.start(), match.end()):
                    continue
                matched_ranges.append((match.start(), match.end()))
                entities.append(Entity(
                    type="RESOURCE_TYPE",
                    value=match.group(0),
                    position=word_position(match.start()),
                    start_char=match.start(),
                    end_char=match.end(),
                    normalized_value=rtype,
                ))
        
        # Extract status values
        for status, pattern in self.status_patterns.items():
            for match in pattern.finditer(text):
                if is_overlapping(match.start(), match.end()):
                    continue
                matched_ranges.append((match.start(), match.end()))
                entities.append(Entity(
                    type="STATUS",
                    value=match.group(0),
                    position=word_position(match.start()),
                    start_char=match.start(),
                    end_char=match.end(),
                    normalized_value=status,
                ))
        
        # Extract field names
        for match in self.field_patterns.finditer(text):
            if is_overlapping(match.start(), match.end()):
                continue
            matched_ranges.append((match.start(), match.end()))
            entities.append(Entity(
                type="FIELD_NAME",
                value=match.group(0),
                position=word_position(match.start()),
                start_char=match.start(),
                end_char=match.end(),
                normalized_value=match.group(0).lower(),
            ))
        
        # Extract numbers
        for match in self.number_pattern.finditer(text):
            if is_overlapping(match.start(), match.end()):
                continue
            # Check if this number is part of a time range (already matched)
            in_time = any(
                e.type == "TIME_RANGE" and match.group(0) in e.value
                for e in entities
            )
            if in_time:
                continue
            matched_ranges.append((match.start(), match.end()))
            entities.append(Entity(
                type="NUMBER",
                value=match.group(0),
                position=word_position(match.start()),
                start_char=match.start(),
                end_char=match.end(),
                normalized_value=float(match.group(0)) if "." in match.group(0) else int(match.group(0)),
            ))
        
        # Extract tags
        for match in self.tag_pattern.finditer(text):
            tag_value = match.group(1)
            if is_overlapping(match.start(), match.end()):
                continue
            matched_ranges.append((match.start(), match.end()))
            entities.append(Entity(
                type="TAG",
                value=tag_value,
                position=word_position(match.start()),
                start_char=match.start(),
                end_char=match.end(),
                normalized_value=tag_value.upper(),
            ))
        
        # Extract resource IDs
        for match in self.resource_id_pattern.finditer(text):
            resource_id = match.group(1)
            if is_overlapping(match.start(), match.end()):
                continue
            matched_ranges.append((match.start(), match.end()))
            entities.append(Entity(
                type="RESOURCE_ID",
                value=resource_id,
                position=word_position(match.start()),
                start_char=match.start(),
                end_char=match.end(),
                normalized_value=resource_id,
            ))
        
        # Sort by position
        entities.sort(key=lambda e: e.position)
        
        # Associate comparison operators with following entities
        entities = self._associate_operators(entities)
        
        return entities

    def _associate_operators(self, entities: list[Entity]) -> list[Entity]:
        """Associate comparison operators with their target entities."""
        result = []
        pending_comp_op = None
        pending_bool_op = None
        
        for entity in entities:
            if entity.type == "COMP_OP":
                pending_comp_op = entity.normalized_value
                # Keep NEQ operators in the list for query builder
                if entity.normalized_value == "NEQ":
                    result.append(entity)
            elif entity.type == "BOOL_OP":
                pending_bool_op = entity.normalized_value
                result.append(entity)
            else:
                # Apply pending comparison operator
                if pending_comp_op and entity.type in ("STATUS", "NUMBER", "TAG", "FIELD_NAME"):
                    entity.comp_op = pending_comp_op
                    pending_comp_op = None
                result.append(entity)
        
        return result

    def get_entity_types(self) -> list[str]:
        """Get list of supported entity types."""
        return [t for t in self.ENTITY_TYPES if t != "O" and t.startswith("B-")]
