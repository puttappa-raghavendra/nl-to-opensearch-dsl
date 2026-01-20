"""Intent classifier using TinyBERT with ONNX Runtime for fast inference."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from .tokenizer import SharedTokenizer


class IntentClassifier:
    """
    Intent classifier for natural language queries.
    
    Classifies queries into intents:
    - SEARCH: List/show resources
    - COUNT: Count resources
    - AGGREGATE: Group/aggregate resources
    - STATUS: Get status of specific resource
    """

    # Intent labels
    INTENTS = ["SEARCH", "COUNT", "AGGREGATE", "STATUS"]
    
    # Default model paths
    DEFAULT_MODEL_PATH = "models/onnx/intent/model.onnx"
    DEFAULT_CONFIG_PATH = "config/intents.yaml"
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        use_onnx: bool = True,
        use_fallback: bool = False,
    ):
        """
        Initialize the intent classifier.

        Args:
            model_path: Path to ONNX model file (auto-detects from default path if not provided)
            config_path: Path to intents config YAML
            use_onnx: Whether to use ONNX Runtime for inference
            use_fallback: If True, use rule-based fallback when model not found.
                          If False (default), raise error when model not found.
        """
        self.use_onnx = use_onnx and ort is not None
        self.use_fallback = use_fallback
        self.session = None
        self.tokenizer = None
        
        # Auto-detect model path
        self.model_path = self._resolve_model_path(model_path)
        
        # Load config
        config_path = config_path or self._find_config_path()
        self.config = self._load_config(config_path)
        self.label2id = self.config.get("label2id", {intent: i for i, intent in enumerate(self.INTENTS)})
        self.id2label = self.config.get("id2label", {i: intent for i, intent in enumerate(self.INTENTS)})
        
        # Load model
        if self.model_path and Path(self.model_path).exists():
            self._load_onnx_model(self.model_path)
        elif not self.use_fallback:
            raise FileNotFoundError(
                f"Intent model not found. Expected at: {self.DEFAULT_MODEL_PATH}\n"
                "Train models first: python training/train_from_config.py\n"
                "Or use use_fallback=True for rule-based classification."
            )
        
        # Build keyword patterns from config (for fallback)
        self._build_keyword_patterns()
    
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
        """Load intent configuration from YAML."""
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        
        # Default config
        return {
            "intents": {
                "SEARCH": {"keywords": ["show", "list", "find", "get", "display", "fetch", "all"]},
                "COUNT": {"keywords": ["how many", "count", "number of", "total"]},
                "AGGREGATE": {"keywords": ["group by", "aggregate", "breakdown", "by status", "by tag"]},
                "STATUS": {"keywords": ["what's the status", "status of", "check", "is it"]},
            },
            "label2id": {"SEARCH": 0, "COUNT": 1, "AGGREGATE": 2, "STATUS": 3},
            "id2label": {0: "SEARCH", 1: "COUNT", 2: "AGGREGATE", 3: "STATUS"},
        }

    def _build_keyword_patterns(self):
        """Build keyword patterns for rule-based fallback."""
        self.keyword_patterns = {}
        intents = self.config.get("intents", {})
        for intent, data in intents.items():
            keywords = data.get("keywords", [])
            self.keyword_patterns[intent] = [kw.lower() for kw in keywords]

    def _load_onnx_model(self, model_path: str):
        """Load ONNX model for inference."""
        if not self.use_onnx:
            return
            
        # Configure ONNX Runtime for minimal memory footprint
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        
        # Use CPU provider for edge deployment
        providers = ["CPUExecutionProvider"]
        
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
        
        # Initialize tokenizer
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

    def classify(self, text: str) -> dict:
        """
        Classify the intent of a query.

        Args:
            text: Natural language query

        Returns:
            Dictionary with intent, confidence, and all scores
        """
        # Use ONNX model if available
        if self.session is not None:
            return self._classify_onnx(text)
        
        # Fallback to rule-based classification (only if enabled)
        if self.use_fallback:
            return self._classify_rules(text)
        
        raise RuntimeError(
            "No model loaded and fallback is disabled. "
            "Train models first: python training/train_from_config.py"
        )

    def _classify_onnx(self, text: str) -> dict:
        """Classify using ONNX model."""
        # Tokenize input
        inputs = self.tokenizer.tokenize(text, return_tensors=None)
        
        # Prepare inputs for ONNX
        ort_inputs = {
            "input_ids": np.array([inputs["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([inputs["attention_mask"]], dtype=np.int64),
        }
        
        # Check if model expects token_type_ids
        input_names = [inp.name for inp in self.session.get_inputs()]
        if "token_type_ids" in input_names:
            token_type_ids = inputs.get("token_type_ids", [0] * len(inputs["input_ids"]))
            ort_inputs["token_type_ids"] = np.array([token_type_ids], dtype=np.int64)
        
        # Run inference
        outputs = self.session.run(None, ort_inputs)
        logits = outputs[0][0]
        
        # Apply softmax for probabilities
        probs = self._softmax(logits)
        
        # Get best prediction
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        
        return {
            "intent": self.id2label.get(pred_idx, self.INTENTS[pred_idx]),
            "confidence": confidence,
            "scores": {
                self.id2label.get(i, self.INTENTS[i]): float(p)
                for i, p in enumerate(probs)
            },
        }

    def _classify_rules(self, text: str) -> dict:
        """Rule-based classification fallback."""
        text_lower = text.lower()
        scores = {intent: 0.0 for intent in self.INTENTS}
        
        # Score based on keyword matches
        for intent, keywords in self.keyword_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    # Longer keywords get higher weight
                    weight = len(keyword.split())
                    scores[intent] += weight
        
        # Normalize scores
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        else:
            # Default to SEARCH if no matches
            scores["SEARCH"] = 1.0
        
        # Get best prediction
        best_intent = max(scores, key=scores.get)
        
        return {
            "intent": best_intent,
            "confidence": scores[best_intent],
            "scores": scores,
        }

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Compute softmax values."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def get_intent_list(self) -> list:
        """Get list of supported intents."""
        return self.INTENTS.copy()
