"""Export trained models to ONNX with INT8 quantization."""

import json
import shutil
from pathlib import Path
from typing import Optional

# Check for dependencies
try:
    import torch
    import onnx
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
    from onnxruntime.quantization import quantize_dynamic, QuantType
    HAS_EXPORT_DEPS = True
except ImportError:
    HAS_EXPORT_DEPS = False


def export_to_onnx(
    model_path: str,
    output_path: str,
    model_type: str = "sequence_classification",
    max_length: int = 128,
    quantize: bool = True,
    opset_version: int = 17,
):
    """
    Export a transformers model to ONNX format.

    Args:
        model_path: Path to the trained model directory
        output_path: Output path for ONNX model
        model_type: Type of model ('sequence_classification' or 'token_classification')
        max_length: Maximum sequence length
        quantize: Whether to apply INT8 quantization
        opset_version: ONNX opset version
    """
    if not HAS_EXPORT_DEPS:
        raise RuntimeError(
            "Export dependencies not installed. "
            "Install with: pip install torch onnx onnxruntime"
        )
    
    model_path = Path(model_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from {model_path}...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load model based on type
    if model_type == "sequence_classification":
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
    elif model_type == "token_classification":
        model = AutoModelForTokenClassification.from_pretrained(model_path)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.eval()
    
    # Create dummy input
    dummy_text = "show vms which are running"
    inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    
    # Determine input names
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size"},
        "attention_mask": {0: "batch_size"},
    }
    
    # Check if model uses token_type_ids
    if "token_type_ids" in inputs:
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch_size"}
    
    # Output names
    output_names = ["logits"]
    dynamic_axes["logits"] = {0: "batch_size"}
    
    # Prepare input tuple
    input_tuple = tuple(inputs[name] for name in input_names)
    
    # Export to ONNX
    onnx_path = output_path.with_suffix(".onnx") if not str(output_path).endswith(".onnx") else output_path
    temp_onnx_path = onnx_path.with_suffix(".temp.onnx")
    
    print(f"Exporting to ONNX...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            input_tuple,
            str(temp_onnx_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
        )
    
    # Verify the model
    print("Verifying ONNX model...")
    onnx_model = onnx.load(str(temp_onnx_path))
    onnx.checker.check_model(onnx_model)
    
    # Quantize if requested
    if quantize:
        print("Applying INT8 quantization...")
        try:
            # Pre-process: run shape inference first
            from onnx import shape_inference
            inferred_model = shape_inference.infer_shapes(onnx_model)
            onnx.save(inferred_model, str(temp_onnx_path))
            
            quantize_dynamic(
                str(temp_onnx_path),
                str(onnx_path),
                weight_type=QuantType.QInt8,
            )
            temp_onnx_path.unlink()
        except Exception as e:
            print(f"Warning: Quantization failed ({e}), using unquantized model")
            shutil.move(str(temp_onnx_path), str(onnx_path))
    else:
        shutil.move(str(temp_onnx_path), str(onnx_path))
    
    # Get file size
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"ONNX model saved to {onnx_path} ({size_mb:.2f} MB)")
    
    # Copy tokenizer files
    tokenizer_output = onnx_path.parent / "tokenizer"
    tokenizer.save_pretrained(tokenizer_output)
    print(f"Tokenizer saved to {tokenizer_output}")
    
    # Copy label mapping if exists
    label_mapping_path = model_path / "label_mapping.json"
    if label_mapping_path.exists():
        shutil.copy(label_mapping_path, onnx_path.parent / "label_mapping.json")
        print(f"Label mapping copied to {onnx_path.parent}")
    
    return onnx_path


def export_intent_model(
    model_path: str = "models/intent/final",
    output_dir: str = "models/onnx/intent",
    quantize: bool = True,
):
    """Export intent classification model to ONNX."""
    output_path = Path(output_dir) / "model.onnx"
    return export_to_onnx(
        model_path=model_path,
        output_path=output_path,
        model_type="sequence_classification",
        quantize=quantize,
    )


def export_ner_model(
    model_path: str = "models/ner/final",
    output_dir: str = "models/onnx/ner",
    quantize: bool = True,
):
    """Export NER model to ONNX."""
    output_path = Path(output_dir) / "model.onnx"
    return export_to_onnx(
        model_path=model_path,
        output_path=output_path,
        model_type="token_classification",
        quantize=quantize,
    )


def verify_onnx_model(onnx_path: str, test_text: str = "show vms which are running"):
    """
    Verify ONNX model works correctly.

    Args:
        onnx_path: Path to ONNX model
        test_text: Test input text
    """
    import onnxruntime as ort
    import numpy as np
    
    onnx_path = Path(onnx_path)
    tokenizer_path = onnx_path.parent / "tokenizer"
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # Create session
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    
    # Tokenize
    inputs = tokenizer(
        test_text,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    
    # Prepare inputs
    ort_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
    }
    
    # Add token_type_ids if needed
    input_names = [inp.name for inp in session.get_inputs()]
    if "token_type_ids" in input_names and "token_type_ids" in inputs:
        ort_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)
    
    # Run inference
    outputs = session.run(None, ort_inputs)
    logits = outputs[0]
    
    print(f"Input: {test_text}")
    print(f"Output shape: {logits.shape}")
    print(f"Output (first 5): {logits[0][:5]}")
    
    # Load label mapping
    label_mapping_path = onnx_path.parent / "label_mapping.json"
    if label_mapping_path.exists():
        with open(label_mapping_path, "r") as f:
            mapping = json.load(f)
        id2label = mapping.get("id2label", {})
        
        # For sequence classification
        if len(logits.shape) == 2:
            pred_id = int(np.argmax(logits[0]))
            pred_label = id2label.get(str(pred_id), f"ID_{pred_id}")
            print(f"Prediction: {pred_label}")
    
    return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Export models to ONNX")
    parser.add_argument("--model-type", type=str, choices=["intent", "ner", "both"], default="both")
    parser.add_argument("--intent-model", type=str, default="models/intent/final")
    parser.add_argument("--ner-model", type=str, default="models/ner/final")
    parser.add_argument("--output-dir", type=str, default="models/onnx")
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--verify", action="store_true")
    
    args = parser.parse_args()
    
    quantize = not args.no_quantize
    
    if args.model_type in ("intent", "both"):
        if Path(args.intent_model).exists():
            intent_path = export_intent_model(
                model_path=args.intent_model,
                output_dir=f"{args.output_dir}/intent",
                quantize=quantize,
            )
            if args.verify:
                verify_onnx_model(intent_path)
        else:
            print(f"Intent model not found at {args.intent_model}")
    
    if args.model_type in ("ner", "both"):
        if Path(args.ner_model).exists():
            ner_path = export_ner_model(
                model_path=args.ner_model,
                output_dir=f"{args.output_dir}/ner",
                quantize=quantize,
            )
            if args.verify:
                verify_onnx_model(ner_path)
        else:
            print(f"NER model not found at {args.ner_model}")


if __name__ == "__main__":
    main()
