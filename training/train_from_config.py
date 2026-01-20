#!/usr/bin/env python3
"""
Unified training script that reads from config/training.yaml.

Usage:
    python training/train_from_config.py                    # Full pipeline
    python training/train_from_config.py --skip-data        # Skip data generation
    python training/train_from_config.py --skip-export      # Skip ONNX export
    python training/train_from_config.py --intent-only      # Train only intent
    python training/train_from_config.py --ner-only         # Train only NER
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))


def load_config(config_path: str = "config/training.yaml") -> dict:
    """Load training configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_data(config: dict, seed: int = 42):
    """Generate training data from config."""
    print("\n" + "=" * 60)
    print("STEP 1: GENERATING TRAINING DATA")
    print("=" * 60)
    
    from generate_from_config import generate_all_data
    generate_all_data(seed=seed)


def train_intent_model(config: dict):
    """Train intent classification model."""
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING INTENT CLASSIFIER")
    print("=" * 60)
    
    # Check for training dependencies
    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            DataCollatorWithPadding,
        )
    except ImportError as e:
        print(f"Error: Training dependencies not installed: {e}")
        print("Install with: pip install torch transformers datasets accelerate")
        return False
    
    training_cfg = config.get("training", {})
    data_dir = Path(training_cfg.get("data_dir", "data")) / "intent"
    output_dir = Path(training_cfg.get("models_dir", "models")) / "intent"
    
    model_name = training_cfg.get("base_model", "prajjwal1/bert-tiny")
    num_epochs = int(training_cfg.get("epochs", 5))
    batch_size = int(training_cfg.get("batch_size_intent", 32))
    learning_rate = float(training_cfg.get("learning_rate", 5e-5))
    max_length = int(training_cfg.get("max_seq_length", 128))
    
    # Load data
    def load_jsonl(path):
        examples = []
        with open(path, "r") as f:
            for line in f:
                examples.append(json.loads(line))
        return examples
    
    print(f"Loading data from {data_dir}...")
    train_data = Dataset.from_list(load_jsonl(data_dir / "train.jsonl"))
    val_data = Dataset.from_list(load_jsonl(data_dir / "val.jsonl"))
    
    # Get label mapping
    labels = sorted(set(train_data["label"]))
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}
    
    print(f"Labels: {labels}")
    
    # Load tokenizer and model
    print(f"Loading model {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Tokenize
    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        tokenized["labels"] = [label2id[label] for label in examples["label"]]
        return tokenized
    
    print("Tokenizing datasets...")
    train_tokenized = train_data.map(tokenize_function, batched=True, remove_columns=["text", "label"])
    val_tokenized = val_data.map(tokenize_function, batched=True, remove_columns=["text", "label"])
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        push_to_hub=False,
        logging_steps=100,
        report_to=[],
    )
    
    # Metrics
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = predictions.argmax(axis=-1)
        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}
    
    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    
    print("Starting training...")
    trainer.train()
    
    # Save
    final_output = output_dir / "final"
    trainer.save_model(final_output)
    tokenizer.save_pretrained(final_output)
    
    with open(final_output / "label_mapping.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f, indent=2)
    
    print(f"Model saved to {final_output}")
    return True


def train_ner_model(config: dict):
    """Train NER model."""
    print("\n" + "=" * 60)
    print("STEP 3: TRAINING NER MODEL")
    print("=" * 60)
    
    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            DataCollatorForTokenClassification,
        )
    except ImportError as e:
        print(f"Error: Training dependencies not installed: {e}")
        return False
    
    training_cfg = config.get("training", {})
    data_dir = Path(training_cfg.get("data_dir", "data")) / "ner"
    output_dir = Path(training_cfg.get("models_dir", "models")) / "ner"
    
    model_name = training_cfg.get("base_model", "prajjwal1/bert-tiny")
    num_epochs = int(training_cfg.get("epochs", 5))
    batch_size = int(training_cfg.get("batch_size_ner", 16))
    learning_rate = float(training_cfg.get("learning_rate", 5e-5))
    max_length = int(training_cfg.get("max_seq_length", 128))
    
    # Load data
    def load_jsonl(path):
        examples = []
        with open(path, "r") as f:
            for line in f:
                examples.append(json.loads(line))
        return examples
    
    print(f"Loading data from {data_dir}...")
    train_data = Dataset.from_list(load_jsonl(data_dir / "train.jsonl"))
    val_data = Dataset.from_list(load_jsonl(data_dir / "val.jsonl"))
    
    with open(data_dir / "labels.json", "r") as f:
        labels = json.load(f)
    
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}
    
    print(f"Labels ({len(labels)}): {labels[:5]}...")
    
    # Load tokenizer and model
    print(f"Loading model {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Tokenize and align labels
    def tokenize_and_align_labels(examples):
        tokenized = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        
        all_labels = []
        for i, labels_list in enumerate(examples["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=i)
            label_ids = []
            previous_word_idx = None
            
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    if word_idx < len(labels_list):
                        label_ids.append(label2id.get(labels_list[word_idx], 0))
                    else:
                        label_ids.append(-100)
                else:
                    if word_idx < len(labels_list):
                        label = labels_list[word_idx]
                        if label.startswith("B-"):
                            label = "I-" + label[2:]
                        label_ids.append(label2id.get(label, 0))
                    else:
                        label_ids.append(-100)
                
                previous_word_idx = word_idx
            
            all_labels.append(label_ids)
        
        tokenized["labels"] = all_labels
        return tokenized
    
    print("Tokenizing datasets...")
    train_tokenized = train_data.map(tokenize_and_align_labels, batched=True, remove_columns=["tokens", "ner_tags"])
    val_tokenized = val_data.map(tokenize_and_align_labels, batched=True, remove_columns=["tokens", "ner_tags"])
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        push_to_hub=False,
        logging_steps=100,
        report_to=[],
    )
    
    # Metrics
    import numpy as np
    
    def compute_metrics(eval_pred):
        predictions, labels_arr = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        true_predictions = []
        true_labels = []
        
        for prediction, label in zip(predictions, labels_arr):
            for pred, lab in zip(prediction, label):
                if lab != -100:
                    true_predictions.append(pred)
                    true_labels.append(lab)
        
        true_predictions = np.array(true_predictions)
        true_labels = np.array(true_labels)
        
        accuracy = (true_predictions == true_labels).mean()
        
        non_o_mask = true_labels != label2id.get("O", 0)
        if non_o_mask.sum() > 0:
            non_o_correct = ((true_predictions == true_labels) & non_o_mask).sum()
            non_o_pred = (true_predictions != label2id.get("O", 0)).sum()
            non_o_true = non_o_mask.sum()
            
            precision = non_o_correct / max(non_o_pred, 1)
            recall = non_o_correct / max(non_o_true, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        else:
            f1 = 0.0
        
        return {"accuracy": accuracy, "f1": f1}
    
    # Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    
    print("Starting training...")
    trainer.train()
    
    # Save
    final_output = output_dir / "final"
    trainer.save_model(final_output)
    tokenizer.save_pretrained(final_output)
    
    with open(final_output / "label_mapping.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f, indent=2)
    
    print(f"Model saved to {final_output}")
    return True


def export_to_onnx(config: dict):
    """Export models to ONNX with quantization."""
    print("\n" + "=" * 60)
    print("STEP 4: EXPORTING TO ONNX")
    print("=" * 60)
    
    training_cfg = config.get("training", {})
    models_dir = Path(training_cfg.get("models_dir", "models"))
    onnx_dir = Path(training_cfg.get("onnx_dir", "models/onnx"))
    quantize = training_cfg.get("quantize", True)
    
    try:
        from export_onnx import export_intent_model, export_ner_model
    except ImportError as e:
        print(f"Error: Export dependencies not installed: {e}")
        return False
    
    # Export intent model
    intent_model_path = models_dir / "intent" / "final"
    if intent_model_path.exists():
        print(f"\nExporting intent model from {intent_model_path}...")
        export_intent_model(
            model_path=str(intent_model_path),
            output_dir=str(onnx_dir / "intent"),
            quantize=quantize,
        )
    else:
        print(f"Warning: Intent model not found at {intent_model_path}")
    
    # Export NER model
    ner_model_path = models_dir / "ner" / "final"
    if ner_model_path.exists():
        print(f"\nExporting NER model from {ner_model_path}...")
        export_ner_model(
            model_path=str(ner_model_path),
            output_dir=str(onnx_dir / "ner"),
            quantize=quantize,
        )
    else:
        print(f"Warning: NER model not found at {ner_model_path}")
    
    return True


def print_summary(config: dict):
    """Print training summary."""
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    training_cfg = config.get("training", {})
    onnx_dir = Path(training_cfg.get("onnx_dir", "models/onnx"))
    
    print(f"""
Models saved to:
  - Intent: {onnx_dir / 'intent' / 'model.onnx'}
  - NER:    {onnx_dir / 'ner' / 'model.onnx'}

To start the server:
  python -m uvicorn src.main:app --host 0.0.0.0 --port 8080

To test:
  curl -X POST http://localhost:8080/query \\
    -H "Content-Type: application/json" \\
    -d '{{"text": "show vms which are running"}}'
""")


def main():
    parser = argparse.ArgumentParser(
        description="Train models from config/training.yaml",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python training/train_from_config.py                    # Full pipeline
  python training/train_from_config.py --skip-data        # Skip data generation
  python training/train_from_config.py --intent-only      # Train only intent model
  python training/train_from_config.py --ner-only         # Train only NER model
        """
    )
    parser.add_argument("--config", type=str, default="config/training.yaml",
                        help="Path to training config")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-data", action="store_true",
                        help="Skip data generation (use existing data)")
    parser.add_argument("--skip-export", action="store_true",
                        help="Skip ONNX export")
    parser.add_argument("--intent-only", action="store_true",
                        help="Train only intent classifier")
    parser.add_argument("--ner-only", action="store_true",
                        help="Train only NER model")
    
    args = parser.parse_args()
    
    # Load config
    print(f"Loading config from {args.config}...")
    config = load_config(args.config)
    
    # Print configuration
    training_cfg = config.get("training", {})
    print(f"""
Configuration:
  Base model:     {training_cfg.get('base_model', 'prajjwal1/bert-tiny')}
  Intent examples: {training_cfg.get('intent_examples', 5000)}
  NER examples:    {training_cfg.get('ner_examples', 10000)}
  Epochs:          {training_cfg.get('epochs', 5)}
  Quantize:        {training_cfg.get('quantize', True)}
""")
    
    # Step 1: Generate data
    if not args.skip_data:
        generate_data(config, args.seed)
    else:
        print("\nSkipping data generation (--skip-data)")
    
    # Step 2: Train intent model
    if not args.ner_only:
        if not train_intent_model(config):
            print("Intent training failed!")
            return 1
    
    # Step 3: Train NER model
    if not args.intent_only:
        if not train_ner_model(config):
            print("NER training failed!")
            return 1
    
    # Step 4: Export to ONNX
    if not args.skip_export:
        if not export_to_onnx(config):
            print("ONNX export failed!")
            return 1
    else:
        print("\nSkipping ONNX export (--skip-export)")
    
    # Print summary
    print_summary(config)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
