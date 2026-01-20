"""Generate training data from config/training.yaml configuration."""

import json
import random
import re
from pathlib import Path
from typing import Optional

import yaml


def load_training_config(config_path: str = "config/training.yaml") -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# INTENT DATA GENERATION
# =============================================================================

def generate_intent_examples(config: dict, seed: Optional[int] = 42) -> list[dict]:
    """
    Generate intent classification training examples from config.
    
    Args:
        config: Training configuration dictionary
        seed: Random seed for reproducibility
    
    Returns:
        List of {"text": str, "label": str} dictionaries
    """
    if seed is not None:
        random.seed(seed)
    
    intents = config.get("intents", {})
    substitutions = config.get("substitutions", {})
    num_examples = config.get("training", {}).get("intent_examples", 5000)
    
    examples = []
    intents_list = list(intents.keys())
    examples_per_intent = num_examples // len(intents_list)
    
    for intent_name, intent_data in intents.items():
        templates = intent_data.get("templates", [])
        if not templates:
            continue
        
        intent_examples = []
        attempts = 0
        max_attempts = examples_per_intent * 10
        
        while len(intent_examples) < examples_per_intent and attempts < max_attempts:
            attempts += 1
            template = random.choice(templates)
            
            # Find all placeholders
            placeholders = set(re.findall(r"\{(\w+)\}", template))
            
            # Substitute values
            text = template
            valid = True
            for placeholder in placeholders:
                if placeholder in substitutions:
                    value = random.choice(substitutions[placeholder])
                    text = text.replace("{" + placeholder + "}", value, 1)
                else:
                    valid = False
                    break
            
            # Skip if any placeholder remains
            if not valid or "{" in text:
                continue
            
            intent_examples.append({
                "text": text,
                "label": intent_name,
            })
        
        examples.extend(intent_examples)
    
    random.shuffle(examples)
    return examples[:num_examples]


# =============================================================================
# NER DATA GENERATION
# =============================================================================

def parse_ner_template(template: str) -> tuple[list[str], list[tuple[int, int, str]]]:
    """
    Parse a NER template with {value:ENTITY_TYPE} annotations.
    
    Returns:
        Tuple of (words list, entity spans)
    """
    pattern = re.compile(r"\{([^:}]+):([^}]+)\}")
    
    words = []
    entities = []
    last_end = 0
    
    for match in pattern.finditer(template):
        # Add words before this entity
        before_text = template[last_end:match.start()].strip()
        if before_text:
            words.extend(before_text.split())
        
        # Add entity words
        entity_value = match.group(1)
        entity_type = match.group(2)
        entity_words = entity_value.split()
        
        start_idx = len(words)
        words.extend(entity_words)
        end_idx = len(words)
        
        entities.append((start_idx, end_idx, entity_type))
        last_end = match.end()
    
    # Add remaining words
    remaining = template[last_end:].strip()
    if remaining:
        words.extend(remaining.split())
    
    return words, entities


def spans_to_bio_labels(words: list[str], entities: list[tuple[int, int, str]]) -> list[str]:
    """Convert entity spans to BIO labels."""
    labels = ["O"] * len(words)
    
    for start, end, entity_type in entities:
        for i in range(start, min(end, len(words))):
            if i == start:
                labels[i] = f"B-{entity_type}"
            else:
                labels[i] = f"I-{entity_type}"
    
    return labels


def augment_ner_template(template: str, entity_variations: dict, num_variations: int = 5) -> list[str]:
    """Generate variations of a NER template by substituting entity values."""
    variations = [template]
    pattern = re.compile(r"\{([^:}]+):([^}]+)\}")
    
    for _ in range(num_variations - 1):
        new_template = template
        
        for match in pattern.finditer(template):
            original_value = match.group(1)
            entity_type = match.group(2)
            
            # Get variations for this entity type
            type_variations = entity_variations.get(entity_type, [[original_value, original_value]])
            
            # Pick a random variation
            new_value = random.choice(type_variations)[0]
            new_template = new_template.replace(
                f"{{{original_value}:{entity_type}}}",
                f"{{{new_value}:{entity_type}}}",
                1
            )
        
        if new_template not in variations:
            variations.append(new_template)
    
    return variations


def generate_ner_examples(config: dict, seed: Optional[int] = 42) -> tuple[list[dict], list[str]]:
    """
    Generate NER training examples from config.
    
    Args:
        config: Training configuration dictionary
        seed: Random seed
    
    Returns:
        Tuple of (examples list, label list)
    """
    if seed is not None:
        random.seed(seed)
    
    ner_templates = config.get("ner_templates", [])
    entity_variations = config.get("entity_variations", {})
    num_examples = config.get("training", {}).get("ner_examples", 10000)
    variations_per_template = config.get("training", {}).get("ner_variations_per_template", 10)
    
    # Generate augmented templates
    all_templates = []
    for template in ner_templates:
        variations = augment_ner_template(template, entity_variations, variations_per_template)
        all_templates.extend(variations)
    
    # Generate examples
    examples = []
    while len(examples) < num_examples:
        template = random.choice(all_templates)
        words, entities = parse_ner_template(template)
        labels = spans_to_bio_labels(words, entities)
        
        examples.append({
            "tokens": words,
            "ner_tags": labels,
        })
    
    random.shuffle(examples)
    examples = examples[:num_examples]
    
    # Build label list
    label_set = {"O"}
    for entity_type in entity_variations.keys():
        label_set.add(f"B-{entity_type}")
        label_set.add(f"I-{entity_type}")
    labels = sorted(list(label_set), key=lambda x: (x != "O", x))
    
    return examples, labels


# =============================================================================
# SAVE FUNCTIONS
# =============================================================================

def save_jsonl(examples: list[dict], output_path: str):
    """Save examples to JSONL file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")
    
    print(f"Saved {len(examples)} examples to {output_path}")


def split_data(
    examples: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: Optional[int] = 42,
) -> tuple[list, list, list]:
    """Split data into train/val/test sets."""
    if seed is not None:
        random.seed(seed)
    
    examples = examples.copy()
    random.shuffle(examples)
    
    n = len(examples)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    return examples[:train_end], examples[train_end:val_end], examples[val_end:]


def generate_all_data(config_path: str = "config/training.yaml", seed: int = 42):
    """Generate all training data from config."""
    print(f"Loading config from {config_path}...")
    config = load_training_config(config_path)
    
    data_dir = Path(config.get("training", {}).get("data_dir", "data"))
    
    # Generate intent data
    print("\n=== Generating Intent Classification Data ===")
    intent_examples = generate_intent_examples(config, seed)
    train, val, test = split_data(intent_examples, seed=seed)
    
    intent_dir = data_dir / "intent"
    save_jsonl(train, intent_dir / "train.jsonl")
    save_jsonl(val, intent_dir / "val.jsonl")
    save_jsonl(test, intent_dir / "test.jsonl")
    
    # Save intent labels
    intents = list(config.get("intents", {}).keys())
    with open(intent_dir / "labels.json", "w") as f:
        json.dump(intents, f, indent=2)
    
    print(f"Intent data: {len(train)} train, {len(val)} val, {len(test)} test")
    
    # Generate NER data
    print("\n=== Generating NER Data ===")
    ner_examples, ner_labels = generate_ner_examples(config, seed)
    train, val, test = split_data(ner_examples, seed=seed)
    
    ner_dir = data_dir / "ner"
    save_jsonl(train, ner_dir / "train.jsonl")
    save_jsonl(val, ner_dir / "val.jsonl")
    save_jsonl(test, ner_dir / "test.jsonl")
    
    # Save NER labels
    with open(ner_dir / "labels.json", "w") as f:
        json.dump(ner_labels, f, indent=2)
    
    print(f"NER data: {len(train)} train, {len(val)} val, {len(test)} test")
    print(f"NER labels: {len(ner_labels)}")
    
    print("\n=== Data Generation Complete ===")
    print(f"Data saved to: {data_dir}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate training data from config")
    parser.add_argument("--config", type=str, default="config/training.yaml",
                        help="Path to training config YAML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    generate_all_data(args.config, args.seed)


if __name__ == "__main__":
    main()
