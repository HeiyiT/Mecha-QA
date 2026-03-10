"""
Generate aero_sentence_kg.jsonl for training the m3e scoring model.

This script builds sentence-triple pairs with relevance labels from:
1. AeroQA question-answer CSV files (from KITLM/AeroQA/)
2. AviationKG knowledge graph triples (from KITLM/data/AviationKG/aviationKG.txt)

Output format (JSONL):
    {"sentence1": "<question>", "sentence2": "<serialized_triple>", "label": 0 or 1}

    - sentence1: the question text
    - sentence2: the knowledge graph triple as a string, e.g. "['entity', 'predicate', 'object']"
    - label: 1 if the triple is relevant to answering the question, 0 otherwise

A triple is considered relevant (label=1) if its object (value) matches the answer.

Usage:
    python generate_aero_sentence_kg.py \
        --kg_path ../KITLM/data/AviationKG/aviationKG.txt \
        --qa_dir ../KITLM/AeroQA/1hop \
        --output aero_sentence_kg.jsonl \
        --splits train dev
"""

import argparse
import csv
import json
import re
from collections import defaultdict


def load_kg(kg_path):
    """
    Load the aviation knowledge graph from a TSV file.

    Returns a dict mapping entity -> list of (subject, predicate, object) triples.
    """
    kg = defaultdict(list)
    with open(kg_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            subject, predicate, obj = parts
            kg[subject].append((subject, predicate, obj))
    return kg


def extract_entities(question):
    """
    Extract entities enclosed in square brackets from the question.
    e.g. "What is the total injury associated with [AccidentNumber_FTW03LA034]?"
    -> ["AccidentNumber_FTW03LA034"]
    """
    return re.findall(r"\[([^\]]+)\]", question)


def is_relevant(triple_obj, answer):
    """
    Determine if a triple is relevant to the answer.
    A triple is relevant if its object matches the answer (case-insensitive, stripped).
    """
    return triple_obj.strip().lower() == answer.strip().lower()


def load_qa_csv(qa_path):
    """
    Load question-answer pairs from AeroQA CSV file.
    Returns list of (question, answer) tuples.
    """
    qa_pairs = []
    with open(qa_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header
        for row in reader:
            if len(row) >= 2:
                question = row[0]
                answer = row[-1]
                qa_pairs.append((question, answer))
    return qa_pairs


def generate_samples(qa_pairs, kg):
    """
    Generate training samples for the scoring model.

    For each question:
    1. Extract entity from [entity] in the question
    2. Look up all triples in KG where entity is the subject
    3. Label each triple: 1 if its object matches the answer, 0 otherwise

    Returns list of dicts with keys: sentence1, sentence2, label
    """
    samples = []
    skipped = 0

    for question, answer in qa_pairs:
        entities = extract_entities(question)
        if not entities:
            skipped += 1
            continue

        question_has_triples = False
        for entity in entities:
            triples = kg.get(entity, [])
            if not triples:
                continue

            question_has_triples = True
            for subj, pred, obj in triples:
                triple_str = str([subj, pred, obj])
                label = 1 if is_relevant(obj, answer) else 0
                samples.append({
                    "sentence1": question,
                    "sentence2": triple_str,
                    "label": label,
                })

        if not question_has_triples:
            skipped += 1

    return samples, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Generate aero_sentence_kg.jsonl for m3e scoring model training"
    )
    parser.add_argument(
        "--kg_path",
        type=str,
        required=True,
        help="Path to aviationKG.txt (TSV: subject, predicate, object)",
    )
    parser.add_argument(
        "--qa_dir",
        type=str,
        required=True,
        help="Directory containing AeroQA CSV files (e.g., AeroQA/1hop/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="aero_sentence_kg.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev"],
        help="Which splits to use (e.g., train dev test)",
    )
    args = parser.parse_args()

    # Load knowledge graph
    print(f"Loading knowledge graph from {args.kg_path}...")
    kg = load_kg(args.kg_path)
    print(f"  Loaded {sum(len(v) for v in kg.values())} triples for {len(kg)} entities")

    # Load QA pairs from specified splits
    all_qa_pairs = []
    for split in args.splits:
        qa_path = f"{args.qa_dir}/qa_{split}.csv"
        try:
            qa_pairs = load_qa_csv(qa_path)
            print(f"  Loaded {len(qa_pairs)} QA pairs from {qa_path}")
            all_qa_pairs.extend(qa_pairs)
        except FileNotFoundError:
            print(f"  WARNING: {qa_path} not found, skipping")

    print(f"Total QA pairs: {len(all_qa_pairs)}")

    # Generate samples
    print("Generating training samples...")
    samples, skipped = generate_samples(all_qa_pairs, kg)

    # Count label distribution
    pos = sum(1 for s in samples if s["label"] == 1)
    neg = len(samples) - pos
    print(f"  Generated {len(samples)} samples (positive: {pos}, negative: {neg})")
    print(f"  Skipped {skipped} questions (no entity or no triples found)")

    # Write output
    with open(args.output, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
