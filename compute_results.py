#!/usr/bin/env python3
"""
Compute evaluation metrics from JSONL result files.

This script reads evaluation results from JSONL files and computes:
- Exact Match Score
- Edit Similarity Score

Results are displayed overall and grouped by subset and level.

Usage:
    python compute_results.py --results_dir ./results/model-name-python
    python compute_results.py --results_dir ./results/model-name-python --subset cross_file_first
    python compute_results.py --results_dir ./results/model-name-python --level 8k
"""

import json
import fire
from pathlib import Path
from typing import Dict, List, Tuple, Optional, DefaultDict
from collections import defaultdict

from src.metrics.exact_match import exact_match_score
from src.metrics.edit_similarity import edit_similarity_score


def load_jsonl(file_path: str) -> List[Dict]:
    """
    Load data from a JSONL file.
    
    Parameters:
    file_path: Path to the JSONL file
    
    Returns:
    List of dictionaries parsed from JSONL
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"Warning: Skipping invalid JSON line in {file_path}: {e}")
    return data


def compute_metrics_for_data(data: List[Dict]) -> Tuple[float, float, int]:
    """
    Compute exact match and edit similarity scores for a list of results.
    
    Parameters:
    data: List of result dictionaries with 'pred' and 'gt' keys
    
    Returns:
    Tuple of (exact_match_score, edit_similarity_score, total_samples)
    """
    if not data:
        return 0.0, 0.0, 0
    
    predictions = [item.get('pred', '') for item in data]
    ground_truths = [item.get('gt', '') for item in data]
    
    # Filter out None or empty predictions/ground truths
    valid_pairs = [(p, g) for p, g in zip(predictions, ground_truths) if p is not None and g is not None]
    
    if not valid_pairs:
        return 0.0, 0.0, len(data)
    
    valid_predictions, valid_ground_truths = zip(*valid_pairs)
    
    try:
        exact_match = exact_match_score(list(valid_predictions), list(valid_ground_truths))
    except Exception as e:
        print(f"Warning: Error computing exact match: {e}")
        exact_match = 0.0
    
    try:
        edit_sim = edit_similarity_score(list(valid_predictions), list(valid_ground_truths))
    except Exception as e:
        print(f"Warning: Error computing edit similarity: {e}")
        edit_sim = 0.0
    
    return exact_match, edit_sim, len(data)


def print_metrics_table(
    title: str,
    exact_match: float,
    edit_similarity: float,
    total_samples: int,
    indent: int = 0
):
    """
    Print metrics in a formatted table.
    
    Parameters:
    title: Title for this metric group
    exact_match: Exact match score
    edit_similarity: Edit similarity score
    total_samples: Total number of samples
    indent: Number of spaces to indent
    """
    indent_str = " " * indent
    print(f"{indent_str}{'='*60}")
    print(f"{indent_str}{title}")
    print(f"{indent_str}{'='*60}")
    print(f"{indent_str}Total Samples: {total_samples}")
    print(f"{indent_str}Exact Match:    {exact_match:.5f} ({exact_match*100:.2f}%)")
    print(f"{indent_str}Edit Similarity: {edit_similarity:.5f} ({edit_similarity*100:.2f}%)")
    print()


def compute_results(
    results_dir: str,
    subset: Optional[str] = None,
    level: Optional[str] = None
):
    """
    Compute and display evaluation metrics from JSONL result files.
    
    Parameters:
    results_dir: Directory containing JSONL result files
    subset: Optional subset name to filter (e.g., 'cross_file_first', 'in_file')
    level: Optional level to filter (e.g., '2k', '8k', '16k')
    
    Examples:
        python compute_results.py --results_dir ./results/model-name-python
        python compute_results.py --results_dir ./results/model-name-python --subset cross_file_first
        python compute_results.py --results_dir ./results/model-name-python --level 8k
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return
    
    # Find all JSONL files
    jsonl_files = list(results_path.glob("*.jsonl"))
    
    if not jsonl_files:
        print(f"Error: No JSONL files found in {results_dir}")
        return
    
    # Filter by subset if specified
    if subset:
        jsonl_files = [f for f in jsonl_files if subset in f.stem]
        if not jsonl_files:
            print(f"Error: No files found matching subset '{subset}'")
            return
    
    print("="*80)
    print("Evaluation Results Summary")
    print("="*80)
    print(f"Results Directory: {results_dir}")
    if subset:
        print(f"Subset Filter: {subset}")
    if level:
        print(f"Level Filter: {level}")
    print()
    
    # Load and process all data
    all_data: List[Dict] = []
    data_by_subset: DefaultDict[str, List[Dict]] = defaultdict(list)
    data_by_level: DefaultDict[str, List[Dict]] = defaultdict(list)
    data_by_subset_and_level: DefaultDict[str, DefaultDict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    
    for jsonl_file in sorted(jsonl_files):
        subset_name = jsonl_file.stem
        print(f"Loading {jsonl_file.name}...")
        data = load_jsonl(str(jsonl_file))
        
        # Filter by level if specified
        if level:
            data = [item for item in data if item.get('level') == level]
        
        if not data:
            print(f"  Warning: No data found in {jsonl_file.name}")
            continue
        
        all_data.extend(data)
        data_by_subset[subset_name].extend(data)
        
        # Group by level
        for item in data:
            item_level = item.get('level', 'unknown')
            data_by_level[item_level].append(item)
            data_by_subset_and_level[subset_name][item_level].append(item)
        
        print(f"  Loaded {len(data)} samples")
    
    if not all_data:
        print("Error: No data found after filtering")
        return
    
    print()
    print("="*80)
    print("OVERALL RESULTS")
    print("="*80)
    
    # Overall metrics
    overall_exact, overall_edit, overall_total = compute_metrics_for_data(all_data)
    print_metrics_table("Overall", overall_exact, overall_edit, overall_total)
    
    # Metrics by subset
    if len(data_by_subset) > 1:
        print("="*80)
        print("RESULTS BY SUBSET")
        print("="*80)
        for subset_name in sorted(data_by_subset.keys()):
            subset_data = data_by_subset[subset_name]
            exact, edit, total = compute_metrics_for_data(subset_data)
            print_metrics_table(f"Subset: {subset_name}", exact, edit, total, indent=2)
    
    # Metrics by level
    if len(data_by_level) > 1:
        print("="*80)
        print("RESULTS BY LEVEL")
        print("="*80)
        # Sort levels numerically if possible
        def sort_key(level_str):
            try:
                # Extract number from level string (e.g., "8k" -> 8)
                return int(level_str.replace('k', '').replace('K', ''))
            except (ValueError, AttributeError):
                return float('inf')
        
        for level_name in sorted(data_by_level.keys(), key=sort_key):
            level_data = data_by_level[level_name]
            exact, edit, total = compute_metrics_for_data(level_data)
            print_metrics_table(f"Level: {level_name}", exact, edit, total, indent=2)
    
    # Metrics by subset and level
    if len(data_by_subset_and_level) > 1 and any(len(levels) > 1 for levels in data_by_subset_and_level.values()):
        print("="*80)
        print("RESULTS BY SUBSET AND LEVEL")
        print("="*80)
        for subset_name in sorted(data_by_subset_and_level.keys()):
            print(f"\n  Subset: {subset_name}")
            print("  " + "-"*58)
            
            # Sort levels
            def sort_key(level_str):
                try:
                    return int(level_str.replace('k', '').replace('K', ''))
                except (ValueError, AttributeError):
                    return float('inf')
            
            for level_name in sorted(data_by_subset_and_level[subset_name].keys(), key=sort_key):
                level_data = data_by_subset_and_level[subset_name][level_name]
                exact, edit, total = compute_metrics_for_data(level_data)
                print(f"    Level {level_name:>6}: EM={exact:.5f} ({exact*100:>6.2f}%), "
                      f"ES={edit:.5f} ({edit*100:>6.2f}%), N={total}")
    
    print("="*80)
    print("Summary Complete")
    print("="*80)


def main(**kwargs):
    """
    Main function wrapper for Fire CLI.
    """
    compute_results(**kwargs)


if __name__ == "__main__":
    fire.Fire(main)

