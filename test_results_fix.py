#!/usr/bin/env python3
"""
Test script to verify that the results file conversion works correctly.
"""

import sys
import os
import json

# Add the lavis_tool directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'lavis_tool'))

# Import the function we want to test
from caption import coco_caption_eval

def test_results_conversion():
    """Test that the results file conversion works correctly."""
    
    # Test with existing files
    gt_path = "json/coco_caption_test_gt_adv.json"
    results_path = "results/coco_caption/anyattack/test_epochbest.json"
    
    if not os.path.exists(gt_path):
        print(f"Ground truth file {gt_path} not found. Please run from the project root directory.")
        return False
    
    if not os.path.exists(results_path):
        print(f"Results file {results_path} not found. Please run evaluation first.")
        return False
    
    print("Testing results file conversion...")
    print(f"Ground truth: {gt_path}")
    print(f"Results: {results_path}")
    
    # Check results file format
    print("\n1. Checking results file format...")
    with open(results_path, 'r') as f:
        results_data = json.load(f)
    
    print(f"Results file type: {type(results_data)}")
    print(f"Number of results: {len(results_data)}")
    if len(results_data) > 0:
        print(f"First result: {results_data[0]}")
        print(f"Keys in first result: {list(results_data[0].keys())}")
    
    # Test the conversion function
    print("\n2. Testing coco_caption_eval function...")
    try:
        # This should now work without KeyError
        result = coco_caption_eval(gt_path, results_path, "test")
        if result is not None:
            print("✓ Results file conversion successful!")
            print("✓ Evaluation completed without KeyError")
            return True
        else:
            print("✗ Evaluation failed")
            return False
    except Exception as e:
        print(f"✗ Error during evaluation: {e}")
        return False

if __name__ == "__main__":
    test_results_conversion()
