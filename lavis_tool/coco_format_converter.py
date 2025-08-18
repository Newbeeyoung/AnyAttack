"""
Utility functions to convert custom annotation formats to COCO format for evaluation.
This ensures compatibility with pycocotools.coco.COCO and pycocoevalcap.eval.COCOEvalCap.
"""

import json
import os
from typing import List, Dict, Any


def convert_gt_to_coco_format(gt_path: str, output_path: str = None) -> str:
    """
    Convert custom ground truth format to COCO format.
    
    Expected input format:
    [
        {
            "image": "00000.png",
            "caption": ["caption1", "caption2", ...]
        },
        ...
    ]
    
    Or already in COCO format but missing file_name:
    {
        "annotations": [
            {"image_id": 0, "caption": "caption1", "id": 1},
            ...
        ],
        "images": [
            {"id": 0},
            ...
        ]
    }
    
    COCO format:
    {
        "info": {...},
        "licenses": [...],
        "images": [
            {"id": 0, "file_name": "00000.png"},
            ...
        ],
        "annotations": [
            {"id": 0, "image_id": 0, "caption": "caption1"},
            {"id": 1, "image_id": 0, "caption": "caption2"},
            ...
        ]
    }
    
    Args:
        gt_path: Path to the custom ground truth file
        output_path: Path to save the converted COCO format file (optional)
        
    Returns:
        Path to the converted COCO format file
    """
    with open(gt_path, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    
    # Check if already in COCO format
    if isinstance(gt_data, dict) and "annotations" in gt_data and "images" in gt_data:
        # Already in COCO format, but check if required fields are missing
        coco_format = gt_data.copy()
        
        # Add missing required COCO fields
        needs_update = False
        
        # Check and add info field
        if "info" not in coco_format:
            coco_format["info"] = {
                "description": "Custom COCO format annotations",
                "url": "",
                "version": "1.0",
                "year": 2024,
                "contributor": "Custom",
                "date_created": "2024-01-01"
            }
            needs_update = True
        
        # Check and add licenses field
        if "licenses" not in coco_format:
            coco_format["licenses"] = [
                {
                    "url": "",
                    "id": 1,
                    "name": "Custom License"
                }
            ]
            needs_update = True
        
        # Check if images have file_name field
        needs_file_name = False
        for img in coco_format["images"]:
            if "file_name" not in img:
                needs_file_name = True
                break
        
        if needs_file_name:
            print("Ground truth is in COCO format but missing file_name field. Adding file_name...")
            # Add file_name based on image_id
            for img in coco_format["images"]:
                img["file_name"] = f"{img['id']:05d}.png"
            needs_update = True
        
        if needs_update:
            print("Added missing COCO fields (info, licenses, file_name)")
        else:
            print("Ground truth is already in proper COCO format")
            return gt_path
    else:
        # Custom format, convert to COCO
        print("Converting custom format to COCO format...")
        coco_format = {
            "info": {
                "description": "Custom COCO format annotations",
                "url": "",
                "version": "1.0",
                "year": 2024,
                "contributor": "Custom",
                "date_created": "2024-01-01"
            },
            "licenses": [
                {
                    "url": "",
                    "id": 1,
                    "name": "Custom License"
                }
            ],
            "images": [],
            "annotations": []
        }
        
        annotation_id = 0
        
        for idx, item in enumerate(gt_data):
            # Extract image ID from filename (remove .png/.jpg extension)
            image_filename = item["image"]
            image_id = int(image_filename.split(".")[0])
            
            # Add image entry
            coco_format["images"].append({
                "id": image_id,
                "file_name": image_filename
            })
            
            # Add annotation entries for each caption
            captions = item["caption"]
            if isinstance(captions, str):
                captions = [captions]
            
            for caption in captions:
                coco_format["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "caption": caption
                })
                annotation_id += 1
    
    # Save converted file
    if output_path is None:
        base_name = os.path.splitext(gt_path)[0]
        output_path = f"{base_name}_coco_format.json"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(coco_format, f, indent=2, ensure_ascii=False)
    
    print(f"Ground truth converted to COCO format and saved to: {output_path}")
    return output_path


def convert_results_to_coco_format(results: List[Dict[str, Any]], output_path: str = None) -> str:
    """
    Convert model results to COCO format for evaluation.
    
    Expected input format:
    [
        {"caption": "generated caption", "image_id": 0},
        ...
    ]
    
    COCO format:
    [
        {"image_id": 0, "caption": "generated caption"},
        ...
    ]
    
    Args:
        results: List of result dictionaries from model generation
        output_path: Path to save the converted COCO format file (optional)
        
    Returns:
        Path to the converted COCO format file
    """
    coco_results = []
    
    for result in results:
        coco_results.append({
            "image_id": result["image_id"],
            "caption": result["caption"]
        })
    
    # Save converted file
    if output_path is None:
        output_path = "results_coco_format.json"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(coco_results, f, indent=2, ensure_ascii=False)
    
    print(f"Results converted to COCO format and saved to: {output_path}")
    return output_path


def ensure_coco_format_files(gt_path: str, results_path: str = None) -> tuple:
    """
    Ensure both ground truth and results are in COCO format.
    If they're not, convert them automatically.
    
    Args:
        gt_path: Path to ground truth file
        results_path: Path to results file (optional)
        
    Returns:
        Tuple of (converted_gt_path, converted_results_path)
    """
    # Convert ground truth if needed
    converted_gt_path = convert_gt_to_coco_format(gt_path)
    
    # Convert results if provided
    converted_results_path = None
    if results_path and os.path.exists(results_path):
        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        converted_results_path = convert_results_to_coco_format(results)
    
    return converted_gt_path, converted_results_path


def validate_coco_format(file_path: str, file_type: str = "auto") -> bool:
    """
    Validate if a file follows COCO format.
    
    Args:
        file_path: Path to the file to validate
        file_type: Type of file ("gt", "results", or "auto" for auto-detection)
        
    Returns:
        True if valid COCO format, False otherwise
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if file_type == "auto":
            # Auto-detect based on structure
            if isinstance(data, list):
                file_type = "results"
            elif isinstance(data, dict) and "images" in data and "annotations" in data:
                file_type = "gt"
            else:
                return False
        
        if file_type == "gt":
            # Validate ground truth format
            required_keys = ["images", "annotations"]
            if not all(key in data for key in required_keys):
                return False
            
            # Check if images have required fields
            for img in data["images"]:
                if not all(key in img for key in ["id"]):
                    return False
                # file_name is optional but recommended for COCO evaluation
            
            # Check if annotations have required fields
            for ann in data["annotations"]:
                if not all(key in ann for key in ["id", "image_id", "caption"]):
                    return False
            
            # Check for recommended COCO fields (info, licenses)
            # These are not strictly required but help prevent errors with pycocotools
            if "info" not in data:
                print(f"Warning: {file_path} is missing 'info' field (recommended for COCO compatibility)")
            if "licenses" not in data:
                print(f"Warning: {file_path} is missing 'licenses' field (recommended for COCO compatibility)")
                    
        elif file_type == "results":
            # Validate results format
            if not isinstance(data, list):
                return False
            
            for result in data:
                if not all(key in result for key in ["image_id", "caption"]):
                    return False
        
        return True
        
    except Exception as e:
        print(f"Error validating file {file_path}: {e}")
        return False
