import os
import sys
import json
import tempfile

# Add the lavis_tool directory to the path so we can import the converter
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'lavis_tool'))

from coco_format_converter import ensure_coco_format_files, validate_coco_format

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

DATASET = "/home/yichenyu/Dataset/COCO/val2014"
PROJECT_PATH = "/home/yichenyu/git/AnyAttack"
datasets = ["coco_caption"]
methods = ['anyattack']

model = "lavis_tool/blip/caption_coco_eval.yaml"
# OPTION ["lavis_tool/blip2/caption_coco_opt2.7b_eval.yaml", "lavis_tool/blip/caption_coco_eval.yaml", "blip2/caption_coco_vicuna7b_instruct_eval.yaml" ]

for m in methods:
    for i in range(len(datasets)):
        print("---------------------------------------------------")
        print(f"Dataset: {datasets[i]}, Image Path: {datasets[i]}/{m} ")
        
        # Define paths
        gt_path = f"{PROJECT_PATH}/json/coco_caption_test_gt_adv.json"
        output_dir = f"{PROJECT_PATH}/results/{datasets[i]}/{m}"
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert ground truth to COCO format at runtime
        print(f"Converting ground truth to COCO format...")
        converted_gt_path = None
        
        try:
            # Check if ground truth is already in COCO format
            if validate_coco_format(gt_path, "gt"):
                print(f"Ground truth {gt_path} is already in COCO format")
                # Still convert to ensure all required fields are present
                converted_gt_path = ensure_coco_format_files(gt_path)[0]
                print(f"Ground truth converted and saved to: {converted_gt_path}")
            else:
                print(f"Converting ground truth {gt_path} to COCO format...")
                converted_gt_path = ensure_coco_format_files(gt_path)[0]
                print(f"Ground truth converted and saved to: {converted_gt_path}")
        except Exception as e:
            print(f"Error processing ground truth: {e}")
            continue

        # Note: The converter now automatically fixes common COCO format issues including:
        # - Missing 'info' field (prevents KeyError: 'info')
        # - Missing 'licenses' field 
        # - Missing 'file_name' fields in images

        command = (
            f"python caption.py "
            f"--cache_path {DATASET} "
            f"--image_path {PROJECT_PATH}/outputs/{datasets[i]}/{m} "
            f"--json_path {PROJECT_PATH}/json/{datasets[i]}_adv.json "
            f"--gt_path {converted_gt_path} "
            f"--output_dir {output_dir}"
            )
        command += f" --cfg_path lavis_tool/blip/caption_coco_eval.yaml"
        
        print(f"Executing command: {command}")
        os.system(command)
        
        # Clean up temporary converted files if they were created
        if converted_gt_path != gt_path and os.path.exists(converted_gt_path):
            try:
                os.remove(converted_gt_path)
                print(f"Cleaned up temporary file: {converted_gt_path}")
            except Exception as e:
                print(f"Warning: Could not clean up temporary file {converted_gt_path}: {e}")
        
        print(f"Completed evaluation for {datasets[i]}/{m}")
        print("---------------------------------------------------")