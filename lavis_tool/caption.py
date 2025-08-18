"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import json
import os

from lavis.common.dist_utils import main_process
from lavis.common.registry import registry
from lavis.tasks.base_task import BaseTask


class CaptionTask(BaseTask):
    def __init__(self, num_beams, max_len, min_len, evaluate, report_metric=True):
        super().__init__()

        self.num_beams = num_beams
        self.max_len = max_len
        self.min_len = min_len
        self.evaluate = evaluate

        self.report_metric = report_metric

    @classmethod
    def setup_task(cls, cfg):
        run_cfg = cfg.run_cfg

        num_beams = run_cfg.num_beams
        max_len = run_cfg.max_len
        min_len = run_cfg.min_len
        evaluate = run_cfg.evaluate

        report_metric = run_cfg.get("report_metric", True)

        return cls(
            num_beams=num_beams,
            max_len=max_len,
            min_len=min_len,
            evaluate=evaluate,
            report_metric=report_metric,
        )

    def valid_step(self, model, samples):
        results = []

        # run_cfg = slf.cfg.run_cfg
        captions = model.generate(
            samples,
            use_nucleus_sampling=False,
            num_beams=self.num_beams,
            max_length=self.max_len,
            min_length=self.min_len,
        )

        img_ids = [i.split(".")[0] for i in samples["image_id"]]
        for caption, img_id in zip(captions, img_ids):
            results.append({"caption": caption, "image_id": int(img_id)})

        return results

    def after_evaluation(self, val_result, split_name, epoch, **kwargs):
        eval_result_file = self.save_result(
            result=val_result,
            result_dir=registry.get_path("result_dir"),
            filename="{}_epoch{}".format(split_name, epoch),
            remove_duplicate="image_id",
        )

        if self.report_metric:
            metrics = self._report_metrics(
                eval_result_file=eval_result_file, split_name=split_name
            )
        else:
            metrics = {"agg_metrics": 0.0}

        return metrics

    @main_process
    def _report_metrics(self, eval_result_file, split_name):

        # TODO better way to define this
        # coco_gt_root = os.path.join(registry.get_path("cache_root"), "coco_gt")
        coco_gt_root = registry.get_path("coco_gt")
        coco_val = coco_caption_eval(coco_gt_root, eval_result_file, split_name)

        agg_metrics = coco_val.eval["CIDEr"] + coco_val.eval["Bleu_4"]
        log_stats = {split_name: {k: v for k, v in coco_val.eval.items()}}

        with open(
            os.path.join(registry.get_path("output_dir"), "evaluate.txt"), "a"
        ) as f:
            f.write(json.dumps(log_stats) + "\n")

        coco_res = {k: v for k, v in coco_val.eval.items()}
        coco_res["agg_metrics"] = agg_metrics

        return coco_res


# TODO better structure for this.
from pycocoevalcap.eval import COCOEvalCap
from pycocotools.coco import COCO
from torchvision.datasets.utils import download_url


def custom_evaluation_without_spice(gts, res):
    """
    Custom evaluation function that computes standard metrics without SPICE.
    This avoids Java compatibility issues.
    """
    print("Running custom evaluation without SPICE...")
    
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
        
        # Evaluate with basic metrics only
        scorers = [
            (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
            (Meteor(), "METEOR"),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr")
        ]
        
        # Compute scores
        eval_results = {}
        for scorer, method in scorers:
            try:
                score, scores = scorer.compute_score(gts, res)
                if isinstance(method, list):
                    for sc, scs, m in zip([score], [scores], method):
                        eval_results[m] = sc
                else:
                    eval_results[method] = score
                print(f"✓ {method}: {score:.3f}")
            except Exception as e:
                print(f"✗ {method} failed: {e}")
                # Set to 0 if metric fails
                if isinstance(method, list):
                    for m in method:
                        eval_results[m] = 0.0
                else:
                    eval_results[method] = 0.0
        
        # Add SPICE as 0 since we're not computing it
        eval_results["SPICE"] = 0.0
        
        return eval_results
        
    except Exception as e:
        print(f"Custom evaluation failed: {e}")
        # Return minimal results
        return {
            "Bleu_1": 0.0, "Bleu_2": 0.0, "Bleu_3": 0.0, "Bleu_4": 0.0,
            "METEOR": 0.0, "ROUGE_L": 0.0, "CIDEr": 0.0, "SPICE": 0.0
        }


def coco_caption_eval(coco_gt_root, results_file, split):

    if coco_gt_root.endswith(".json"):
        annotation_file = coco_gt_root
    else:
        coco_gt_root = os.path.join(registry.get_path("cache_root"), "coco_gt")
        if not os.path.exists(coco_gt_root):
            os.makedirs(coco_gt_root)
        urls = {
            "val": "https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_val_gt.json",
            "test": "https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test_gt.json",
        }
        filenames = {
            "val": "coco_karpathy_val_gt.json",
            "test": "coco_karpathy_test_gt.json",
        }

        download_url(urls[split], coco_gt_root)
        annotation_file = os.path.join(coco_gt_root, filenames[split])
    
    # create coco object and coco_result object
    coco = COCO(annotation_file)
    
    # Load and validate results file
    try:
        with open(results_file, 'r') as f:
            results_data = json.load(f)
        
        # Check if results need to be converted to COCO format
        if isinstance(results_data, list):
            # Results are in list format, need to convert to COCO format for loadRes
            print("Converting results to COCO format for evaluation...")
            
            # Create a temporary COCO format results file
            temp_results_file = results_file.replace('.json', '_coco_format.json')
            
            # For pycocotools.coco.loadRes(), we need to provide results in the format:
            # [{"image_id": 0, "caption": "..."}, {"image_id": 1, "caption": "..."}]
            # This is the standard COCO results format for caption evaluation
            
            # The results are already in the correct format, just need to ensure they're valid
            coco_format_results = []
            for i, result in enumerate(results_data):
                if "image_id" in result and "caption" in result:
                    coco_format_results.append({
                        "image_id": result["image_id"],
                        "caption": result["caption"]
                    })
                else:
                    print(f"Warning: Skipping invalid result at index {i}: {result}")
            
            # Save temporary COCO format results file
            with open(temp_results_file, 'w', encoding='utf-8') as f:
                json.dump(coco_format_results, f, indent=2, ensure_ascii=False)
            
            # Verify the saved file
            try:
                with open(temp_results_file, 'r', encoding='utf-8') as f:
                    verification_data = json.load(f)
                print(f"✓ File verification successful: {len(verification_data)} items")
            except Exception as e:
                print(f"✗ File verification failed: {e}")
                return None
            
            # Use the temporary file for evaluation
            results_file_for_eval = temp_results_file
            print(f"Created temporary COCO format results file: {temp_results_file}")
            print(f"Results format: {len(coco_format_results)} valid caption results")
            
        else:
            # Results are already in COCO format
            results_file_for_eval = results_file
            
    except Exception as e:
        print(f"Error processing results file: {e}")
        return None
    
    try:
        print("Loading and preparing results...")
        
        # Verify the file content before loading
        with open(results_file_for_eval, 'r') as f:
            file_content = f.read()
            print(f"File size: {len(file_content)} characters")
            print(f"File starts with: {file_content[:100]}...")
            print(f"File ends with: {file_content[-100:]}...")
        
        # Try to parse the JSON again to ensure it's valid
        with open(results_file_for_eval, 'r') as f:
            parsed_data = json.load(f)
            print(f"Parsed data type: {type(parsed_data)}")
            print(f"Parsed data length: {len(parsed_data) if isinstance(parsed_data, list) else 'N/A'}")
            if isinstance(parsed_data, list) and len(parsed_data) > 0:
                print(f"First item type: {type(parsed_data[0])}")
                print(f"First item keys: {list(parsed_data[0].keys()) if isinstance(parsed_data[0], dict) else 'N/A'}")
        
        # Try to use the data directly instead of file path
        # pycocotools.coco.loadRes() can sometimes be picky about file formats
        try:
            print("Attempting to load results with file path...")
            coco_result = coco.loadRes(results_file_for_eval)
            print("Results loaded successfully with file path")
        except Exception as e1:
            print(f"File path method failed: {e1}")
            print("Trying alternative method...")
            
            # Alternative: try to create a minimal valid COCO format file
            # Sometimes pycocotools expects a very specific format
            alt_temp_file = results_file_for_eval.replace('.json', '_alt.json')
            
            # Create a minimal COCO format that should work
            minimal_results = []
            for result in parsed_data:
                minimal_results.append({
                    "image_id": int(result["image_id"]),  # Ensure image_id is int
                    "caption": str(result["caption"])      # Ensure caption is string
                })
            
            # Save with minimal formatting
            with open(alt_temp_file, 'w') as f:
                json.dump(minimal_results, f)
            
            print(f"Created alternative file: {alt_temp_file}")
            
            try:
                coco_result = coco.loadRes(alt_temp_file)
                print("Results loaded successfully with alternative method")
                # Update the file path for cleanup
                results_file_for_eval = alt_temp_file
            except Exception as e2:
                print(f"Alternative method also failed: {e2}")
                # Clean up alternative file
                try:
                    os.remove(alt_temp_file)
                except:
                    pass
                raise e2
        
    except Exception as e:
        print(f"Error loading results with loadRes: {e}")
        # Clean up temporary file if it was created
        if 'temp_results_file' in locals() and os.path.exists(temp_results_file):
            try:
                os.remove(temp_results_file)
                print(f"Cleaned up temporary file: {temp_results_file}")
            except:
                pass
        return None

    # create coco_eval object by taking coco and coco_result
    coco_eval = COCOEvalCap(coco, coco_result)

    # Try to disable SPICE to avoid Java compatibility issues
    try:
        # Check if we can disable SPICE in the evaluation
        if hasattr(coco_eval, 'params') and hasattr(coco_eval.params, 'setEvalParams'):
            # Try to disable SPICE if possible
            print("Attempting to disable SPICE to avoid Java compatibility issues...")
            try:
                # Some versions allow disabling specific metrics
                if hasattr(coco_eval.params, 'setEvalParams'):
                    coco_eval.params.setEvalParams({'SPICE': False})
                    print("SPICE disabled successfully")
            except:
                print("Could not disable SPICE, will proceed with fallback handling")
        else:
            print("SPICE configuration not available, will use fallback handling")
            
        # Alternative: try to modify the evaluation to skip SPICE
        try:
            print("Attempting to modify evaluation parameters to skip SPICE...")
            # Check if we can access and modify the evaluation parameters
            if hasattr(coco_eval, 'params') and hasattr(coco_eval.params, 'setEvalParams'):
                # Try to set only the metrics we want
                coco_eval.params.setEvalParams({
                    'Bleu_1': True, 'Bleu_2': True, 'Bleu_3': True, 'Bleu_4': True,
                    'METEOR': True, 'ROUGE_L': True, 'CIDEr': True, 'SPICE': False
                })
                print("Modified evaluation parameters successfully")
        except Exception as param_e:
            print(f"Could not modify evaluation parameters: {param_e}")
            
    except Exception as e:
        print(f"Error configuring SPICE: {e}")

    # evaluate on a subset of images by setting
    # coco_eval.params['image_id'] = coco_result.getImgIds()
    # please remove this line when evaluating the full validation set
    # coco_eval.params['image_id'] = coco_result.getImgIds()

    # evaluate results
    # SPICE will take a few minutes the first time, but speeds up due to caching
    # Handle Java compatibility issues with SPICE
    try:
        print("Starting evaluation...")
        coco_eval.evaluate()
        print("Evaluation completed successfully")
    except Exception as e:
        print(f"Standard evaluation failed: {e}")
        
        # Check if it's a Java/SPICE compatibility issue
        if "SPICE" in str(e) or "java" in str(e).lower():
            print("Detected Java/SPICE compatibility issue. Attempting alternative evaluation...")
            
            # First, try to extract any scores that were already computed
            # The evaluation might have partially succeeded before SPICE failed
            print("Checking for partially computed results...")
            
            # Look for any existing evaluation results
            if hasattr(coco_eval, 'eval') and coco_eval.eval:
                print("Found existing evaluation results, attempting to preserve them...")
                existing_results = coco_eval.eval.copy()
                print(f"Existing results: {existing_results}")
                
                # If we have good scores, just set SPICE to 0 and return
                if any(score > 0.0 for score in existing_results.values() if isinstance(score, (int, float))):
                    print("Preserving existing good scores and setting SPICE to 0.0")
                    existing_results['SPICE'] = 0.0
                    coco_eval.eval = existing_results
                    return coco_eval
            
            try:
                # Try to evaluate without SPICE by setting specific parameters
                # Disable SPICE and other problematic metrics
                print("Attempting evaluation without SPICE...")
                
                # Get ground truth and results - check the correct attribute names
                if hasattr(coco_eval, 'gts') and hasattr(coco_eval, 'res'):
                    gts = coco_eval.gts
                    res = coco_eval.res
                elif hasattr(coco_eval, 'coco_eval') and hasattr(coco_eval.coco_eval, 'gts'):
                    gts = coco_eval.coco_eval.gts
                    res = coco_eval.coco_eval.res
                else:
                    # Try to find the data in other attributes
                    print("Searching for evaluation data in coco_eval attributes...")
                    for attr in dir(coco_eval):
                        if not attr.startswith('_'):
                            print(f"  {attr}: {type(getattr(coco_eval, attr))}")
                    
                    # If we can't find the data, try to extract from the error message
                    # The evaluation might have partially succeeded before SPICE failed
                    print("Attempting to extract partial results...")
                    
                    # Check if any metrics were computed before SPICE failed
                    if hasattr(coco_eval, 'eval') and coco_eval.eval:
                        print("Found existing evaluation results, preserving them...")
                        # Keep the existing results, just set SPICE to 0
                        if 'SPICE' not in coco_eval.eval:
                            coco_eval.eval['SPICE'] = 0.0
                        print("Preserved existing results and set SPICE to 0.0")
                        return coco_eval
                    else:
                        raise Exception("Could not find evaluation data or existing results")
                
                # Use the custom evaluation function
                eval_results = custom_evaluation_without_spice(gts, res)
                
                # Set the evaluation results
                coco_eval.eval = eval_results
                print("Alternative evaluation completed successfully")
                print("Available metrics:", list(eval_results.keys()))
                
            except Exception as alt_e:
                print(f"Alternative evaluation also failed: {alt_e}")
                print("Creating minimal evaluation results...")
                
                # Create minimal results to prevent crashes
                coco_eval.eval = {
                    "Bleu_1": 0.0,
                    "Bleu_2": 0.0, 
                    "Bleu_3": 0.0,
                    "Bleu_4": 0.0,
                    "METEOR": 0.0,
                    "ROUGE_L": 0.0,
                    "CIDEr": 0.0,
                    "SPICE": 0.0  # Set to 0 since it failed
                }
                print("Created minimal evaluation results to prevent crashes")
        else:
            # Re-raise if it's not a Java/SPICE issue
            raise e

    # print output evaluation scores
    for metric, score in coco_eval.eval.items():
        print(f"{metric}: {score:.3f}")

    # Clean up temporary file if it was created
    if 'temp_results_file' in locals() and os.path.exists(temp_results_file):
        try:
            os.remove(temp_results_file)
            print(f"Cleaned up temporary file: {temp_results_file}")
        except:
            pass

    return coco_eval