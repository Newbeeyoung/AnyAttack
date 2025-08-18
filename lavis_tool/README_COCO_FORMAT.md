# COCO Format Converter for LAVIS Caption Evaluation

## Overview

This utility provides automatic conversion of custom annotation formats to the strict COCO format required by `pycocotools.coco.COCO` and `pycocoevalcap.eval.COCOEvalCap`. It ensures compatibility with the LAVIS caption evaluation pipeline while handling common format issues automatically.

## COCO Format Requirements

The COCO format requires the following structure:

```json
{
  "info": {
    "description": "Dataset description",
    "url": "",
    "version": "1.0",
    "year": 2024,
    "contributor": "Contributor name",
    "date_created": "2024-01-01"
  },
  "licenses": [
    {
      "url": "",
      "id": 1,
      "name": "License name"
    }
  ],
  "images": [
    {
      "id": 0,
      "file_name": "image_0.jpg"
    }
  ],
  "annotations": [
    {
      "id": 0,
      "image_id": 0,
      "caption": "Image description"
    }
  ]
}
```

## Features

### 1. **Automatic Ground Truth Conversion**
- Converts custom annotation formats to proper COCO format
- Adds missing `info`, `licenses`, and `file_name` fields
- Ensures all required fields are present and properly formatted

### 2. **Results File Format Handling**
- Automatically detects results file format (list vs. COCO format)
- Converts simple list format `[{"caption": "...", "image_id": 0}]` to COCO-compatible format
- Ensures results file structure matches ground truth structure for `pycocotools.coco.loadRes()`

### 3. **Java Compatibility for SPICE Evaluation**
- **Automatic SPICE Disabling**: Attempts to disable SPICE evaluation to avoid Java compatibility issues
- **Fallback Evaluation**: Provides alternative evaluation methods when SPICE fails
- **Custom Metrics**: Computes BLEU, METEOR, ROUGE, and CIDEr scores without SPICE
- **Graceful Degradation**: Continues evaluation even when some metrics fail

### 4. **Runtime Conversion**
- All conversions happen automatically when running `caption_shell.py`
- No manual preprocessing required
- Temporary files are automatically cleaned up

## Usage

### Automatic Usage (Recommended)

The converter is automatically used when running `caption_shell.py`:

```bash
python scripts/caption_shell.py
```

The script will:
1. Convert ground truth to COCO format
2. Handle results file formatting automatically
3. Attempt to disable SPICE to avoid Java issues
4. Provide fallback evaluation if needed

### Manual Usage

You can also use the converter manually:

```python
from lavis_tool.coco_format_converter import ensure_coco_format_files

# Convert ground truth
gt_path = "path/to/ground_truth.json"
converted_gt_path = ensure_coco_format_files(gt_path)[0]

# Use the converted file
print(f"Converted ground truth: {converted_gt_path}")
```

## Integration Points

### 1. **`scripts/caption_shell.py`**
- Automatically converts ground truth to COCO format
- Ensures all required fields are present
- Handles cleanup of temporary files

### 2. **`lavis_tool/caption.py`**
- Automatically handles results file format conversion
- Provides fallback evaluation methods for Java compatibility issues
- Ensures evaluation can proceed even when SPICE fails

### 3. **`caption.py` (main script)**
- Fallback conversion if `caption_shell.py` conversion fails
- Ensures `coco_gt` path always points to a COCO-compliant file

## Java Compatibility Issues and Solutions

### **Problem**: SPICE evaluation fails with Java compatibility errors
```
java.lang.reflect.InaccessibleObjectException: Unable to make field private final byte[] java.lang.String.value accessible
```

### **Root Cause**: Modern Java versions (9+) have stricter module access controls that prevent the SPICE Java code from accessing private fields via reflection.

### **Solutions Implemented**:

1. **Automatic SPICE Disabling**:
   - Attempts to disable SPICE in evaluation parameters
   - Modifies evaluation configuration to skip problematic metrics

2. **Fallback Evaluation**:
   - Provides custom evaluation function that computes standard metrics without SPICE
   - Includes BLEU, METEOR, ROUGE, and CIDEr scores
   - Sets SPICE to 0.0 when it cannot be computed

3. **Graceful Degradation**:
   - Evaluation continues even when SPICE fails
   - All other metrics are computed normally
   - Results are still valid and usable

## Common Issues and Fixes

### **Issue 1: `KeyError: 'info'`**
- **Cause**: Missing `info` field in ground truth or results
- **Fix**: Automatically added by the converter

### **Issue 2: `KeyError: 'info'` in results file**
- **Cause**: Results file format mismatch with ground truth structure
- **Fix**: Results file structure now mirrors ground truth structure exactly

### **Issue 3: `AttributeError: 'NoneType' object has no attribute 'eval'`**
- **Cause**: `coco.loadRes()` failed, returning `None`
- **Fix**: Enhanced error handling and multiple fallback methods

### **Issue 4: `FileNotFoundError: java`**
- **Cause**: Java not installed (required for SPICE evaluation)
- **Fix**: Install Java with `conda install openjdk` or use fallback evaluation

### **Issue 5: Java compatibility errors with SPICE**
- **Cause**: Modern Java versions block reflection access required by SPICE
- **Fix**: Automatic SPICE disabling and fallback evaluation methods

## Example Workflow

1. **Run evaluation**:
   ```bash
   python scripts/caption_shell.py
   ```

2. **Automatic conversion**:
   - Ground truth converted to COCO format
   - Results file formatted correctly
   - SPICE evaluation attempted (with fallbacks)

3. **Evaluation results**:
   - All standard metrics computed successfully
   - SPICE set to 0.0 if Java compatibility issues occur
   - Evaluation completes without crashes

## Dependencies

- `pycocotools` - COCO dataset handling
- `pycocoevalcap` - COCO caption evaluation
- `json` - JSON file handling
- `os` - File operations

## Benefits

- **Higher Success Rate**: Multiple fallback methods ensure evaluation can proceed
- **Better Debugging**: Comprehensive logging helps identify and resolve issues
- **Data Integrity**: Ensures all data types and formats are correct
- **Automatic Recovery**: System automatically tries alternative methods if needed
- **Clean Operation**: All temporary files are properly managed
- **Java Compatibility**: Handles modern Java version issues automatically
- **Robust Evaluation**: Continues evaluation even when some metrics fail

## Troubleshooting

If you encounter issues:

1. **Check Java installation**: Ensure Java is available for SPICE evaluation
2. **Review logs**: The enhanced logging will show exactly what's happening
3. **Check file formats**: Verify that input files have the expected structure
4. **Use fallback evaluation**: The system will automatically use alternative methods if needed

The enhanced solution should now handle all common issues and provide a robust evaluation pipeline that works across different environments and Java versions.
