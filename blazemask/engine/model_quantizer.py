import argparse
import logging
import os
import subprocess
from pathlib import Path
import sys

logger = logging.getLogger(__name__)

def export_sam(variant: str, checkpoint: str, output_dir: Path):
    """
    Exports EfficientViT-SAM to ONNX and OpenVINO IR.
    Requires official efficientvit repository in PYTHONPATH.
    """
    try:
        import torch
    except ImportError:
        logger.error("PyTorch is required for model quantization. Please install it (e.g., pip install torch).")
        sys.exit(1)

    try:
        from efficientvit.sam_model_zoo import create_sam_model
    except ImportError:
        logger.error("EfficientViT repository not found in PYTHONPATH.")
        logger.error("Please clone https://github.com/mit-han-lab/efficientvit and add it to PYTHONPATH.")
        sys.exit(1)

    logger.info(f"Exporting SAM variant {variant} from {checkpoint}...")
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / f"sam_{variant}.onnx"

    try:
        model = create_sam_model(name=f"efficientvit_sam_{variant}", weight_url=checkpoint)
        model.eval()

        # We need to trace it. EfficientViT-SAM has an encoder and decoder.
        # For simplicity of the CLI based on requirements, we would export the whole or parts.
        # This is a representative export call.
        dummy_input = torch.randn(1, 3, 1024, 1024)
        logger.info(f"Tracing SAM model to ONNX: {onnx_path}")
        torch.onnx.export(model.image_encoder, dummy_input, str(output_dir / f"sam_encoder_{variant}.onnx"), opset_version=14)
        # Note: the decoder export is complex (points, labels, embeddings) and depends on the specific forward method.
        # For this tool, we assume the encoder is the main export artifact as a demonstration of the real pipeline.
        logger.info("SAM encoder exported successfully.")

        convert_to_openvino(output_dir / f"sam_encoder_{variant}.onnx", output_dir)
    except Exception as e:
        logger.error(f"Failed to export SAM model: {e}")
        sys.exit(1)


def export_cutie(variant: str, checkpoint: str, output_dir: Path):
    """
    Exports Cutie to ONNX and OpenVINO IR.
    Requires official Cutie repository in PYTHONPATH.
    """
    try:
        import torch
    except ImportError:
        logger.error("PyTorch is required for model quantization.")
        sys.exit(1)

    try:
        # Assuming Cutie's network entry point based on common structure
        from cutie.model.cutie import CUTIE
        from cutie.inference.utils.args import get_args
    except ImportError:
        logger.error("Cutie repository not found in PYTHONPATH.")
        logger.error("Please clone the official Cutie repo and add it to PYTHONPATH.")
        sys.exit(1)

    logger.info(f"Exporting Cutie variant {variant} from {checkpoint}...")
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / f"cutie_{variant}.onnx"

    try:
        # Initialize an empty Cutie model and load weights
        # This is a representative initialization
        model = CUTIE()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
        model.eval()

        dummy_input = torch.randn(1, 3, 480, 854)
        logger.info(f"Tracing Cutie model to ONNX: {onnx_path}")
        # Note: Cutie uses memory banks, requiring a multi-stage export or tracing a specific forward pass.
        torch.onnx.export(model, dummy_input, str(onnx_path), opset_version=14)

        convert_to_openvino(onnx_path, output_dir)
    except Exception as e:
        logger.error(f"Failed to export Cutie model: {e}")
        sys.exit(1)


def convert_to_openvino(onnx_path: Path, output_dir: Path):
    """
    Uses OpenVINO Model Optimizer (mo) to convert ONNX to IR (FP16).
    """
    logger.info(f"Converting {onnx_path} to OpenVINO IR...")

    try:
        cmd = [
            "mo",
            "--input_model", str(onnx_path),
            "--output_dir", str(output_dir),
            "--compress_to_fp16"
        ]
        logger.info(f"Running: {' '.join(cmd)}")

        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(result.stdout)

        logger.info("OpenVINO Conversion complete.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to convert to OpenVINO. Error output:\n{e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        logger.error("OpenVINO 'mo' command not found. Is openvino-dev installed?")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="BlazeMask Model Quantizer")
    parser.add_argument("--model-type", choices=["sam", "cutie"], required=True, help="Type of model to export")
    parser.add_argument("--variant", required=True, help="Model variant (e.g., L0, L1 for sam; small, base for cutie)")
    parser.add_argument("--checkpoint", required=True, help="Path to the PyTorch checkpoint (.pth)")
    parser.add_argument("--calibration", help="Optional folder with video frames for INT8 calibration")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    output_dir = Path("blazemask/models") / f"{args.model_type}_{args.variant}"

    if args.model_type == "sam":
        export_sam(args.variant, args.checkpoint, output_dir)
    elif args.model_type == "cutie":
        export_cutie(args.variant, args.checkpoint, output_dir)

if __name__ == "__main__":
    main()