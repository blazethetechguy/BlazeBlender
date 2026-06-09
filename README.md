# BlazeMask

BlazeMask is a lightning-fast video object-selection and masking tool, running natively on CPU and GPU via OpenVINO.

## Features
- **High Performance:** Target of 150ms per frame end-to-end (segmentation + propagation + refinement).
- **Modern UI:** Premium dark glass-morphism interface with neon-orange accents.
- **Hardware Acceleration:** Native support for Intel Quick Sync Video via FFmpeg, with robust software fallbacks.

## Installation

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On Linux/Mac: source .venv/bin/activate

pip install -e .
```

## Quick-start

```bash
python -m blazemask --video path/to/clip.mp4
```

## Model Preparation

By default, BlazeMask runs in "Mock" mode if actual OpenVINO IR files are not found. To generate models from official PyTorch weights:

```bash
python -m blazemask.engine.model_quantizer --model-type sam --variant L0 --checkpoint path/to/efficientvit_sam_l0.pth
python -m blazemask.engine.model_quantizer --model-type cutie --variant small --checkpoint path/to/cutie_small.pth
```
*Note: You must have the official PyTorch repos in your PYTHONPATH.*

## Manual Verification Checklist
- Load a sample clip, click an object → mask appears < 100 ms.
- Propagate forward 100 frames → mask stays consistent.
- Export PNG sequence → each PNG contains an alpha channel.
- Check visual quality of the output.
