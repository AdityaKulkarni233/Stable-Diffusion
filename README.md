# AI Image Generator — Stable Diffusion (RTX Optimized)
 
A Streamlit web app that runs Stable Diffusion v1.5 locally on your NVIDIA GPU with optimizations specifically tuned for low-VRAM cards like the RTX 3050.
 
---
 
## Features
 
- Text-to-image generation using `runwayml/stable-diffusion-v1-5`
- GPU-accelerated with CUDA (float16 precision for 2x speed)
- Memory-safe for RTX 3050 (4GB VRAM) via attention slicing and CPU offloading
- Negative prompt support to exclude unwanted elements
- Adjustable inference steps and guidance scale
- One-click PNG download of generated images
---
 
## Requirements
 
- Python 3.9+
- NVIDIA GPU with CUDA support (RTX 3050 or better recommended)
- CUDA Toolkit installed
---

## Installation
 
```bash
git clone https://github.com/your-username/ai-image-gen.git
cd ai-image-gen
 
pip install -r requirements.txt
```
 
### requirements.txt
```
streamlit
diffusers
transformers
accelerate
torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
safetensors
```
 
---
 
## Usage
 
```bash
streamlit run app.py
```
 
Open `http://localhost:8501` in your browser.
 
1. Enter a text prompt describing the image you want
2. Optionally add a negative prompt to exclude unwanted elements
3. Adjust inference steps (20–30 recommended) and guidance scale
4. Click **Generate Image**
5. Download the result as a PNG
---
 
## GPU Optimizations
 
| Optimization | Purpose |
|---|---|
| `float16` precision | Halves VRAM usage, 2x faster on CUDA |
| `enable_attention_slicing()` | Prevents out-of-memory errors on low-VRAM GPUs |
| `enable_model_cpu_offload()` | Moves unused model parts to RAM dynamically |
| DPM++ 2M Karras scheduler | Faster convergence, better quality at fewer steps |
 
---
 
## Notes
 
- First run will download the model (~4GB). Subsequent runs load from cache.
- Falls back to CPU automatically if no CUDA GPU is detected (much slower).
- 20–30 inference steps offer the best speed/quality tradeoff.
---
 
## License
 
The project is licensed under Apache 2.0
