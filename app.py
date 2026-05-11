import streamlit as st
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch

# Page Configuration
st.set_page_config(page_title="AI Image Gen", page_icon="🎨", layout="centered")

st.title("🚀 Optimized Stable Diffusion (RTX 3050)")
st.markdown("This app is optimized to run on your **NVIDIA RTX GPU** using CUDA.")

@st.cache_resource
def load_pipeline():
    model_id = "runwayml/stable-diffusion-v1-5"
    
    # Check for CUDA (NVIDIA GPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Use float16 precision for GPU - it's 2x faster and uses half the VRAM
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    # Load model
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=dtype,
        variant="fp16" if device == "cuda" else None,
        use_safetensors=True
    )
    
    # Optimization: Use a faster scheduler (DPM++ 2M Karras is great for v1.5)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    pipe = pipe.to(device)
    
    # CRITICAL for RTX 3050: Reduces memory usage to prevent "Out of Memory" errors
    if device == "cuda":
        pipe.enable_attention_slicing()
        pipe.enable_model_cpu_offload() # Moves parts of the model to RAM when not in use
        
    return pipe, device

# Initialize the model
with st.spinner("Loading model into GPU VRAM..."):
    pipe, device_name = load_pipeline()

# Sidebar Info
st.sidebar.success(f"Running on: {torch.cuda.get_device_name(0) if device_name == 'cuda' else 'CPU'}")
st.sidebar.info("Tip: 20-30 steps provide the best balance of speed and quality.")

# User Inputs
prompt = st.text_area("What do you want to see?", "A futuristic cyberpunk city with neon lights")
neg_prompt = st.text_input("Negative Prompt (what to exclude)", "blurry, distorted, low quality, watermark")

col1, col2 = st.columns(2)
with col1:
    steps = st.slider("Inference Steps", 10, 50, 25)
with col2:
    guidance = st.slider("Guidance Scale (Prompt Strength)", 1.0, 15.0, 7.5)

# Generation
if st.button("Generate Image"):
    if prompt:
        with st.spinner(f"Generating... (Using {device_name.upper()})"):
            # Execute with mixed precision for speed
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    num_inference_steps=steps,
                    guidance_scale=guidance
                ).images[0]
            
            st.image(result, caption=f"Generated: {prompt}", use_container_width=True)
            
            # Add a simple download button
            from io import BytesIO
            buf = BytesIO()
            result.save(buf, format="PNG")
            st.download_button("Download Image", buf.getvalue(), "generated_image.png", "image/png")
    else:
        st.warning("Please enter a prompt first!")