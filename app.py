#!/usr/bin/env python3
"""
Z-Image-Turbo Gradio Interface
A simplified interface for running Z-Image-Turbo in Docker
"""

import os
import random
import re
import torch
import gradio as gr
from diffusers import ZImagePipeline
from PIL import Image

# Configuration from environment variables
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Z-Image-Turbo")
ENABLE_COMPILE = os.environ.get("ENABLE_COMPILE", "false").lower() == "true"
ATTENTION_BACKEND = os.environ.get("ATTENTION_BACKEND", "sdpa")

print(f"Loading model from: {MODEL_PATH}")
print(f"Enable compile: {ENABLE_COMPILE}")
print(f"Attention backend: {ATTENTION_BACKEND}")

# Resolution choices
RES_CHOICES = [
    "1024x1024 (1:1)", "1152x896 (9:7)", "896x1152 (7:9)", 
    "1152x864 (4:3)", "864x1152 (3:4)", "1248x832 (3:2)", 
    "832x1248 (2:3)", "1280x720 (16:9)", "720x1280 (9:16)",
    "1344x576 (21:9)", "576x1344 (9:21)"
]

# Example prompts
EXAMPLE_PROMPTS = [
    ["A man and his poodle wearing matching outfits at a dog show, interior lighting, audience in the background."],
    ["Atmospheric low-light portrait of an elegant Chinese woman in a dark room. A single strong light through a shutter creates a clear lightning-shaped shadow on her face, highlighting one eye. High contrast, sharp light/shadow transition, mysterious atmosphere, Leica camera color profile."],
    ["Selfie taken with a smartphone inside a well-lit elevator. Long black hair, young East Asian woman facing mirror. Wears black off-shoulder top with white floral pattern and dark jeans. Head slightly tilted, puckered lips in playful pose."],
    ["Young Chinese woman in red Hanfu with intricate embroidery, perfect makeup, floral forehead pattern. Elaborate coiffure with golden phoenix headdress and floral adornments. Soft-lit night landscape background."],
    ["Photorealistic portrait of a golden retriever puppy in a sunny garden, professional photography, bokeh background."],
]

def parse_resolution(resolution):
    """Parse resolution string to get width and height"""
    match = re.search(r"(\d+)\s*[×x]\s*(\d+)", resolution)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 1024, 1024

def load_pipeline():
    """Load the Z-Image-Turbo pipeline"""
    try:
        print("Initializing Z-Image-Turbo pipeline...")
        torch.cuda.empty_cache()
        
        pipe = ZImagePipeline.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        # Set attention backend
        if ATTENTION_BACKEND == "flash":
            pipe.transformer.set_attention_backend("flash")
        elif ATTENTION_BACKEND == "flash_3":
            pipe.transformer.set_attention_backend("_flash_3")
        
        # Optional: compile for faster inference (adds overhead on first run)
        if ENABLE_COMPILE:
            print("Compiling model for faster inference...")
            pipe.transformer.compile()
        
        # [Optional] CPU Offloading
        # Enable CPU offloading for memory-constrained devices.
        pipe.enable_model_cpu_offload()

        print("Pipeline loaded successfully!")
        return pipe
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        print(f"\nPlease ensure the model is downloaded to {MODEL_PATH}")
        print("See README.md for instructions on downloading the model.")
        raise

# Load the pipeline
pipe = load_pipeline()

def generate_image(
    prompt,
    negative_prompt="",
    resolution="1024x1024 (1:1)",
    num_inference_steps=9,
    guidance_scale=0.0,
    seed=-1,
    randomize_seed=False
):
    """
    Generate an image using Z-Image-Turbo
    """
    try:
        # Handle seed
        if randomize_seed or seed == -1:
            seed = random.randint(0, 2**32 - 1)
        
        # Parse resolution
        width, height = parse_resolution(resolution)
        
        # Generate
        generator = torch.Generator("cuda").manual_seed(int(seed))
        
        print(f"Generating image: {width}x{height}, steps={num_inference_steps}, seed={seed}")
        
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        
        image = result.images[0]
        
        return image, seed
        
    except Exception as e:
        print(f"Error during generation: {e}")
        raise gr.Error(f"Generation failed: {str(e)}")

# Create Gradio interface
with gr.Blocks(title="Z-Image-Turbo") as demo:
    gr.Markdown(
        """
        # 🎨 Z-Image-Turbo Image Generation
        
        Generate high-quality images using the Z-Image-Turbo model.
        
        [GitHub](https://github.com/Tongyi-MAI/Z-Image) | 
        [Model Card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="Describe the image you want to generate...",
                lines=3
            )
            
            negative_prompt = gr.Textbox(
                label="Negative Prompt (Optional)",
                placeholder="What you don't want in the image...",
                lines=2
            )
            
            with gr.Row():
                resolution = gr.Dropdown(
                    choices=RES_CHOICES,
                    value="1024x1024 (1:1)",
                    label="Resolution"
                )
            
            with gr.Row():
                num_inference_steps = gr.Slider(
                    minimum=4,
                    maximum=16,
                    value=9,
                    step=1,
                    label="Inference Steps"
                )
            
            with gr.Row():
                seed = gr.Number(
                    label="Seed",
                    value=-1,
                    precision=0
                )
                randomize_seed = gr.Checkbox(
                    label="Randomize Seed",
                    value=True
                )
            
            guidance_scale = gr.Slider(
                minimum=0.0,
                maximum=5.0,
                value=0.0,
                step=0.1,
                label="Guidance Scale (use 0.0 for Turbo)"
            )
            
            generate_btn = gr.Button("🎨 Generate Image", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            output_image = gr.Image(label="Generated Image", type="pil")
            used_seed = gr.Number(label="Seed Used", precision=0)
    
    gr.Markdown("### 📝 Example Prompts")
    gr.Examples(
        examples=EXAMPLE_PROMPTS,
        inputs=[prompt],
        label="Try these examples"
    )
    
    # Connect the generate button
    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt,
            negative_prompt,
            resolution,
            num_inference_steps,
            guidance_scale,
            seed,
            randomize_seed
        ],
        outputs=[output_image, used_seed]
    )

if __name__ == "__main__":
    print("Starting Gradio interface...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )