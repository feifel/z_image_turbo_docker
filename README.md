# Z-Image-Turbo Docker Setup

This Docker setup allows you to run the Z-Image-Turbo model with a Gradio web interface in a containerized environment with GPU acceleration.

## 📋 Prerequisites

### System Requirements
- **GPU**: NVIDIA GPU with at least 16GB VRAM
- **Driver**: NVIDIA Driver 575.64.03 or compatible (CUDA 12.9 support)
- **Docker**: Docker Engine with NVIDIA Container Toolkit installed
- **Docker Compose**: Docker Compose v2.0+ (with GPU support)
- **Disk Space**: At least 35GB free (32GB for model + container overhead)
- **RAM**: 16GB+ recommended

### Docker GPU Support

Ensure Docker can access your GPU by installing the NVIDIA Container Toolkit:

```bash
# Install NVIDIA Container Toolkit (Ubuntu/Debian)
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

Verify GPU access:
```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

## 📥 Step 1: Download the Z-Image-Turbo Model

The model files must be downloaded manually from Hugging Face **before** building the Docker image.

### Method 1: Using huggingface-cli (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -U huggingface-hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Tongyi-MAI/Z-Image-Turbo', local_dir='./models/Z-Image-Turbo')"
deactivate
```
This will download approximately 32GB of model files.


### Method 2: Manual Download from Hugging Face Website

1. Visit: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/main
2. Download all files in the repository
3. Create the following directory structure:
   ```
   ~/models/
   └── Z-Image-Turbo/
       ├── model_index.json
       ├── scheduler/
       ├── text_encoder/
       ├── text_encoder_2/
       ├── tokenizer/
       ├── tokenizer_2/
       ├── transformer/
       ├── vae/
       └── ... (other model files)
   ```

## 📁 Step 2: Verify Model Files Location

Ensure your model files are organized correctly:

```bash
# Your directory structure should look like this:
~/models/
└── Z-Image-Turbo/
    ├── model_index.json          # Main configuration file
    ├── scheduler/
    │   └── scheduler_config.json
    ├── text_encoder/
    │   ├── config.json
    │   └── model.safetensors
    ├── transformer/
    │   ├── config.json
    │   └── diffusion_pytorch_model.safetensors
    ├── vae/
    │   ├── config.json
    │   └── diffusion_pytorch_model.safetensors
    └── ... (other components)
```

Verify the model files exist:
```bash
ls -lh ~/models/Z-Image-Turbo/
```

## 🚀 Step 3: Run with Docker Compose (Recommended)

Docker Compose simplifies the deployment process by managing all configuration in a single file.

### Start the Service

```bash
cd ~/Projects/z_image_turbo_docker

# Build and start the container
docker compose up -d
```

This command will:
1. Build the Docker image if it doesn't exist
2. Create and start the container with all necessary configurations
3. Run in detached mode (background)

### View Logs

```bash
docker compose logs -f
```

### Stop the Service

```bash
docker compose down
```

### Restart the Service

```bash
docker compose restart
```

### Rebuild and Restart

```bash
docker compose up -d --build
```

### Configuration

Edit `docker-compose.yml` to customize:
- **Port mapping**: Change `7860:7860` to use a different host port
- **Model path**: Modify the volume mount `~/models:/models`
- **Environment variables**: Adjust `ENABLE_COMPILE`, `ATTENTION_BACKEND`, etc.
- **Shared memory**: Change `shm_size` if needed

## 🔨 Alternative: Manual Docker Commands

If you prefer not to use Docker Compose, you can use traditional Docker commands.

### Build the Docker Image

```bash
cd ~/Projects/z_image_turbo_docker

# Build the Docker image (this may take 10-15 minutes)
docker build -t z-image-turbo:latest .
```

**Note**: The build process installs PyTorch, diffusers, and other dependencies but does NOT download the model. The model will be mounted from your local directory at runtime.

### Run the Docker Container

#### Basic Run Command

```bash
docker run -d \
  --name z-image-turbo \
  --gpus all \
  -p 7860:7860 \
  -v ~/models:/models \
  z-image-turbo:latest
```

#### Run Command with Additional Options

```bash
docker run -d \
  --name z-image-turbo \
  --gpus all \
  -p 7860:7860 \
  -v ~/models:/models \
  -e ENABLE_COMPILE=false \
  -e ATTENTION_BACKEND=sdpa \
  --shm-size=8g \
  --restart unless-stopped \
  z-image-turbo:latest
```

#### Command Breakdown:
- `--name z-image-turbo`: Names the container for easy reference
- `--gpus all`: Grants access to all available GPUs
- `-p 7860:7860`: Maps port 7860 (host) to 7860 (container) for Gradio interface
- `-v ~/models:/models`: Mounts your model directory into the container
- `-e ENABLE_COMPILE=false`: Disables torch.compile (optional, set to `true` for faster inference after warmup)
- `-e ATTENTION_BACKEND=sdpa`: Uses scaled dot-product attention (options: `sdpa`, `flash`, `flash_3`)
- `--shm-size=8g`: Increases shared memory (helps with large batch processing)
- `--restart unless-stopped`: Auto-restarts container on failure
- `-d`: Runs in detached mode (background)

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `/models/Z-Image-Turbo` | Path to model inside container |
| `ENABLE_COMPILE` | `false` | Enable torch.compile for faster inference (slower first run) |
| `ATTENTION_BACKEND` | `sdpa` | Attention backend: `sdpa`, `flash`, or `flash_3` |
| `GRADIO_SERVER_NAME` | `0.0.0.0` | Gradio server host |
| `GRADIO_SERVER_PORT` | `7860` | Gradio server port |

## 🌐 Step 4: Access the Gradio Interface

1. **Wait for startup**: The container takes 30-60 seconds to initialize and load the model.

2. **Check container logs**:

   With Docker Compose:
   ```bash
   docker compose logs -f
   ```

   With Docker:
   ```bash
   docker logs -f z-image-turbo
   ```

   Wait until you see:
   ```
   Pipeline loaded successfully!
   Starting Gradio interface...
   Running on local URL:  http://0.0.0.0:7860
   ```

3. **Open your browser**:
   - **Local access**: http://localhost:7860
   - **Remote access**: http://YOUR_SERVER_IP:7860

4. **Start generating images**!

## 🎨 Using the Interface

### Basic Usage
1. Enter a text prompt describing your desired image
2. (Optional) Adjust resolution, inference steps, and seed
3. Click "🎨 Generate Image"
4. Wait for generation (typically 3-10 seconds depending on resolution)

### Tips for Best Results
- **Inference Steps**: 8-9 steps are optimal for Z-Image-Turbo
- **Guidance Scale**: Keep at 0.0 for Turbo model (distilled model doesn't need CFG)
- **Resolution**: Start with 1024x1024, then experiment with other ratios
- **Prompt Quality**: Be descriptive with details about lighting, style, composition

## 🔧 Container Management

### With Docker Compose (Recommended)

#### View Container Logs
```bash
docker compose logs -f
```

#### Stop the Service
```bash
docker compose down
```

#### Start the Service
```bash
docker compose up -d
```

#### Restart the Service
```bash
docker compose restart
```

#### Rebuild and Restart
```bash
docker compose up -d --build
```

#### Access Container Shell (for debugging)
```bash
docker compose exec z-image-turbo /bin/bash
```

### With Docker Commands

#### View Container Logs
```bash
docker logs -f z-image-turbo
```

#### Stop the Container
```bash
docker stop z-image-turbo
```

#### Start the Container
```bash
docker start z-image-turbo
```

#### Restart the Container
```bash
docker restart z-image-turbo
```

#### Remove the Container
```bash
docker stop z-image-turbo
docker rm z-image-turbo
```

#### Access Container Shell (for debugging)
```bash
docker exec -it z-image-turbo /bin/bash
```

## 🐛 Troubleshooting

### Issue: "Error loading pipeline"

**Cause**: Model files not found or incomplete.

**Solution**:
1. Verify model files exist:
   ```bash
   ls -lh ~/models/Z-Image-Turbo/
   ```
2. Check if `model_index.json` exists
3. Ensure volume mount is correct in `docker-compose.yml` or with `-v ~/models:/models`
4. Re-download the model if files are missing

### Issue: "CUDA out of memory"

**Cause**: GPU VRAM exhausted.

**Solutions**:
- Reduce image resolution (try 768x768 or 512x512)
- Reduce inference steps
- Ensure no other GPU processes are running:
  ```bash
  nvidia-smi
  ```
- Restart the container:

  With Docker Compose:
  ```bash
  docker compose restart
  ```

  With Docker:
  ```bash
  docker restart z-image-turbo
  ```

### Issue: "docker: Error response from daemon: could not select device driver"

**Cause**: NVIDIA Container Toolkit not installed or Docker daemon not restarted.

**Solution**:
```bash
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Issue: Container exits immediately

**Check logs**:

With Docker Compose:
```bash
docker compose logs
```

With Docker:
```bash
docker logs z-image-turbo
```

**Common causes**:
- Model path incorrect
- GPU not accessible
- Out of memory

### Issue: Slow generation (>30 seconds)

**Solutions**:
1. Enable torch.compile (faster after first generation):

   Edit `docker-compose.yml`:
   ```yaml
   environment:
     - ENABLE_COMPILE=true
   ```

   Or with Docker:
   ```bash
   docker run -e ENABLE_COMPILE=true ...
   ```

2. Try Flash Attention (if supported):

   Edit `docker-compose.yml`:
   ```yaml
   environment:
     - ATTENTION_BACKEND=flash
   ```

   Or with Docker:
   ```bash
   docker run -e ATTENTION_BACKEND=flash ...
   ```

3. Ensure GPU is being used:

   With Docker Compose:
   ```bash
   docker compose exec z-image-turbo nvidia-smi
   ```

   With Docker:
   ```bash
   docker exec z-image-turbo nvidia-smi
   ```

### Issue: Cannot access from remote machine

**Solutions**:
1. Check firewall rules:
   ```bash
   sudo ufw allow 7860/tcp
   ```
2. Ensure container is listening on 0.0.0.0:

   With Docker Compose:
   ```bash
   docker compose logs | grep "Running on"
   ```

   With Docker:
   ```bash
   docker logs z-image-turbo | grep "Running on"
   ```

3. Verify port mapping:
   ```bash
   docker ps | grep z-image-turbo
   ```

### Issue: "Killed" message in logs

**Cause**: System OOM (Out of Memory) killer.

**Solution**:
- Increase system RAM
- Reduce resolution
- Add swap space:
  ```bash
  sudo fallocate -l 8G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  ```

## 📊 Performance Benchmarks

Expected generation times on different hardware:

| GPU | Resolution | Steps | Time |
|-----|------------|-------|------|
| RTX 4090 | 1024x1024 | 9 | ~3-5s |
| RTX 3090 | 1024x1024 | 9 | ~5-7s |
| A100 | 1024x1024 | 9 | ~2-4s |
| RTX 4080 | 1024x1024 | 9 | ~4-6s |

*First generation may be slower due to model compilation if ENABLE_COMPILE=true*

## 🔒 Security Notes

- The Gradio interface is exposed on `0.0.0.0:7860` by default (accessible from any IP)
- For production use, consider:
  - Adding authentication to Gradio
  - Using a reverse proxy (nginx) with SSL
  - Restricting access with firewall rules
  - Not exposing port 7860 directly to the internet

## 📚 Additional Resources

- **Z-Image GitHub**: https://github.com/Tongyi-MAI/Z-Image
- **Model on Hugging Face**: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- **Diffusers Documentation**: https://huggingface.co/docs/diffusers
- **Gradio Documentation**: https://gradio.app/docs
- **Docker Compose Documentation**: https://docs.docker.com/compose/

## 📝 Notes

> ⚠️ **Important**: This localhost (127.0.0.1 or localhost:7860) refers to the **localhost of the computer that I'm using to run the application**, not your local machine. To access it locally or remotely, you'll need to deploy the application on your own system following the instructions above.

- The model requires approximately 12-14GB VRAM during inference
- First generation may be slower if torch.compile is enabled (warmup overhead)
- The container automatically downloads additional dependencies on first run
- Model files are read from the mounted volume and never modified
- You can mount different model paths by changing the volume mount in `docker-compose.yml`

## 🆘 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Review container logs:
   - Docker Compose: `docker compose logs`
   - Docker: `docker logs z-image-turbo`
3. Ensure your GPU drivers are up to date
4. Verify model files are complete and correct
5. Check Docker and NVIDIA Container Toolkit are properly installed

## 📄 License

This Docker setup is provided as-is. Please refer to the Z-Image repository for model licensing information.

---

**Happy Generating! 🎨✨**