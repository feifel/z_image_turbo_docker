from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Tongyi-MAI/Z-Image-Turbo",
    local_dir="./models/Z-Image-Turbo",
    local_dir_use_symlinks=False
)
