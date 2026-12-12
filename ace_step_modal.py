
import modal
import os
import sys
from pathlib import Path

app = modal.App("synapse-ace-step")

# Persistent model storage on Modal
model_volume = modal.Volume.from_name(
    "synapse-ace-step-models",
    create_if_missing=True
)

# ACE-Step 1.5 environment
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .run_commands(
        "pip install --no-cache-dir uv",
        "git clone https://github.com/ACE-Step/ACE-Step-1.5.git /opt/ACE-Step-1.5",
        "cd /opt/ACE-Step-1.5 && uv sync",
    )
)

@app.function(
    image=image,
    volumes={"/models": model_volume},
    timeout=14400,
)
def download_models():
    repo = Path("/opt/ACE-Step-1.5")
    venv_site = repo / ".venv/lib/python3.12/site-packages"
    checkpoints = Path("/models/checkpoints")

    checkpoints.mkdir(parents=True, exist_ok=True)

    # Configure model storage and download source
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(checkpoints)
    os.environ["ACESTEP_DOWNLOAD_SOURCE"] = "huggingface"

    # Use ACE-Step's own virtual environment dependencies
    sys.path.insert(0, str(venv_site))
    sys.path.insert(0, str(repo))

    # Verify the expected Python environment
    print("SYNAPSE MUSIC AI — MODEL DOWNLOAD")
    print("=================================")
    print("Python:", sys.executable)
    print("Repository:", repo)
    print("Virtual environment:", venv_site)
    print("Virtual environment exists:", venv_site.exists())
    print("Checkpoint destination:", checkpoints)

    import huggingface_hub
    import modelscope
    import loguru

    print("huggingface_hub:", huggingface_hub.__version__)
    print("ModelScope:", modelscope.__version__)
    print("Loguru:", loguru.__version__)

    from acestep.model_downloader import (
        download_main_model,
        download_submodel,
    )

    downloads = [
        (
            "Main components",
            lambda: download_main_model(
                checkpoints_dir=checkpoints,
                prefer_source="huggingface",
            ),
        ),
        (
            "XL-SFT 4B",
            lambda: download_submodel(
                "acestep-v15-xl-sft",
                checkpoints_dir=checkpoints,
                prefer_source="huggingface",
            ),
        ),
        (
            "5Hz LM 4B",
            lambda: download_submodel(
                "acestep-5Hz-lm-4B",
                checkpoints_dir=checkpoints,
                prefer_source="huggingface",
            ),
        ),
    ]

    for name, download in downloads:
        print(f"\n--- Downloading: {name} ---", flush=True)

        success, message = download()
        print(message, flush=True)

        if not success:
            model_volume.commit()
            raise RuntimeError(
                f"Download failed: {name}: {message}"
            )

        model_volume.commit()
        print(f"Committed to Modal Volume: {name}", flush=True)

    print("\nAll selected model downloads completed.")
    print("Checkpoint directory:", checkpoints)


@app.local_entrypoint()
def main():
    print("Starting ACE-Step model downloads on Modal...")
    download_models.remote()
    print("Model downloads completed.")
