import modal
import os
import subprocess
import time
import urllib.request
import urllib.error
from pathlib import Path

app = modal.App("synapse-ace-step-test")

model_volume = modal.Volume.from_name(
    "synapse-ace-step-models"
)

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
    gpu="L40S",
    volumes={"/models": model_volume},
    timeout=14400,
)
def test_model_initialization():
    repo = Path("/opt/ACE-Step-1.5")
    checkpoints = Path("/models/checkpoints")
    checkpoint_link = repo / "checkpoints"
    python_bin = repo / ".venv/bin/python"

    if not checkpoints.exists():
        raise RuntimeError("Modal model checkpoints are missing.")

    if checkpoint_link.is_symlink():
        checkpoint_link.unlink()
    elif checkpoint_link.exists():
        raise RuntimeError(
            f"Unexpected existing checkpoint path: {checkpoint_link}"
        )

    checkpoint_link.symlink_to(
        checkpoints,
        target_is_directory=True,
    )

    env = os.environ.copy()

    env.update({
        "ACESTEP_CONFIG_PATH": "acestep-v15-xl-sft",
        "ACESTEP_LM_MODEL_PATH": "acestep-5Hz-lm-4B",
        "ACESTEP_INIT_LLM": "true",
        "ACESTEP_NO_INIT": "false",
        "ACESTEP_DEVICE": "auto",
        "ACESTEP_OFFLOAD_TO_CPU": "false",
        "ACESTEP_LM_OFFLOAD_TO_CPU": "false",
        "ACESTEP_API_HOST": "127.0.0.1",
        "ACESTEP_API_PORT": "8001",
        "ACESTEP_CHECKPOINTS_DIR": str(checkpoints),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })

    print("SYNAPSE MUSIC AI — GPU MODEL INITIALISATION")
    print("==========================================")
    print("GPU: NVIDIA L40S")
    print("DiT: ACE-Step XL-SFT 4B")
    print("Language model: ACE-Step 5Hz LM 4B")
    print("Checkpoints:", checkpoints)
    print("Python:", python_bin)

    if not python_bin.exists():
        raise RuntimeError("ACE-Step virtual environment Python is missing.")

    log_path = Path("/tmp/ace-step-api-startup.log")

    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            [str(python_bin), "-m", "acestep.api_server"],
            cwd=str(repo),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        try:
            deadline = time.time() + 5400
            last_report = 0

            while time.time() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        "ACE-Step exited during initialisation."
                    )

                try:
                    with urllib.request.urlopen(
                        "http://127.0.0.1:8001/health",
                        timeout=5,
                    ) as response:
                        result = response.read().decode()
                        print("\nACE-Step health response:", result)
                        print("\nMODEL INITIALISATION SUCCESSFUL")
                        return result

                except (urllib.error.URLError, TimeoutError, OSError):
                    pass

                if time.time() - last_report >= 30:
                    print(
                        "Waiting for XL-SFT and 5Hz LM initialisation...",
                        flush=True,
                    )
                    last_report = time.time()

                time.sleep(5)

            raise TimeoutError(
                "ACE-Step did not become healthy within 90 minutes."
            )

        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()

            print("\n--- ACE-Step startup log (last 100 lines) ---")
            lines = log_path.read_text(
                errors="replace"
            ).splitlines()

            for line in lines[-100:]:
                print(line)


@app.local_entrypoint()
def main():
    print("Starting private L40S model initialisation test...")
    test_model_initialization.remote()
    print("GPU model test completed.")
