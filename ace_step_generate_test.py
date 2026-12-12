
import modal

import os

import json

import time

import subprocess

import urllib.request

import urllib.error

from pathlib import Path

app = modal.App("synapse-ace-step-generation")

model_volume = modal.Volume.from_name("synapse-ace-step-models")

image = (

    modal.Image.debian_slim(python_version="3.12")

    .apt_install("git", "ffmpeg", "libsndfile1")

    .run_commands(

        "pip install --no-cache-dir uv",

        "git clone https://github.com/ACE-Music/ACE-Step-1.5.git /opt/ACE-Step-1.5",

        "cd /opt/ACE-Step-1.5 && uv sync",

    )

)

def post_json(url, payload):

    data = json.dumps(payload).encode()

    request = urllib.request.Request(

        url,

        data=data,

        headers={"Content-Type": "application/json"},

        method="POST",

    )

    with urllib.request.urlopen(request, timeout=60) as response:

        return json.loads(response.read().decode())

def unwrap(payload):

    if isinstance(payload, dict) and "data" in payload:

        return payload["data"]

    return payload

@app.function(

    image=image,

    gpu="L40S",

    volumes={"/models": model_volume},

    timeout=1800,

)

def generate():

    repo = Path("/opt/ACE-Step-1.5")

    checkpoints = Path("/models/checkpoints")

    checkpoint_link = repo / "checkpoints"

    python_bin = repo / ".venv/bin/python"

    if not checkpoints.exists():

        raise RuntimeError("Modal checkpoints are missing.")

    if checkpoint_link.is_symlink():

        checkpoint_link.unlink()

    elif checkpoint_link.exists():

        raise RuntimeError("Unexpected checkpoints directory in repo.")

    checkpoint_link.symlink_to(checkpoints, target_is_directory=True)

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

    log_path = Path("/tmp/ace-step-generation.log")

    print("SYNAPSE MUSIC AI — FIRST GENERATION")

    print("GPU: NVIDIA L40S")

    print("DiT: ACE-Step XL-SFT 4B")

    print("LM: ACE-Step 5Hz LM 4B")

    print("Starting API...", flush=True)

    process = None

    try:

        with log_path.open("w") as log_file:

            process = subprocess.Popen(

                [str(python_bin), "-m", "acestep.api_server"],

                cwd=str(repo),

                env=env,

                stdout=log_file,

                stderr=subprocess.STDOUT,

            )

            deadline = time.time() + 900

            while time.time() < deadline:

                if process.poll() is not None:

                    raise RuntimeError("ACE-Step API exited during startup.")

                try:

                    with urllib.request.urlopen(

                        "http://127.0.0.1:8001/health",

                        timeout=5,

                    ) as response:

                        health = json.loads(response.read().decode())

                    health_data = unwrap(health)

                    print("Health:", health, flush=True)

                    if (

                        isinstance(health_data, dict)

                        and health_data.get("models_initialized")

                        and health_data.get("llm_initialized")

                    ):

                        break

                except Exception:

                    pass

                time.sleep(5)

            else:

                raise TimeoutError("ACE-Step startup timed out.")

            print("Both models are initialised.", flush=True)

            print("Submitting generation...", flush=True)

            audio_dir = repo / ".cache/acestep/tmp/api_audio"
            existing_audio = (
                {f.name for f in audio_dir.glob("*.mp3")}
                if audio_dir.exists() else set()
            )
            stable_audio_sizes = {}

            submission = post_json(

                "http://127.0.0.1:8001/release_task",

                {

                    "task_type": "text2music",

                    "model": "acestep-v15-xl-sft",

                    "prompt": (

                        "Original instrumental electronic dance music, "

                        "driving four-on-the-floor rhythm, powerful bassline, "

                        "evolving synthesizer arpeggios, crisp electronic "

                        "percussion, atmospheric intro, energetic build, "

                        "powerful drop and structured outro. "

                        "Polished studio production. No vocals."

                    ),

                    "lyrics": "",

                    "thinking": False,

                    "audio_duration": 15,

                    "inference_steps": 8,

                    "guidance_scale": 7.0,

                    "audio_format": "mp3",

                    "use_random_seed": True,

                },

            )

            submission_data = unwrap(submission)

            if not isinstance(submission_data, dict):

                raise RuntimeError(f"Unexpected submission response: {submission}")

            task_id = submission_data.get("task_id")

            if not task_id:

                raise RuntimeError(f"No task ID returned: {submission}")

            print("Task ID:", task_id, flush=True)

            deadline = time.time() + 900

            last_progress = None

            while time.time() < deadline:

                # Fallback: detect newly generated audio directly.
                if audio_dir.exists():
                    for audio_file in audio_dir.glob("*.mp3"):
                        if audio_file.name in existing_audio:
                            continue

                        try:
                            size = audio_file.stat().st_size
                            previous_size = stable_audio_sizes.get(audio_file.name)

                            if size > 0 and size == previous_size:
                                audio_bytes = audio_file.read_bytes()

                                print(
                                    f"Generation complete (direct file recovery): {audio_file.name}",
                                    flush=True,
                                )

                                return {
                                    "filename": audio_file.name,
                                    "audio_bytes": audio_bytes,
                                    "task_id": task_id,
                                    "health": health,
                                }

                            stable_audio_sizes[audio_file.name] = size

                        except FileNotFoundError:
                            continue

                query = post_json(

                    "http://127.0.0.1:8001/query_result",

                    {"task_id_list": json.dumps([task_id])},

                )

                query_data = unwrap(query)

                if isinstance(query_data, list) and query_data:

                    item = query_data[0]

                elif isinstance(query_data, dict):

                    item = query_data

                else:

                    raise RuntimeError(f"Unexpected query response: {query}")

                progress = item.get("progress_text")

                if progress and progress != last_progress:

                    print("Progress:", progress, flush=True)

                    last_progress = progress

                raw_result = item.get("result", "[]")

                try:

                    result_items = (

                        json.loads(raw_result)

                        if isinstance(raw_result, str)

                        else raw_result

                    )

                except Exception:

                    result_items = []

                if isinstance(result_items, list):

                    for result_item in result_items:

                        if not isinstance(result_item, dict):

                            continue

                        if result_item.get("error"):

                            raise RuntimeError(

                                f"Generation failed: {result_item['error']}"

                            )

                        audio_path = result_item.get("file")

                        if audio_path:

                            audio_file = Path(audio_path)

                            if audio_file.is_file():

                                audio_bytes = audio_file.read_bytes()

                                print(

                                    f"Generation complete: {audio_file.name}",

                                    flush=True,

                                )

                                return {

                                    "filename": audio_file.name,

                                    "audio_bytes": audio_bytes,

                                    "task_id": task_id,

                                    "health": health,

                                }

                if item.get("status") == 2:

                    raise RuntimeError(

                        f"Task ended without audio: {item}"

                    )

                time.sleep(5)

            raise TimeoutError("Music generation timed out.")

    finally:

        if process is not None and process.poll() is None:

            process.terminate()

            try:

                process.wait(timeout=30)

            except subprocess.TimeoutExpired:

                process.kill()

        if log_path.exists():

            print("\n--- ACE-Step log (last 60 lines) ---")

            for line in log_path.read_text(

                errors="replace"

            ).splitlines()[-60:]:

                print(line)

@app.local_entrypoint()

def main():

    result = generate.remote()

    output_dir = Path("generated")

    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "synapse_first_generation.mp3"

    output_file.write_bytes(result["audio_bytes"])

    print("\n================================")

    print("SYNAPSE MUSIC AI — TEST COMPLETE")

    print("================================")

    print("Task:", result["task_id"])

    print("Audio:", output_file.resolve())

    print("Size:", len(result["audio_bytes"]), "bytes")

