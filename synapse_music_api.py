import os
import json
import time
import hmac
import asyncio
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from contextlib import asynccontextmanager

import modal

APP_NAME = "synapse-music-api"
REPO = Path("/opt/ACE-Step-1.5")
CHECKPOINTS = Path("/models/checkpoints")
AUDIO_DIR = REPO / ".cache/acestep/tmp/api_audio"
API_URL = "http://127.0.0.1:8001"

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name("synapse-ace-step-models")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("fastapi", "python-multipart", "httpx")
    .run_commands(
        "pip install --no-cache-dir uv",
        "git clone https://github.com/ACE-Music/ACE-Step-1.5.git /opt/ACE-Step-1.5",
        "cd /opt/ACE-Step-1.5 && uv sync",
    )
)


def unwrap(payload):
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return payload


def parse_result(item):
    raw = item.get("result", [])
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = []
    return raw if isinstance(raw, (list, dict)) else []


def resolve_audio_path(file_value):
    if not file_value:
        return None

    value = str(file_value).strip()
    parsed = urlsplit(value)

    if parsed.path == "/v1/audio":
        paths = parse_qs(parsed.query).get("path", [])
        if not paths:
            return None
        value = paths[0]

    try:
        candidate = Path(value).resolve()
        audio_root = AUDIO_DIR.resolve()

        if (
            candidate.is_file()
            and candidate.is_relative_to(audio_root)
        ):
            return candidate
    except (OSError, ValueError):
        return None

    return None


@ app.function(
    image=image,
    gpu="L40S",
    volumes={"/models": model_volume},
    secrets=[modal.Secret.from_name("synapse-music-api")],
    max_containers=1,
    scaledown_window=300,
    timeout=3600,
    startup_timeout=1200,
)
@modal.asgi_app()
def web():
    import httpx
    from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask

    process = None
    log_handle = None

    @asynccontextmanager
    async def lifespan(api):
        nonlocal process, log_handle

        if not CHECKPOINTS.is_dir():
            raise RuntimeError("Modal model checkpoints are missing.")

        checkpoint_link = REPO / "checkpoints"
        if checkpoint_link.is_symlink():
            checkpoint_link.unlink()
        elif checkpoint_link.exists():
            raise RuntimeError("Unexpected checkpoints directory.")

        checkpoint_link.symlink_to(CHECKPOINTS, target_is_directory=True)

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
            "ACESTEP_CHECKPOINTS_DIR": str(CHECKPOINTS),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        })

        log_handle = open("/tmp/ace-step-api.log", "w")
        process = subprocess.Popen(
            [str(REPO / ".venv/bin/python"), "-m", "acestep.api_server"],
            cwd=str(REPO),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )

        deadline = time.time() + 900
        ready = False

        async with httpx.AsyncClient(timeout=10) as client:
            while time.time() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("ACE-Step exited during startup.")

                try:
                    response = await client.get(API_URL + "/health")
                    response.raise_for_status()
                    health = unwrap(response.json())

                    if (
                        isinstance(health, dict)
                        and health.get("models_initialized")
                        and health.get("llm_initialized")
                    ):
                        ready = True
                        break
                except Exception:
                    pass

                await asyncio.sleep(5)

        if not ready:
            raise RuntimeError("ACE-Step model startup timed out.")

        print("ACE-Step XL-SFT 4B and 5Hz LM 4B are ready.", flush=True)

        try:
            yield
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()

            if log_handle:
                log_handle.close()

    api = FastAPI(title="Synapse Music AI API", lifespan=lifespan)

    def authenticate(authorization):
        expected = os.environ.get("SYNAPSE_MODAL_API_KEY", "")
        supplied = ""

        if authorization and authorization.startswith("Bearer "):
            supplied = authorization[7:].strip()

        if not expected or not supplied or not hmac.compare_digest(
            supplied, expected
        ):
            raise HTTPException(status_code=401, detail="Unauthorised.")

    async def internal_query(client, task_id):
        response = await client.post(
            API_URL + "/query_result",
            json={"task_id_list": json.dumps([task_id])},
        )
        response.raise_for_status()
        data = unwrap(response.json())

        if isinstance(data, list) and data:
            return data[0]
        if isinstance(data, dict):
            return data

        raise HTTPException(
            status_code=502,
            detail="Unexpected ACE-Step job response.",
        )

    @api.get("/health")
    async def health(authorization: str | None = Header(default=None)):
        authenticate(authorization)

        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(API_URL + "/health")
            response.raise_for_status()
            data = unwrap(response.json())

        return {
            "ok": True,
            "service": "synapse-music-api",
            "models_initialized": bool(
                data.get("models_initialized")
            ),
            "llm_initialized": bool(data.get("llm_initialized")),
            "gpu": "L40S",
        }

    @api.post("/generate")
    async def generate(
        authorization: str | None = Header(default=None),
        task_type: str = Form("text2music"),
        prompt: str = Form(""),
        lyrics: str = Form(""),
        audio_duration: int = Form(120),
        inference_steps: int = Form(8),
        guidance_scale: float = Form(7.0),
        audio_cover_strength: float = Form(0.65),
        thinking: bool = Form(False),
        ref_audio: UploadFile | None = File(default=None),
        ctx_audio: UploadFile | None = File(default=None),
    ):
        authenticate(authorization)

        if task_type not in {"text2music", "cover", "repaint"}:
            raise HTTPException(status_code=422, detail="Invalid task type.")

        if task_type in {"cover", "repaint"} and ref_audio is None and ctx_audio is None:
            raise HTTPException(status_code=422, detail="This task requires uploaded reference audio.")

        if not prompt.strip() and not lyrics.strip() and task_type == "text2music":
            raise HTTPException(
                status_code=422,
                detail="Add a music description or lyrics.",
            )

        fields = {
            "task_type": task_type,
            "model": "acestep-v15-xl-sft",
            "prompt": prompt[:4000],
            "lyrics": lyrics[:12000],
            "audio_duration": str(max(15, min(600, audio_duration))),
            "inference_steps": str(max(1, min(100, inference_steps))),
            "guidance_scale": str(max(1.0, min(20.0, guidance_scale))),
            "audio_cover_strength": str(
                max(0.0, min(1.0, audio_cover_strength))
            ),
            "thinking": str(thinking).lower(),
            "audio_format": "mp3",
            "use_random_seed": "true",
        }

        files = {}
        opened = []

        try:
            if ref_audio is not None:
                ref_audio.file.seek(0)
                files["ref_audio"] = (
                    ref_audio.filename or "reference-audio",
                    ref_audio.file,
                    ref_audio.content_type or "application/octet-stream",
                )
                opened.append(ref_audio)

            if ctx_audio is not None:
                ctx_audio.file.seek(0)
                files["ctx_audio"] = (
                    ctx_audio.filename or "source-audio",
                    ctx_audio.file,
                    ctx_audio.content_type or "application/octet-stream",
                )
                opened.append(ctx_audio)

            async with httpx.AsyncClient(timeout=300) as client:
                response = await client.post(
                    API_URL + "/release_task",
                    data=fields,
                    files=files or None,
                )
                response.raise_for_status()
                result = unwrap(response.json())

            if not isinstance(result, dict):
                raise HTTPException(
                    status_code=502,
                    detail="Invalid ACE-Step submission response.",
                )

            task_id = result.get("task_id")
            if not task_id:
                raise HTTPException(
                    status_code=502,
                    detail="ACE-Step did not return a task ID.",
                )

            return {
                "ok": True,
                "task_id": str(task_id),
                "status": result.get("status", "queued"),
                "queue_position": result.get("queue_position"),
            }

        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail="ACE-Step rejected the generation request: "
                + exc.response.text[:1000],
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail="Could not reach the internal ACE-Step API: " + str(exc),
            )
        finally:
            for upload in opened:
                await upload.close()

    @api.get("/jobs/{task_id}")
    async def job_status(
        task_id: str,
        authorization: str | None = Header(default=None),
    ):
        authenticate(authorization)

        async with httpx.AsyncClient(timeout=30) as client:
            item = await internal_query(client, task_id)

        audio_path = None
        result_items = parse_result(item)
        if isinstance(result_items, dict):
            result_items = [result_items]
        for result in result_items:
            if isinstance(result, dict):
                if result.get("error"):
                    return {
                        "ok": True,
                        "task_id": task_id,
                        "status": "failed",
                        "error": str(result["error"]),
                    }

                candidate = resolve_audio_path(result.get("file"))
                if candidate:
                    audio_path = candidate
                    break

        if audio_path:
            status = "completed"
        elif item.get("status") == 2:
            status = "failed"
        else:
            status = "processing"

        return {
            "ok": True,
            "task_id": task_id,
            "status": status,
            "progress": item.get("progress_text"),
            "audio_available": audio_path is not None,
        }

    @api.get("/jobs/{task_id}/audio")
    async def job_audio(
        task_id: str,
        authorization: str | None = Header(default=None),
    ):
        authenticate(authorization)

        async with httpx.AsyncClient(timeout=30) as client:
            item = await internal_query(client, task_id)

        audio_path = None
        result_items = parse_result(item)
        if isinstance(result_items, dict):
            result_items = [result_items]
        for result in result_items:
            if isinstance(result, dict):
                candidate = resolve_audio_path(result.get("file"))
                if candidate:
                    audio_path = candidate
                    break

        if audio_path is None:
            raise HTTPException(
                status_code=409,
                detail="Generated audio is not ready yet.",
            )

        return FileResponse(
            str(audio_path),
            media_type="audio/mpeg",
            filename=audio_path.name,
        )

    return api
