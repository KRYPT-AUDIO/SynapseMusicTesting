import modal
import subprocess

app = modal.App("synapse-ace-step-api-details")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git /opt/ACE-Step-1.5"
    )
)

@app.function(image=image, timeout=600)
def inspect():
    files = [
        "acestep/api/http/release_task_models.py",
        "acestep/api/http/release_task_route.py",
        "acestep/api/http/release_task_audio_paths.py",
        "acestep/api/http/query_result_route.py",
        "acestep/api/http/audio_route.py",
    ]

    for file in files:
        print(f"\n\n========== {file} ==========\n", flush=True)
        subprocess.run(
            ["sed", "-n", "1,260p", f"/opt/ACE-Step-1.5/{file}"],
            check=False,
        )

@app.local_entrypoint()
def main():
    inspect.remote()
