import modal

app = modal.App("synapse-ace-step-inspect")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git /opt/ACE-Step-1.5"
    )
)

@app.function(image=image, timeout=600)
def inspect_api():
    import subprocess

    repo = "/opt/ACE-Step-1.5"

    print("\n========== API ENTRY POINTS ==========\n")
    subprocess.run([
        "grep", "-n", "-E",
        "acestep-api|api_server|console_scripts",
        f"{repo}/pyproject.toml"
    ])

    print("\n========== GENERATION ROUTES ==========\n")
    subprocess.run([
        "grep", "-R", "-n", "-E",
        "@app\\.(post|get)|@router\\.(post|get)|"
        "refer_audio|audio_cover|task_type|audio2audio|repaint",
        f"{repo}/acestep"
    ], text=True)

    print("\n========== API SERVER SOURCE ==========\n")
    subprocess.run([
        "sed", "-n", "1,260p",
        f"{repo}/acestep/api_server.py"
    ])

@app.local_entrypoint()
def main():
    inspect_api.remote()
