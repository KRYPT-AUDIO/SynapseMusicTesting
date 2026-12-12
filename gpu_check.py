import modal
import subprocess

app = modal.App("synapse-ace-step-test")

@app.function(
    gpu="T4",
    timeout=300
)
def gpu_check():
    print("SYNAPSE GPU TEST")
    print("================")
    subprocess.run(["nvidia-smi"], check=True)
    print("\nGPU successfully allocated!")

@app.local_entrypoint()
def main():
    print("Requesting Modal GPU...")
    gpu_check.remote()
    print("GPU test completed.")
