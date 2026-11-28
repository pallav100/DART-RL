from huggingface_hub import snapshot_download

from paths import BASE_MODEL_DIR

MODEL_ID = "Qwen/Qwen2.5-1.5B"
LOCAL_DIR = str(BASE_MODEL_DIR)

print(f"Downloading {MODEL_ID} to {LOCAL_DIR}...")
snapshot_download(repo_id=MODEL_ID, local_dir=LOCAL_DIR)
print("Download complete! All files are now stored locally.")
