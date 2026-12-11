import os
from huggingface_hub import snapshot_download
from ..config import MODEL, MODEL_DIR

def get_model():
    if os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        print("model already downloaded")
        return
    snapshot_download(repo_id=MODEL, local_dir=MODEL_DIR)
    print(f"downloaded model: {MODEL}")