from huggingface_hub import snapshot_download
from ..config import *

def get_model():
    save_model = snapshot_download(
        repo_id = MODEL,
        local_dir = MODEL_DIR,
    )
    print(f"downloaded model: {MODEL}")