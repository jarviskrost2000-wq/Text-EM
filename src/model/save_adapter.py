import os
from ..config import ADAPTER_DIR

def save_adapter(model, tokenizer):
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"adapter saved to {ADAPTER_DIR}")