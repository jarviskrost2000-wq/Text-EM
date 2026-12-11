from unsloth import FastVisionModel
from ..config import MODEL_DIR, MSL

def load_model():
    print("loading model")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=MODEL_DIR,
        max_seq_length=MSL,
        load_in_4bit=True,
    )
    return model, tokenizer