from unsloth import FastVisionModel
from trl import SFTTrainer, SFTConfig
import torch
from ..config import *

def load_model():
    print("loading model")
    model, tokenizer = FastVisionModel.from_pretrained(
    model_name=MODEL_DIR,
    max_seq_length=MSL,
    load_in_4bit=True)
    return model, tokenizer