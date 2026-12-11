BASE = "/content/drive/MyDrive/peyro_text_extraction_model"

R_TRAIN_DATA = f"{BASE}/data/raw/synthetic/train"
R_TEST_DATA = f"{BASE}/data/raw/synthetic/test"
P_TRAIN_DATA = f"{BASE}/data/processed/synthetic/train/train.jsonl"
P_TEST_DATA = f"{BASE}/data/processed/synthetic/test/test.jsonl"

EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
MODEL = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
MSL = 2048
MODEL_DIR = f"{BASE}/model/base_model/Qwen3-VL-4B-Instruct"
ADAPTER_DIR = f"{BASE}/run/v1/adapter"
CHECKPOINT_DIR = f"{BASE}/run/v1/checkpoints"