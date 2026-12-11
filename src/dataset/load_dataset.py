from datasets import load_dataset as hf_load_dataset
from ..config import P_TRAIN_DATA, P_TEST_DATA

def load_dataset():
    ds = hf_load_dataset("json", data_files={
        "train": P_TRAIN_DATA,
        "test": P_TEST_DATA,
    })
    print("data loaded")
    return ds