from datasets import load_dataset
from ..config import *

def load_dataset():
    ds = load_dataset("json", data_files={
        "train": P_TRAIN_DATA,
        "test": P_TEST_DATA
    })
    print("data loaded")
    return ds