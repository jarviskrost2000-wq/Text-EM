import json, glob, os
from ..config import *

os.makedirs(os.path.dirname(f"{P_TRAIN_DATA}/train.jsonl"), exist_ok=True)
os.makedirs(os.path.dirname(f"{P_TEST_DATA}/test.jsonl"), exist_ok=True)

#{"messages": [{"role": "system", "content": "You are a helpful assistant."},
#{"role": "user", "content": "What is in this image?"}, 
#{"role": "assistant", "content": "It's a cat sitting on a chair."}]}

def extract_format_save():
    blob = {"messages":[]}
    train_files = glob.glob(f"{R_TRAIN_DATA}/*.jsonl")
    test_files = glob.glob(f"{R_TEST_DATA}/*.jsonl")
    
    with open(f"{P_TRAIN_DATA}/train.jsonl", "a", encoding="utf-8") as f:
        for train_file in train_files:
            with open(train_file, "r", encoding="utf-8") as t:
                for line in t:
                    blob["messages"].append({"role":"system", "content":line["instruction"]},
                        {"role":"user", "content":line["input"]},
                            {"role":"assistant", "content":line["output"]})
        f.write(blob)
        blob = {"messages": []}

    with open(f"{P_TEST_DATA}/test.jsonl", "a", encoding="utf-8") as r:
        for test_file in test_files:
            with open(test_file, "r", encoding="utf-8") as q:
                for l in q:
                    blob["messages"].append({"role":"system", "content":l["instruction"]},
                        {"role":"user", "content":l["input"]},
                            {"role":"assistant", "content":l["output"]})
        r.write(blob)
        blob = {"messages": []}
    print("completed")