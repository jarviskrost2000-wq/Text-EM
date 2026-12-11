import json, glob, os
from ..config import R_TRAIN_DATA, R_TEST_DATA, P_TRAIN_DATA, P_TEST_DATA

def _convert(raw_dir, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for file in sorted(glob.glob(f"{raw_dir}/*.jsonl")):
            with open(file, "r", encoding="utf-8") as src:
                for line in src:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    example = {"messages": [
                        {"role": "system", "content": row["instruction"]},
                        {"role": "user", "content": row["input"]},
                        {"role": "assistant", "content": row["output"]},
                    ]}
                    out.write(json.dumps(example, ensure_ascii=False) + "\n")
                    count += 1
    print(f"{out_path}: {count} examples")

def extract_format_save():
    _convert(R_TRAIN_DATA, P_TRAIN_DATA)
    _convert(R_TEST_DATA, P_TEST_DATA)
    print("completed")