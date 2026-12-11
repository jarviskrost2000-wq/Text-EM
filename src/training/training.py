import torch
from trl import SFTTrainer, SFTConfig
from unsloth import FastVisionModel, is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from ..dataset.load_dataset import load_dataset
from ..config import *

def _to_vl(example):
    # Qwen3-VL's processor expects content as a list of typed parts
    return {"messages": [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in example["messages"]
    ]}

def train(model, tokenizer):
    ds = load_dataset()
    train_ds = [_to_vl(x) for x in ds["train"]]
    eval_ds = [_to_vl(x) for x in ds["test"]]

    FastVisionModel.for_training(model)
    print("training...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=SFTConfig(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=4,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim="adamw_8bit",
            lr_scheduler_type="linear",
            warmup_steps=5,
            eval_strategy="steps",
            eval_steps=31,
            logging_steps=10,
            save_steps=62,
            save_total_limit=2,
            output_dir=CHECKPOINT_DIR,
            report_to="none",
            seed=3407,
            # required for vision/collator-based training
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=MSL,  # use max_seq_length on older TRL versions
        ),
    )
    trainer.train()
    print("completed")
    return trainer