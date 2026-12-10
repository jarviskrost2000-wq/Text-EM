from trl import SFTTrainer, SFTConfig
from ..dataset.load_dataset import load_dataset
from ..config import *

ds = load_dataset()

def train(model, tokenizer):
    print("training...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MSL,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            num_train_epochs=EPOCH,
            learning_rate=LEARNING_RATE,
            eval_strategy="steps",
            eval_steps=31,
            logging_steps=10,
            save_steps=62,
            output_dir=CHECKPOINT_DIR,
        ),
    )
    trainer.train()
    print("completed")