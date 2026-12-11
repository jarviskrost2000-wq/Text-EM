from unsloth import FastVisionModel

def lora(model):
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,  # your data is text-only
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    print("added lora")
    return model