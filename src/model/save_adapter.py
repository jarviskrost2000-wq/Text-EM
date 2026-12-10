def save_adapter(model, tokenizer):
    print("saving adapters")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)