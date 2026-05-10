"""
Medical Fine-tuning with QLoRA + Unsloth
==========================================
Fine-tunes a quantized LLM (Llama-3.1-8B) on medical Q&A data
using 4-bit quantization + Low-Rank Adaptation (LoRA) via Unsloth.

Requirements:
    pip install unsloth trl peft bitsandbytes accelerate datasets transformers sentencepiece

Usage:
    python medical_qlora_finetune.py               # train + save adapter
    python medical_qlora_finetune.py --infer       # load saved adapter + run inference
    python medical_qlora_finetune.py --export_gguf # export to GGUF for Ollama/LM Studio
"""

import argparse
import time
import torch
from datasets import load_dataset, Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel


# ─────────────────────────────────────────────
#  CONFIG  (edit these)
# ─────────────────────────────────────────────
CONFIG = {
    # Model
    "model_name": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "max_seq_length": 2048,
    "load_in_4bit": True,           # 4-bit NF4 quantization

    # LoRA
    "lora_r": 16,                   # rank — try 8, 16, 32, 64
    "lora_alpha": 32,               # scaling (usually 2× rank)
    "lora_dropout": 0,              # 0 = optimal per Unsloth
    "target_modules": [             # which weight matrices get adapters
        "q_proj", "k_proj", "v_proj",
        "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],

    # Dataset
    "dataset_name": "medalpaca/medical_meadow_medqa",
    "dataset_split": "train",
    "dataset_sample": 5000,         # set None to use full dataset

    # Training
    "batch_size": 2,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 3,
    "learning_rate": 2e-4,
    "warmup_steps": 5,
    "weight_decay": 0.01,
    "seed": 42,
    "logging_steps": 10,
    "output_dir": "training_outputs",

    # Save paths
    "adapter_save_path": "medical_lora_adapter",
    "gguf_save_path": "medical_model_q4",
    "gguf_quantization": "q4_k_m",  # q4_k_m | q8_0 | q2_k | f16
}

# ─────────────────────────────────────────────
#  PROMPT TEMPLATE
# ─────────────────────────────────────────────
MEDICAL_PROMPT = """Below is a medical question. Answer it accurately and concisely.

### Question:
{}

### Context:
{}

### Answer:
{}"""


# ─────────────────────────────────────────────
#  STEP 1: GPU / Environment Check
# ─────────────────────────────────────────────
def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. This script requires an NVIDIA GPU.\n"
            "In Google Colab: Runtime → Change runtime type → T4 GPU"
        )
    props = torch.cuda.get_device_properties(0)
    total_vram = props.total_memory / 1e9
    print(f"✅ GPU: {props.name}")
    print(f"   VRAM: {total_vram:.1f} GB")
    if total_vram < 10:
        print("⚠️  Warning: < 10 GB VRAM detected. Reduce batch_size to 1.")
    return total_vram


# ─────────────────────────────────────────────
#  STEP 2: Load Base Model + Tokenizer
# ─────────────────────────────────────────────
def load_model():
    print(f"\n📦 Loading {CONFIG['model_name']} in 4-bit...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CONFIG["model_name"],
        max_seq_length=CONFIG["max_seq_length"],
        dtype=None,                         # auto-detect (bf16 on A100, fp16 on T4)
        load_in_4bit=CONFIG["load_in_4bit"],
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model loaded — {total_params:,} total parameters")
    print(f"   VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return model, tokenizer


# ─────────────────────────────────────────────
#  STEP 3: Apply LoRA Adapters
# ─────────────────────────────────────────────
def apply_lora(model):
    print("\n🔧 Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=CONFIG["lora_r"],
        target_modules=CONFIG["target_modules"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",   # saves ~30% VRAM
        random_state=CONFIG["seed"],
        use_rslora=False,
        loftq_config=None,
    )
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────
#  STEP 4: Load + Format Medical Dataset
# ─────────────────────────────────────────────
def load_medical_dataset(tokenizer):
    print(f"\n📂 Loading dataset: {CONFIG['dataset_name']}...")
    dataset = load_dataset(CONFIG["dataset_name"], split=CONFIG["dataset_split"])

    # Optionally subsample
    if CONFIG["dataset_sample"] and CONFIG["dataset_sample"] < len(dataset):
        dataset = dataset.select(range(CONFIG["dataset_sample"]))
        print(f"   Subsampled to {len(dataset):,} examples")
    else:
        print(f"   Full dataset: {len(dataset):,} examples")

    eos_token = tokenizer.eos_token

    def format_prompts(examples):
        """Format each example into the Alpaca medical prompt template."""
        instructions = examples["instruction"]
        inputs       = examples.get("input", [""] * len(instructions))
        outputs      = examples["output"]
        texts = []
        for instr, inp, out in zip(instructions, inputs, outputs):
            text = MEDICAL_PROMPT.format(
                instr,
                inp if inp else "",
                out,
            ) + eos_token
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(format_prompts, batched=True)
    print(f"✅ Dataset ready — sample:\n{dataset[0]['text'][:300]}...\n")
    return dataset


# ─────────────────────────────────────────────
#  STEP 5: Train
# ─────────────────────────────────────────────
def train(model, tokenizer, dataset):
    print("\n🎓 Setting up trainer...")
    use_bf16 = torch.cuda.is_bf16_supported()

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=CONFIG["max_seq_length"],
        dataset_num_proc=2,
        packing=False,          # set True for sequences much shorter than max_seq_length
        args=TrainingArguments(
            per_device_train_batch_size=CONFIG["batch_size"],
            gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
            warmup_steps=CONFIG["warmup_steps"],
            num_train_epochs=CONFIG["num_train_epochs"],
            learning_rate=CONFIG["learning_rate"],
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=CONFIG["logging_steps"],
            optim="adamw_8bit",                 # 8-bit Adam saves optimizer VRAM
            weight_decay=CONFIG["weight_decay"],
            lr_scheduler_type="linear",
            seed=CONFIG["seed"],
            output_dir=CONFIG["output_dir"],
            report_to="none",                   # set "wandb" if you use W&B
        ),
    )

    # Snapshot VRAM before training
    start_vram = torch.cuda.memory_reserved() / 1e9
    print(f"   VRAM reserved before training: {start_vram:.2f} GB")
    print(f"\n🚀 Training started — {CONFIG['num_train_epochs']} epochs, "
          f"effective batch size = {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}\n")

    t0 = time.time()
    trainer_stats = trainer.train()
    elapsed = time.time() - t0

    # Post-training report
    peak_vram = torch.cuda.max_memory_reserved() / 1e9
    lora_vram = peak_vram - start_vram
    final_loss = trainer_stats.metrics.get("train_loss", "N/A")

    print("\n" + "="*50)
    print("✅  Training complete!")
    print(f"   Time:          {elapsed / 60:.1f} min")
    print(f"   Final loss:    {final_loss}")
    print(f"   Peak VRAM:     {peak_vram:.2f} GB")
    print(f"   LoRA overhead: {lora_vram:.2f} GB")
    print("="*50)

    return trainer_stats


# ─────────────────────────────────────────────
#  STEP 6: Save LoRA Adapter
# ─────────────────────────────────────────────
def save_adapter(model, tokenizer):
    path = CONFIG["adapter_save_path"]
    print(f"\n💾 Saving LoRA adapter → {path}/")
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"✅ Adapter saved (check folder size — should be 50–200 MB)")


# ─────────────────────────────────────────────
#  STEP 7: Inference
# ─────────────────────────────────────────────
def run_inference(model=None, tokenizer=None):
    """Load saved adapter (if not already in memory) and answer medical queries."""
    if model is None or tokenizer is None:
        print(f"\n📂 Loading adapter from {CONFIG['adapter_save_path']}...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["adapter_save_path"],
            max_seq_length=CONFIG["max_seq_length"],
            dtype=None,
            load_in_4bit=CONFIG["load_in_4bit"],
        )

    # Switch to fast inference mode (2× faster in Unsloth)
    FastLanguageModel.for_inference(model)
    print("✅ Inference mode enabled\n")

    def ask(question, context="", max_new_tokens=300):
        prompt = MEDICAL_PROMPT.format(question, context, "")
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        return answer.strip()

    test_questions = [
        "What is the first-line treatment for type 2 diabetes mellitus?",
        "Explain the pathophysiology of myocardial infarction.",
        "What are the classic signs of increased intracranial pressure?",
        "What is the difference between Crohn's disease and ulcerative colitis?",
        "How does metformin work at the cellular level?",
    ]

    print("=" * 60)
    print("🏥  Medical Q&A — Fine-tuned Model Responses")
    print("=" * 60)
    for q in test_questions:
        print(f"\n❓ {q}")
        response = ask(q)
        print(f"💊 {response}")
        print("-" * 60)


# ─────────────────────────────────────────────
#  STEP 8: Export to GGUF (optional)
# ─────────────────────────────────────────────
def export_gguf(model, tokenizer):
    path = CONFIG["gguf_save_path"]
    method = CONFIG["gguf_quantization"]
    print(f"\n📦 Exporting to GGUF ({method}) → {path}/")
    print("   This merges the LoRA adapter into the base model first...")
    model.save_pretrained_gguf(path, tokenizer, quantization_method=method)
    print(f"✅ GGUF saved — use with Ollama or LM Studio")
    print(f"   Ollama: ollama create medical-llm -f {path}/Modelfile")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Medical QLoRA Fine-tuning with Unsloth")
    parser.add_argument("--infer",       action="store_true", help="Run inference on saved adapter")
    parser.add_argument("--export_gguf", action="store_true", help="Export to GGUF after training")
    parser.add_argument("--sample",      type=int, default=None, help="Override dataset sample size")
    parser.add_argument("--epochs",      type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--rank",        type=int, default=None, help="Override LoRA rank")
    args = parser.parse_args()

    # Apply CLI overrides
    if args.sample: CONFIG["dataset_sample"] = args.sample
    if args.epochs: CONFIG["num_train_epochs"] = args.epochs
    if args.rank:   CONFIG["lora_r"] = args.rank; CONFIG["lora_alpha"] = args.rank * 2

    print("=" * 60)
    print("  Medical QLoRA Fine-tuning — Unsloth + Llama-3")
    print("=" * 60)

    check_gpu()

    if args.infer:
        # Inference only — no training
        run_inference()
        return

    # Full pipeline
    model, tokenizer  = load_model()
    model             = apply_lora(model)
    dataset           = load_medical_dataset(tokenizer)
    train(model, tokenizer, dataset)
    save_adapter(model, tokenizer)
    run_inference(model, tokenizer)

    if args.export_gguf:
        export_gguf(model, tokenizer)

    print("\n🎉 All done!")


if __name__ == "__main__":
    main()
