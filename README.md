# 🏥 Medical Fine-tuning with QLoRA + Unsloth

Fine-tune a large language model on medical Q&A data using **4-bit quantization** and **Low-Rank Adaptation (LoRA)** — all inside Google Colab's free T4 GPU.

> **Stack:** Unsloth · bitsandbytes · PEFT · TRL · HuggingFace Transformers  
> **Base model:** Llama-3.1-8B-Instruct (or any Unsloth-supported model)  
> **Dataset:** medalpaca/medical_meadow_medqa (11k USMLE-style Q&A pairs)

---

## 📐 Architecture

```
Medical Dataset (Q&A pairs)
        ↓
  Alpaca Prompt Template
        ↓
  Llama-3.1-8B (frozen, 4-bit NF4)
        +
  LoRA Adapters (trainable, ~1% of params)
        ↓
  SFTTrainer (3 epochs, 8-bit Adam)
        ↓
  Saved Adapter (~100 MB)  →  Inference / GGUF export
```

---

## ⚡ Quick Start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com) → **Runtime → Change runtime type → T4 GPU**

2. Clone this repo or upload `medical_qlora_finetune.py`

3. Install dependencies:
```bash
pip install unsloth trl peft bitsandbytes accelerate datasets transformers sentencepiece
```

4. Run training:
```bash
python medical_qlora_finetune.py
```

5. Inference only (after training):
```bash
python medical_qlora_finetune.py --infer
```

6. Export to GGUF (for Ollama / LM Studio):
```bash
python medical_qlora_finetune.py --export_gguf
```

---

## 🛠️ Configuration

All key settings live in the `CONFIG` dictionary at the top of `medical_qlora_finetune.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `unsloth/Meta-Llama-3.1-8B-Instruct` | Base model to fine-tune |
| `max_seq_length` | `2048` | Maximum token context window |
| `load_in_4bit` | `True` | Enable 4-bit NF4 quantization |
| `lora_r` | `16` | LoRA rank (try 8–64; higher = more capacity) |
| `lora_alpha` | `32` | LoRA scaling factor (usually 2× rank) |
| `dataset_sample` | `5000` | Number of training examples (None = full dataset) |
| `num_train_epochs` | `3` | Training epochs |
| `learning_rate` | `2e-4` | AdamW learning rate |
| `batch_size` | `2` | Per-device batch size |
| `gradient_accumulation_steps` | `4` | Effective batch = batch × accum = 8 |

You can also override common settings via CLI flags:

```bash
python medical_qlora_finetune.py --epochs 5 --rank 32 --sample 10000
```

---

## 💾 Memory Usage (T4 GPU — 16 GB VRAM)

| Component | VRAM |
|-----------|------|
| 4-bit model weights (NF4) | ~5.9 GB |
| 8-bit optimizer states | ~2.8 GB |
| Activations (grad checkpointing) | ~1.9 GB |
| LoRA adapter parameters | ~0.3 GB |
| Dataset + misc | ~1.2 GB |
| **Total** | **~12.1 GB** |

**Key memory-saving techniques used:**
- `load_in_4bit=True` — stores weights in NF4 format (75% memory reduction vs fp32)
- `use_gradient_checkpointing="unsloth"` — recomputes activations during backward pass (saves ~30% VRAM)
- `optim="adamw_8bit"` — 8-bit Adam optimizer states (saves ~75% optimizer memory)

---

## 📊 What to Expect During Training

| Epoch | Typical Loss | What's Happening |
|-------|-------------|-----------------|
| 1 | 1.8 → 1.2 | Model learns prompt template and medical vocabulary |
| 2 | 1.2 → 0.9 | Medical reasoning patterns emerge |
| 3 | 0.9 → 0.7 | Domain specialization; stop if loss < 0.5 (overfitting) |

Training time on **T4 GPU** with 5,000 examples, 3 epochs: ~45–60 minutes.

---

## 🗂️ Project Structure

```
medical-qlora-unsloth/
├── medical_qlora_finetune.py   ← main script (all-in-one)
├── README.md                   ← this file
├── requirements.txt            ← pip dependencies
└── medical_lora_adapter/       ← saved after training (auto-created)
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── tokenizer files...
```

---

## 🔄 Supported Models

Any Unsloth-supported model works. Swap the `model_name` in CONFIG:

| Model | VRAM (4-bit) | Notes |
|-------|-------------|-------|
| `unsloth/Meta-Llama-3.1-8B-Instruct` | ~6 GB | Recommended default |
| `unsloth/Llama-3.2-3B-Instruct` | ~3 GB | Fits on smaller GPUs |
| `unsloth/DeepSeek-R1-Distill-Llama-8B` | ~6 GB | Strong reasoning |
| `unsloth/mistral-7b-instruct-v0.3` | ~5.5 GB | Good alternative |
| `unsloth/Phi-3-mini-4k-instruct` | ~3.5 GB | Lightweight option |

---

## 🩺 Prompt Format

The model is fine-tuned with the Alpaca instruction format adapted for medicine:

```
Below is a medical question. Answer it accurately and concisely.

### Question:
What is the first-line treatment for type 2 diabetes mellitus?

### Context:


### Answer:
Metformin (biguanide) is the first-line pharmacological treatment...
```

---

## 📤 Exporting the Model

### Save adapter only (small, ~100 MB)
```python
model.save_pretrained("medical_lora_adapter")
tokenizer.save_pretrained("medical_lora_adapter")
```

### Push to HuggingFace Hub
```python
model.push_to_hub("your-username/medical-llama3-lora", token="hf_xxx")
```

### Export to GGUF (for local use with Ollama)
```bash
python medical_qlora_finetune.py --export_gguf
# Then: ollama create medical-llm -f medical_model_q4/Modelfile
```

---

## ⚠️ Disclaimer

This model is for **educational purposes only**. It is not validated for clinical use. Do not use AI-generated medical responses as a substitute for professional medical advice, diagnosis, or treatment.

---

## 📚 References

- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [QLoRA Paper (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314)
- [LoRA Paper (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)
- [medalpaca/medical_meadow_medqa Dataset](https://huggingface.co/datasets/medalpaca/medical_meadow_medqa)
- [TRL SFTTrainer Docs](https://huggingface.co/docs/trl/sft_trainer)
