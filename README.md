# Fine-Tuning Strategies & VRAM Estimation

A comprehensive guide to understanding GPU memory requirements for different fine-tuning methods and why techniques like LoRA/QLoRA make large language models accessible on consumer hardware.

## Overview

This project provides practical tools and explanations for:
- Estimating VRAM requirements for various fine-tuning strategies
- Understanding the trade-offs between full fine-tuning, LoRA, and QLoRA
- Calculating real trainable parameters with LoRA adapters
- Making informed decisions about which fine-tuning approach to use based on your hardware constraints

## Fine-Tuning Strategies Comparison

| Strategy | Trainable Params | Typical Dtype | Extra RAM | Notes |
|----------|-----------------|---------------|-----------|-------|
| **Full fine-tune** | 100% | FP16 | +Grads +Adam | Best accuracy, very expensive |
| **Layer-selective** | top-k layers | FP16 | proportional | Good compromise |
| **Adapters / Prefix / Prompt-tuning** | <1% | FP16 | tiny | Good for style / dialogue |
| **LoRA** | 0.1–1% (r × 2) | FP16 | small | Injects low-rank ΔW into Q/V/… |
| **QLoRA** | 0.1% LoRA in FP16 + base in 4-bit | Int4 + FP16 | minimal | Needs bitsandbytes 4-bit |

## VRAM Estimation Examples

### Llama-2-7B (6.74B parameters)

- **Full fine-tune**: ~51 GB VRAM
  - Weights: 12.9 GB
  - Gradients: 12.9 GB
  - Optimizer: 25.7 GB

- **LoRA (1% params)**: ~13 GB VRAM
  - Weights: 12.9 GB
  - Gradients: 129 MB
  - Optimizer: 257 MB

- **QLoRA (int4 base)**: ~3.6 GB VRAM
  - Weights: 3.2 GB
  - Gradients: 129 MB
  - Optimizer: 257 MB

## Key Features

### VRAM Calculator
The notebook includes a flexible VRAM estimation function that accounts for:
- Model weights (forward pass)
- Gradients (only for trainable params)
- Adam optimizer states (2× trainable params)
- Different data types (FP32, FP16, BF16, INT8, INT4)

### LoRA Deep Dive
Detailed explanation of why LoRA typically targets attention layers rather than MLP:
- Attention layers act as information routers
- Low-rank updates are more effective on square matrices
- MLP layers are highly redundant and harder to exploit with low-rank updates
- Empirical evidence showing 99%+ accuracy with Q & V adaptation only

## Installation

```bash
pip install transformers peft bitsandbytes accelerate --upgrade
```

## Usage

Open the Jupyter notebook `fine_tuning_strategies_vram.ipynb` and run the cells to:

1. Explore the fine-tuning taxonomy
2. Use the VRAM estimator with your own model parameters
3. See real trainable parameter counts with LoRA on GPT-2
4. Understand activation memory requirements
5. Learn when to use each fine-tuning strategy

## Key Takeaways

1. **Trainable-ratio** is the dominant factor for gradient & optimizer memory
2. **Quantizing frozen weights** (int8/4-bit) dramatically reduces base memory without affecting gradients
3. Activations scale with (batch × seq_len × layers) – not with parameter count
4. Modern approaches combine 4-bit base + LoRA + fused kernels to fit 7B models in <8 GB VRAM

## When to Use Each Strategy

| Situation | Recommendation |
|-----------|----------------|
| Memory-bound (≤8 GB VRAM) | Stick to `q_proj`, `v_proj`, maybe `o_proj` |
| Spare VRAM/latency budget, need SOTA accuracy | Add LoRA to `up_proj` and `gate_proj` |
| Domain shift (medical, legal) | Attention LoRA usually suffices |
| Continual pre-training on large corpora | Consider full-MLP LoRA or partial full fine-tune |

## Contributing

Feel free to open issues or submit pull requests with improvements, additional examples, or corrections.

## License

MIT License

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [A Note on LoRA](https://arxiv.org/html/2404.05086v1)
- [NVIDIA Performant LoRA Variants](https://docs.nvidia.com/nemo-framework/user-guide/latest/sft_peft/canonical_lora.html)
