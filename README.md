# Fine-Tuning Strategies & VRAM Estimation

An educational notebook and offline Python calculator for comparing simplified GPU tensor-memory budgets. It is a memory-planning exercise, not a trained model or production deployment.

## Quick start (Python 3.10+)

No GPU, model weights, API keys, network or third-party packages are required for the estimator.

```bash
python vram_estimator.py --base-params 6740000000 --trainable-base-params 6740000000
python vram_estimator.py --base-params 6740000000 --adapter-params 67400000
python vram_estimator.py --base-params 6740000000 --base-dtype int4 --adapter-params 67400000
python -m unittest discover -s tests -v
```

The first example models full fine-tuning; the second and third use an illustrative 1% *additional* adapter parameter count for LoRA and a QLoRA-style frozen quantized base. The actual count depends on target layers and rank. Change the CLI's dtype and optimizer flags to examine other assumptions (`python vram_estimator.py --help`).

## Notebook

Open [fine_tuning_strategies_vram.ipynb](fine_tuning_strategies_vram.ipynb) in Jupyter from the repository root and run the cells. Install Jupyter separately if needed. The default cells use the same estimator as the CLI. An optional, disabled-by-default cell demonstrates the number of trainable LoRA parameters using a randomly initialized tiny GPT-2 configuration. It requires compatible PyTorch, Transformers and PEFT packages, but downloads no checkpoint and does not train. That optional path is not covered by the standard-library tests.

## What the estimate includes

- Resident base weights, using the chosen dtype's nominal storage width.
- Additional trainable adapter weights, in the specified floating-point training dtype.
- Gradients for the requested trainable base and adapter counts.
- Two Adam moment tensors (FP32 by default), or zero states for SGD without momentum.

All values are MiB (2^20 bytes), not decimal MB. Quantized base weights are assumed frozen. The total is an analytical tensor-storage estimate, **not actual peak VRAM or a hardware-fit guarantee**. It excludes activation memory, master weights, quantization scales/metadata, optimizer implementation details, temporary workspaces, allocator overhead and other runtime allocations. No GPU execution or training results are claimed.

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [A Note on LoRA](https://arxiv.org/html/2404.05086v1)
- [NVIDIA Performant LoRA Variants](https://docs.nvidia.com/nemo-framework/user-guide/latest/sft_peft/canonical_lora.html)

## License

The original README indicated MIT; no license file was provided in the repository.
