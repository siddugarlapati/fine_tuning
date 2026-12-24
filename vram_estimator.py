"""Analytical memory-accounting example; does not measure peak GPU VRAM."""
import argparse

BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}
MIB = 1024**2

def estimate(base_params, *, trainable_base_params=0, adapter_params=0,
             base_dtype="fp16", train_dtype="fp16", state_dtype="fp32",
             optimizer="adam"):
    """Resident tensor estimates in MiB, excluding activations and overhead."""
    for name, value in (("base_params", base_params),
                        ("trainable_base_params", trainable_base_params),
                        ("adapter_params", adapter_params)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if base_params == 0 or trainable_base_params > base_params:
        raise ValueError("require positive base_params and trainable_base_params <= base_params")
    if base_dtype not in BYTES or train_dtype not in ("fp32", "fp16", "bf16") or state_dtype not in ("fp32", "fp16", "bf16"):
        raise ValueError("unsupported dtype")
    if trainable_base_params and base_dtype in ("int8", "int4"):
        raise ValueError("quantized base is assumed frozen in this estimator")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be adam or sgd (no momentum)")
    trainable = trainable_base_params + adapter_params
    weights = base_params * BYTES[base_dtype] / MIB
    adapters = adapter_params * BYTES[train_dtype] / MIB
    grads = trainable * BYTES[train_dtype] / MIB
    states = trainable * BYTES[state_dtype] * (2 if optimizer == "adam" else 0) / MIB
    return dict(base_MiB=weights, adapter_MiB=adapters, gradient_MiB=grads,
                optimizer_MiB=states, total_MiB=weights + adapters + grads + states)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-params", type=int, required=True)
    parser.add_argument("--trainable-base-params", type=int, default=0)
    parser.add_argument("--adapter-params", type=int, default=0)
    parser.add_argument("--base-dtype", choices=tuple(BYTES), default="fp16")
    parser.add_argument("--train-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--state-dtype", choices=("fp16", "bf16", "fp32"), default="fp32")
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    try:
        result = estimate(**vars(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
    for name, value in result.items():
        print(f"{name}: {value:,.2f}")
    print("Tensor estimate only; excludes activations, master weights, quantization metadata and runtime overhead.")

if __name__ == "__main__":
    main()
