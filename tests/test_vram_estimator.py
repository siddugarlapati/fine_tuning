import unittest
from vram_estimator import estimate, MIB

class EstimatorTests(unittest.TestCase):
    def test_full_finetune_counts_fp32_adam_states(self):
        result = estimate(MIB, trainable_base_params=MIB)
        self.assertEqual(result, dict(base_MiB=2, adapter_MiB=0, gradient_MiB=2, optimizer_MiB=8, total_MiB=12))

    def test_frozen_int4_base_counts_adapters(self):
        result = estimate(10*MIB, base_dtype="int4", adapter_params=MIB)
        self.assertEqual(result, dict(base_MiB=5, adapter_MiB=2, gradient_MiB=2, optimizer_MiB=8, total_MiB=17))

    def test_sgd_without_momentum(self):
        self.assertEqual(estimate(MIB, adapter_params=MIB, optimizer="sgd")["total_MiB"], 6)

    def test_partial_training(self):
        self.assertEqual(estimate(2*MIB, trainable_base_params=MIB)["total_MiB"], 14)

    def test_invalid_inputs(self):
        for kwargs in ({"base_params": 0}, {"base_params": 1.5}, {"base_params": True},
                       {"base_params": 10, "trainable_base_params": 11},
                       {"base_params": 10, "adapter_params": -1},
                       {"base_params": 10, "base_dtype": "int4", "trainable_base_params": 1},
                       {"base_params": 10, "base_dtype": "invalid"},
                       {"base_params": 10, "optimizer": "unknown"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimate(**kwargs)

if __name__ == "__main__":
    unittest.main()
