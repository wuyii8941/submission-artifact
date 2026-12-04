"""Regression tests for all/any dtype selection from an output contract."""

import random
import unittest

import torch

from torchfuzz.operators.reduction import AllOperator, AnyOperator
from torchfuzz.operators.registry import list_operators
from torchfuzz.tensor_fuzzer import TensorSpec


class AllAnyDtypeContractTest(unittest.TestCase):
    def setUp(self):
        self.random_state = random.getstate()

    def tearDown(self):
        random.setstate(self.random_state)

    def test_bool_output_never_uses_uint8_input(self):
        output_spec = TensorSpec((), (), torch.bool)
        registry = list_operators()

        for name, operator_type in (
            ("torch.all", AllOperator),
            ("torch.any", AnyOperator),
        ):
            with self.subTest(operator=name):
                random.seed(5)
                operator = registry[name]
                self.assertIsInstance(operator, operator_type)
                input_spec = operator.fuzz_inputs_specs(output_spec)[0]
                self.assertNotEqual(input_spec.dtype, torch.uint8)

                source = operator.codegen("result", ["value"], output_spec)
                value = torch.tensor([0, 1], dtype=input_spec.dtype)
                namespace = {"torch": torch, "value": value}
                exec(source, namespace)
                self.assertEqual(namespace["result"].dtype, torch.bool)

    def test_uint8_output_uses_uint8_input(self):
        output_spec = TensorSpec((), (), torch.uint8)
        registry = list_operators()

        for name, operator_type in (
            ("torch.all", AllOperator),
            ("torch.any", AnyOperator),
        ):
            with self.subTest(operator=name):
                operator = registry[name]
                self.assertIsInstance(operator, operator_type)
                self.assertTrue(operator.can_produce(output_spec))
                input_spec = operator.fuzz_inputs_specs(output_spec)[0]
                self.assertEqual(input_spec.dtype, torch.uint8)

                source = operator.codegen("result", ["value"], output_spec)
                value = torch.tensor([0, 1], dtype=input_spec.dtype)
                namespace = {"torch": torch, "value": value}
                exec(source, namespace)
                self.assertEqual(namespace["result"].dtype, torch.uint8)


if __name__ == "__main__":
    unittest.main()
