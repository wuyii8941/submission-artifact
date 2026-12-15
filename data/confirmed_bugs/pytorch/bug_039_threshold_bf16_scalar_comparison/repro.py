"""Affected build: 2.13.0.dev20260521+cu126; CUDA bf16 on sm_86.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import torch
import torch.nn.functional as F

x = torch.tensor([0.10009765625], dtype=torch.bfloat16, device='cuda')
# 0.10009765625 is the bf16 representation of 0.1

eager = F.threshold(x, 0.1, 0.0)
print(f"eager:    {eager}")    # tensor([0.], device='cuda:0', dtype=torch.bfloat16)  ← correct

torch._dynamo.reset()
compiled = torch.compile(F.threshold)(x, 0.1, 0.0)
print(f"compiled: {compiled}")  # tensor([0.1001], device='cuda:0', dtype=torch.bfloat16)  ← WRONG
