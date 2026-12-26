import platform
import sys

import mlx.core as mx
import torch

print("===== PYTHON =====")
print(sys.version)

print("===== PLATFORM =====")
print(platform.machine())

print("===== MLX =====")
print("MLX available:", mx.default_device())

print("===== PYTORCH =====")
print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")

    x = torch.randn(3, 3, device=device)
    y = x @ x

    print("MPS test:")
    print(y)

print("===== ENVIRONMENT CHECK COMPLETE =====")