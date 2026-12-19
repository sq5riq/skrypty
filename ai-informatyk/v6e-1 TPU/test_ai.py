# UNIWERSALNY TEST CPU / GPU / TPU
# Google Colab, Linux, Windows, macOS
#
# Google TPU:
# pip install torch_tpu
#
# Podstawowe wymagania:
# pip install torch

import os
import sys
import time
import platform
import importlib.util

import torch

print("=" * 65)
print("       UNIVERSAL AI HARDWARE TEST")
print("=" * 65)

# --------------------------------------------------
# SYSTEM
# --------------------------------------------------

print("\nSYSTEM")
print("-" * 65)

print("OS:", platform.platform())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CPU:", platform.processor() or platform.machine())
print("CPU threads:", os.cpu_count())

try:
    import psutil
    ram = psutil.virtual_memory()
    print(f"RAM total: {ram.total / 1024**3:.2f} GiB")
    print(f"RAM available: {ram.available / 1024**3:.2f} GiB")
except ImportError:
    print("RAM: install psutil for details")

# --------------------------------------------------
# DEVICE DETECTION
# --------------------------------------------------

devices = [("CPU", torch.device("cpu"))]

print("\nACCELERATORS")
print("-" * 65)

# NVIDIA CUDA

if torch.cuda.is_available():

    print("CUDA:", torch.version.cuda)

    for i in range(torch.cuda.device_count()):

        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)

        print(f"\nGPU {i}: {name}")
        print(f"VRAM: {props.total_memory / 1024**3:.2f} GiB")

        devices.append((
            f"CUDA {i}",
            torch.device(f"cuda:{i}")
        ))

# Apple MPS

if hasattr(torch.backends, "mps"):

    if torch.backends.mps.is_available():

        print("\nApple MPS available")

        devices.append((
            "Apple MPS",
            torch.device("mps")
        ))

# Google TPU

if importlib.util.find_spec("torch_tpu") is not None:

    try:
        import torch_tpu

        tpu = torch.device("tpu")

        test = torch.ones((2, 2), device=tpu)
        result = test @ test
        result.cpu()

        print("\nGoogle TPU detected")
        print("TorchTPU available")

        devices.append(("Google TPU", tpu))

    except Exception as e:

        print("\nTPU unavailable:", e)

else:
    print("\nTorchTPU not installed")

# --------------------------------------------------
# BENCHMARK
# --------------------------------------------------

print("\nBENCHMARK")
print("-" * 65)

SIZES = [1024, 2048, 4096]
DTYPES = [
    ("FP32", torch.float32),
    ("BF16", torch.bfloat16)
]

results = []

def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "tpu":
        # Synchronize by transferring a result to CPU.
        pass

    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(name, device, size, dtype):

    try:

        a = torch.randn(
            size, size,
            device=device,
            dtype=dtype
        )

        b = torch.randn(
            size, size,
            device=device,
            dtype=dtype
        )

        # Warm-up, including compilation on TPU.
        for _ in range(2):
            c = a @ b
            if device.type == "tpu":
                c.cpu()
            else:
                synchronize(device)

        start = time.perf_counter()

        repetitions = 5

        for _ in range(repetitions):
            c = a @ b

            if device.type == "tpu":
                c.cpu()
            else:
                synchronize(device)

        elapsed = time.perf_counter() - start

        average = elapsed / repetitions

        # Matrix multiplication: approximately 2*N^3 operations.
        flops = 2 * size**3

        tflops = flops / average / 1e12

        print(
            f"{name:12} "
            f"{size:5} "
            f"{str(dtype).replace('torch.', ''):8} "
            f"{average:9.4f}s "
            f"{tflops:9.3f} TFLOPS"
        )

        results.append((
            name,
            size,
            str(dtype),
            average,
            tflops
        ))

        del a, b, c

    except Exception as e:

        print(
            f"{name:12} "
            f"{size:5} "
            f"{str(dtype):12} ERROR: {e}"
        )


print(
    f"{'DEVICE':12} "
    f"{'SIZE':5} "
    f"{'DTYPE':8} "
    f"{'TIME':10} "
    f"{'PERFORMANCE'}"
)

print("-" * 65)

for name, device in devices:
    for size in SIZES:
        for dtype_name, dtype in DTYPES:
            # Pomiń powolną emulację BF16 na CPU
            if device.type == "cpu" and dtype == torch.bfloat16:
                continue

            benchmark(
                name,
                device,
                size,
                dtype
            )

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("RESULTS")
print("=" * 65)

for name, size, dtype, elapsed, tflops in results:

    print(
        f"{name:12} "
        f"{size:5} "
        f"{dtype:15} "
        f"{tflops:.3f} TFLOPS"
    )

print("\nTEST COMPLETED")
