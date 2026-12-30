import sys
import os
import json
import struct
import glob
from collections import defaultdict

def read_single_header(filepath, stats_bytes, stats_params, stats_tensors):
    with open(filepath, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_size).decode("utf-8"))

    # Sprawdzamy, czy w pliku są wagi 4-bitowe spakowane w U8
    has_nvfp4 = any(
        info.get("dtype") == "U8" and ("weight" in name or "qweight" in name)
        for name, info in header.items()
        if name != "__metadata__"
    )

    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = info["shape"]
        offsets = info["data_offsets"]

        byte_size = offsets[1] - offsets[0]
        num_elements = 1
        for dim in shape:
            num_elements *= dim

        if dtype == "U8" and ("weight" in name or "qweight" in name):
            label = "NVFP4 (wagi)"
            real_params = num_elements * 2
        elif "weight_scale" in name or "input_scale" in name:
            prefix = "NVFP4" if has_nvfp4 else "FP8"
            label = f"{prefix} (skala {dtype})"
            real_params = 0
        else:
            label = dtype
            real_params = num_elements

        stats_bytes[label] += byte_size
        stats_params[label] += real_params
        stats_tensors[label] += 1

def analyze_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.safetensors"))))
        elif "*" in p:
            files.extend(sorted(glob.glob(p)))
        elif os.path.isfile(p):
            files.append(p)

    files = list(dict.fromkeys(files))
    if not files:
        print("Nie znaleziono żadnych plików .safetensors!")
        return

    stats_bytes = defaultdict(int)
    stats_params = defaultdict(int)
    stats_tensors = defaultdict(int)

    for f in files:
        read_single_header(f, stats_bytes, stats_params, stats_tensors)

    total_bytes = sum(stats_bytes.values())
    total_params = sum(stats_params.values())

    print(f"Przeanalizowano plików: {len(files)}")
    for f in files:
        print(f" - {os.path.basename(f)}")
    print(f"\nŁączny rozmiar danych: {total_bytes / (1024**3):.2f} GB | Prawdziwe parametry: {total_params / 1e9:.2f} B\n")
    print(f"{'Typ / Rola':<22} | {'Tensory':<8} | {'Parametry (%)':<14} | {'Rozmiar (GB)':<13} | {'Rozmiar (%)'}")
    print("-" * 78)

    for label in sorted(stats_bytes, key=stats_bytes.get, reverse=True):
        b = stats_bytes[label]
        p = stats_params[label]
        t = stats_tensors[label]
        p_pct = (p / total_params * 100) if total_params > 0 else 0
        print(f"{label:<22} | {t:<8} | {p_pct:>12.2f}% | {b/(1024**3):>11.2f} GB | {b/total_bytes*100:>9.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Użycie: python info.py plik.safetensors [plik2.safetensors ...]")
    else:
        analyze_files(sys.argv[1:])
