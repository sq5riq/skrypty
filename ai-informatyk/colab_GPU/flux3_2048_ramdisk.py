import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Callable

import torch
from tqdm.auto import tqdm
from diffusers import ModularPipeline, ComponentsManager
from diffusers.modular_pipelines import (
    InputParam, LoopSequentialPipelineBlocks, ModularPipelineBlocks
)
from transformers import PreTrainedModel
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()

# ================= KONFIGURACJA DOMYŚLNA =================
DEFAULT_MODEL_SOURCE = "black-forest-labs/flux-3-image-klein"
DEFAULT_RAMDISK_DIR = "/mnt/ramdisk" if os.name != "nt" else r"R:\\"

PROMPT = (
    "Realistic macro photograph of a hermit crab using a soda can as its shell, "
    "partially emerging from the can, captured with sharp detail and natural colors, "
    "on a sunlit beach with soft shadows and a shallow depth of field, with blurred "
    "ocean waves in the background. The can has the text `BFL Diffusers` on it and "
    "it has a color gradient that start with #FF5733 at the top and transitions "
    "to #33FF57 at the bottom."
)
WIDTH, HEIGHT = 2048, 2048
STEPS = 16
# ========================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Uniwersalny generator FLUX.3")
    parser.add_argument("--int8", "-INT8", action="store_true",
                        help="Włącza kwantyzację INT8 (oszczędza ok. 50% VRAM i RAM)")
    parser.add_argument("--cpu", "-cpu", action="store_true",
                        help="Wymusza CPU offload (pożycza pamięć RAM, gdy brakuje VRAM)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_SOURCE,
                        help="Ścieżka lokalna do modelu lub repozytorium Hugging Face")
    parser.add_argument("--ramdisk", type=str, default=DEFAULT_RAMDISK_DIR,
                        help="Ścieżka do RAMDisku (ustaw 'none', aby wyłączyć kopiowanie)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Opcjonalny stały SEED (domyślnie losowy)")
    return parser.parse_args()

def stage_model_to_ramdisk(model_source: str, ramdisk_dir: str) -> str:
    """Kopiuje model do RAMDisku tylko wtedy, gdy jeszcze go tam nie ma."""
    if not ramdisk_dir or ramdisk_dir.lower() == "none":
        return model_source

    ram_path = Path(ramdisk_dir).resolve()
    source_path = Path(model_source)

    # Przypadek 1: Model znajduje się lokalnie na dysku
    if source_path.exists() and source_path.is_dir():
        resolved_source = source_path.resolve()

        # Sprawdzamy, czy model już leży na RAMDisku (ta sama ścieżka, podfolder lub ta sama litera dysku w Windows)
        already_in_ram = (
            resolved_source == ram_path
            or resolved_source.is_relative_to(ram_path)
            or (os.name == "nt" and resolved_source.drive.upper() == ram_path.drive.upper() != "")
        )
        if already_in_ram:
            print(f"[RAMDisk] Model znajduje się już w pamięci RAM ({resolved_source}). Pomijam kopiowanie.")
            return str(resolved_source)

        target_path = ram_path / source_path.name
        if not target_path.exists():
            print(f"[RAMDisk] Kopiowanie modelu z {resolved_source} do {target_path} (ochrona SSD)...")
            t0 = time.time()
            shutil.copytree(resolved_source, target_path, dirs_exist_ok=True)
            print(f"[RAMDisk] Skopiowano w {time.time() - t0:.1f} s.")
        else:
            print(f"[RAMDisk] Model już znajduje się w pamięci: {target_path}")
        return str(target_path)

    # Przypadek 2: Model pobierany z Hugging Face -> kierujemy cache HF na RAMDisk
    os.environ["HF_HOME"] = str(ram_path / "hf_cache")
    print(f"[RAMDisk] Cache Hugging Face przekierowany do RAMDisku: {os.environ['HF_HOME']}")
    return model_source

# Wyłączenie opcjonalnych kerneli Triton/Liger
_original_from_pretrained = PreTrainedModel.from_pretrained.__func__

def from_pretrained_no_kernels(cls, *args, **kwargs):
    kwargs["use_kernels"] = False
    return _original_from_pretrained(cls, *args, **kwargs)

PreTrainedModel.from_pretrained = classmethod(from_pretrained_no_kernels)

class CallbackOnStepEnd(ModularPipelineBlocks):
    @property
    def inputs(self):
        return [
            InputParam("callback_on_step_end", type_hint=Callable,
                       description="Called after each denoising step"),
            InputParam("latents", required=True),
        ]

    def __call__(self, components, block_state, i, t):
        callback = block_state.callback_on_step_end
        if callback is not None:
            outputs = callback(components, i, t, {"latents": block_state.latents})
            block_state.latents = outputs.get("latents", block_state.latents)
        return components, block_state

def walk_denoise_loops(block):
    if isinstance(block, LoopSequentialPipelineBlocks) and "denoiser" in block.sub_blocks:
        yield block
    for sub in getattr(block, "sub_blocks", {}).values():
        yield from walk_denoise_loops(sub)

def apply_int8_quantization(pipe):
    """Kwantyzuje ciężkie komponenty (transformer i text encoder) do INT8 za pomocą torchao."""
    try:
        from torchao.quantization import int8_weight_only, quantize_
    except ImportError:
        raise RuntimeError("Tryb --int8 wymaga biblioteki torchao. Zainstaluj ją: pip install torchao")

    print("[INT8] Kwantyzacja wag modelu do INT8 (oszczędność VRAM/RAM)...")
    for name in ["transformer", "text_encoder", "text_encoder_2"]:
        comp = getattr(pipe, name, None)
        if comp is not None and isinstance(comp, torch.nn.Module):
            quantize_(comp, int8_weight_only())
            print(f"  -> Skwantyzowano: {name}")

def main():
    args = parse_args()
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "big")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    mode_tag = "INT8" if args.int8 else "BF16"
    offload_tag = "CPUoffload" if args.cpu else "GPU"
    output_file = f"flux3_{mode_tag}_{offload_tag}_{WIDTH}x{HEIGHT}_{seed}.png"

    print("\n=== FLUX.3 IMAGE KLEIN (UNIVERSAL) ===")
    print(f"PyTorch: {torch.__version__} | Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB VRAM)")
    print(f"Tryb: {mode_tag} | CPU Offload: {'TAK' if args.cpu else 'NIE'}")
    print(f"Rozdzielczość: {WIDTH}x{HEIGHT} | Kroki: {STEPS} | SEED: {seed}")

    # 1. Przygotowanie modelu w RAMDisku
    active_model_path = stage_model_to_ramdisk(args.model, args.ramdisk)

    # 2. Konfiguracja menedżera pamięci
    manager = ComponentsManager()
    if device == "cuda" and args.cpu:
        manager.enable_auto_cpu_offload(device="cuda")
        print("[Pamięć] Włączono auto CPU offload (pożyczanie RAM przy mniejszym VRAM).")

    # 3. Ładowanie architektury i usuwanie prompt_upsampler
    print("\nŁadowanie FLUX.3 bez prompt_upsampler...")
    start_load = time.time()
    base_pipe = ModularPipeline.from_pretrained(active_model_path, components_manager=manager)
    blocks = base_pipe.blocks

    if "prompt_upsampler" in blocks.sub_blocks:
        blocks.sub_blocks.pop("prompt_upsampler")
        print(" -> Usunięto 9B prompt_upsampler z potoku.")

    callback_count = 0
    for loop in walk_denoise_loops(blocks):
        loop.sub_blocks["callback"] = CallbackOnStepEnd()
        callback_count += 1
    if callback_count == 0:
        raise RuntimeError("Nie znaleziono pętli odszumiania.")

    pipe = blocks.init_pipeline(active_model_path, components_manager=manager)
    pipe.load_components(dtype={"vae": torch.float32, "default": dtype})

    # 4. Opcjonalna kwantyzacja INT8
    if args.int8:
        apply_int8_quantization(pipe)

    # 5. Jeśli nie używamy offloadu na GPU, przenosimy cały model do VRAM
    if device == "cuda" and not args.cpu:
        pipe.to("cuda")

    # 6. Tiling VAE dla bezpiecznego dekodowania 2048x2048
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    print(f"Model gotowy w {time.time() - start_load:.1f} s.")

    # 7. Generowanie obrazu
    print("\nGenerowanie obrazu...")
    start_gen = time.time()
    generator = torch.Generator(device="cpu").manual_seed(seed)

    with tqdm(total=STEPS, desc="Generating", unit="it", dynamic_ncols=True,
              smoothing=0.1, mininterval=0.1) as progress:

        def progress_callback(pipeline, step_index, timestep, callback_kwargs):
            completed = min(step_index + 1, STEPS)
            delta = completed - progress.n
            if delta > 0:
                progress.update(delta)
            return callback_kwargs

        with torch.inference_mode():
            result = pipe(
                prompt=PROMPT,
                width=WIDTH,
                height=HEIGHT,
                num_inference_steps=STEPS,
                generator=generator,
                callback_on_step_end=progress_callback,
                output="images",
            )

    image = result[0]
    output_path = Path(output_file).resolve()
    image.save(output_path)

    print(f"\nZapisano: {output_path}")
    print(f"Czas generowania: {time.time() - start_gen:.1f} s")
    if device == "cuda":
        print(f"Szczytowe zużycie VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

if __name__ == "__main__":
    main()
