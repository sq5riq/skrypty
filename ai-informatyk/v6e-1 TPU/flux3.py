import gc
import time
from pathlib import Path
from typing import Callable

import torch
import torch_tpu
import torch.nn.functional as F
from tqdm.auto import tqdm
from diffusers import ModularPipeline, ComponentsManager
from diffusers.modular_pipelines import (
    InputParam, LoopSequentialPipelineBlocks, ModularPipelineBlocks
)
from transformers import PreTrainedModel
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()

# 1. Czyszczenie pamięci po ewentualnym poprzednim uruchomieniu w tej samej sesji Colab
for var_name in ["pipe", "base_pipe", "manager", "result", "image"]:
    if var_name in globals():
        del globals()[var_name]
gc.collect()
if hasattr(torch, "tpu") and hasattr(torch.tpu, "empty_cache"):
    torch.tpu.empty_cache()

# 2. Bezpieczny workaround dla nieciągłych tensorów TPU w VAE GroupNorm (chroniony przed ponownym nadpisaniem)
if not getattr(F.group_norm, "_is_tpu_patched", False):
    _original_group_norm = F.group_norm

    def group_norm_tpu(input, num_groups, weight=None, bias=None, eps=1e-5):
        if input.device.type == "tpu":
            input = input.contiguous()
        return _original_group_norm(input, num_groups, weight, bias, eps)

    group_norm_tpu._is_tpu_patched = True
    F.group_norm = group_norm_tpu

# 3. Wyłączenie opcjonalnych kerneli Triton/Liger (chronione przed rekurencją)
if not getattr(PreTrainedModel.from_pretrained, "_is_no_kernel_patched", False):
    _original_from_pretrained = PreTrainedModel.from_pretrained.__func__

    def from_pretrained_no_kernels(cls, *args, **kwargs):
        kwargs["use_kernels"] = False
        return _original_from_pretrained(cls, *args, **kwargs)

    from_pretrained_no_kernels._is_no_kernel_patched = True
    PreTrainedModel.from_pretrained = classmethod(from_pretrained_no_kernels)

# --- KONFIGURACJA ---
MODEL_ID = "black-forest-labs/flux-3-image-klein"
PROMPT = (
    "Realistic macro photograph of a hermit crab using a soda can as its shell, "
    "partially emerging from the can, captured with sharp detail and natural colors, "
    "on a sunlit beach with soft shadows and a shallow depth of field, with blurred "
    "ocean waves in the background. The can has the text `BFL Diffusers` on it and "
    "it has a color gradient that start with #FF5733 at the top and transitions "
    "to #33FF57 at the bottom."
)
WIDTH, HEIGHT = 1024, 1024
STEPS = 20
SEED = 42
OUTPUT = "flux3_output1024.png"
DEVICE = "tpu"
DTYPE = torch.bfloat16

# Weryfikacja dostępności TPU
try:
    test = torch.ones((2, 2), device=DEVICE)
    (test @ test).cpu()
    del test
except Exception as exc:
    raise RuntimeError("TPU niedostępne; sprawdź środowisko wykonawcze Colab TPU.") from exc

# Blok callbacku po każdym kroku odszumiania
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

print("\nFLUX.3 IMAGE KLEIN (Colab TPU Fixed)")
print(f"PyTorch: {torch.__version__} | Device: {DEVICE} | Seed: {SEED}")
print(f"Model: {MODEL_ID}\nResolution: {WIDTH}x{HEIGHT} | Steps: {STEPS}")

# TPU v5e-1 ma 16 GB HBM, co w pełni wystarcza dla FLUX.3 Klein (bez 9B upsamplera)
# Unikamy eksperymentalnego auto_cpu_offload, który zawiesza drugie uruchomienie
manager = ComponentsManager()

print("\nŁadowanie FLUX.3 bez prompt upsamplera...")
start_load = time.time()
base_pipe = ModularPipeline.from_pretrained(MODEL_ID, components_manager=manager)
blocks = base_pipe.blocks

if "prompt_upsampler" in blocks.sub_blocks:
    blocks.sub_blocks.pop("prompt_upsampler")
    print("9B prompt upsampler usunięty z pipeline'u.")

callback_count = 0
for loop in walk_denoise_loops(blocks):
    loop.sub_blocks["callback"] = CallbackOnStepEnd()
    callback_count += 1
if callback_count == 0:
    raise RuntimeError("Nie znaleziono pętli odszumiania; callback nie został zainstalowany.")

pipe = blocks.init_pipeline(MODEL_ID, components_manager=manager)
pipe.load_components(dtype={"vae": torch.float32, "default": DTYPE})
pipe.to(DEVICE)

print(f"Model załadowany w {time.time() - start_load:.1f} s")
print("\nGenerowanie obrazu (pierwszy krok kompiluje graf XLA, może potrwać ~30-60s)...")

start = time.time()
generator = torch.Generator(device="cpu").manual_seed(SEED)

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
output_path = Path(OUTPUT).resolve()
image.save(output_path)
print(f"\nZapisano: {output_path}")
print(f"Czas generowania: {time.time() - start:.1f} s")

# Zwolnienie zasobów po zakończeniu
del pipe, base_pipe, manager
gc.collect()
if hasattr(torch, "tpu") and hasattr(torch.tpu, "empty_cache"):
    torch.tpu.empty_cache()

