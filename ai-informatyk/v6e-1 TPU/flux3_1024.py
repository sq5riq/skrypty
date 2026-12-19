import gc
import random
import time
from pathlib import Path
from typing import Callable

import torch
import torch_tpu
import torch.nn.functional as F

# Experimental workaround for non-contiguous TPU tensors in VAE GroupNorm.
if not getattr(F.group_norm, "_is_tpu_patched", False):
    _original_group_norm = F.group_norm

    def group_norm_tpu(input, num_groups, weight=None, bias=None, eps=1e-5):
        if input.device.type == "tpu":
            input = input.contiguous()
        return _original_group_norm(input, num_groups, weight, bias, eps)

    group_norm_tpu._is_tpu_patched = True
    F.group_norm = group_norm_tpu

from tqdm.auto import tqdm
from diffusers import ModularPipeline, ComponentsManager
from diffusers.modular_pipelines import (
    InputParam, LoopSequentialPipelineBlocks, ModularPipelineBlocks
)
from transformers import PreTrainedModel
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()

# Disable optional Triton/Liger kernels.
if not getattr(PreTrainedModel.from_pretrained, "_is_no_kernel_patched", False):
    _original_from_pretrained = PreTrainedModel.from_pretrained.__func__

    def from_pretrained_no_kernels(cls, *args, **kwargs):
        kwargs["use_kernels"] = False
        return _original_from_pretrained(cls, *args, **kwargs)

    from_pretrained_no_kernels._is_no_kernel_patched = True
    PreTrainedModel.from_pretrained = classmethod(from_pretrained_no_kernels)

# --- KONFIGURACJA ---
MODEL_ID = "black-forest-labs/flux-3-image-klein"

DEFAULT_PROMPT = (
    "Realistic macro photograph of a hermit crab using a soda can as its shell, "
    "partially emerging from the can, captured with sharp detail and natural colors, "
    "on a sunlit beach with soft shadows and a shallow depth of field, with blurred "
    "ocean waves in the background. The can has the text `BFL Diffusers` on it and "
    "it has a color gradient that start with #FF5733 at the top and transitions "
    "to #33FF57 at the bottom."
)
WIDTH, HEIGHT = 1024, 1024
STEPS = 20
DEVICE = "tpu"
DTYPE = torch.bfloat16

try:
    test = torch.ones((2, 2), device=DEVICE)
    (test @ test).cpu()
    del test
except Exception as exc:
    raise RuntimeError("TPU unavailable; check torch_tpu and Colab TPU runtime") from exc

# Callback block runs after each real denoising step.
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

print("\nFLUX.3 IMAGE KLEIN (1024x1024 | Interactive Loop)")
print("PyTorch:", torch.__version__, "| Device:", DEVICE)
print("Accelerator: Google TPU (TorchTPU)")
print(f"Model: {MODEL_ID}\nResolution: {WIDTH}x{HEIGHT} | Steps: {STEPS}")

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device=DEVICE)

print("\nLoading FLUX.3 without prompt upsampler...")
start_load = time.time()
base_pipe = ModularPipeline.from_pretrained(MODEL_ID, components_manager=manager)
blocks = base_pipe.blocks

if "prompt_upsampler" not in blocks.sub_blocks:
    raise RuntimeError("Expected prompt_upsampler block not found; stopping safely.")
blocks.sub_blocks.pop("prompt_upsampler")
print("9B prompt upsampler removed from pipeline.")

callback_count = 0
for loop in walk_denoise_loops(blocks):
    loop.sub_blocks["callback"] = CallbackOnStepEnd()
    callback_count += 1
if callback_count == 0:
    raise RuntimeError("Denoising loop not found; progress callback not installed.")

pipe = blocks.init_pipeline(MODEL_ID, components_manager=manager)
pipe.load_components(dtype={"vae": torch.bfloat16, "default": DTYPE})
print(f"Model components indexed in {time.time() - start_load:.1f} seconds")

print("\nUWAGA: Przy 1. obrazie krok 0% kompiluje graf XLA (ok. 2-3 minuty).")
print("Kolejne obrazy w tej pętli wygenerują się już bez ponownej kompilacji.")

image_index = 1
while True:
    print("\n" + "=" * 60)
    user_input = input(
        f"[{image_index}] Wpisz prompt (Enter = domyślny, 'q' = zakończ): "
    ).strip()

    if user_input.lower() in {"q", "quit", "exit"}:
        break

    prompt = user_input if user_input else DEFAULT_PROMPT
    seed = random.SystemRandom().randint(0, 2**32 - 1)
    output_file = f"flux3_{WIDTH}x{HEIGHT}_{image_index:03d}_seed{seed}.png"

    print(f"\nObraz #{image_index} | SEED: {seed}")
    print(f"Prompt: {prompt}\n")

    start = time.time()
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
                prompt=prompt,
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
    print(f"Czas generowania: {time.time() - start:.1f} s")

    del result, image
    gc.collect()
    image_index += 1

print("\nZamykanie i czyszczenie pamięci TPU...")
del pipe, base_pipe, manager
gc.collect()
if hasattr(torch, "tpu") and hasattr(torch.tpu, "empty_cache"):
    torch.tpu.empty_cache()
print("Zakończono.")
