# -*- coding: utf-8 -*-
"""
FLUX.3 Image Klein: uniwersalny generator obrazów (Windows, Linux, Google Colab).

Tryby wag:
  (bez flagi)            BF16, pełna precyzja
  -INT8                  kwantyzacja do 8 bitów przy starcie (torchao)
  -FP8                   gotowy wariant fp8r od Black Forest Labs
  -NVFP4                 gotowy wariant nvfp4 (natywnie tylko na kartach Blackwell)
  -NVFP4_DEQUANT_BF16    EKSPERYMENT: nvfp4 rozpakowany jeden raz do BF16
  -NVFP4_DEQUANT_FP32    EKSPERYMENT: nvfp4 rozpakowany jeden raz do FP32

Sprawdzenie komputera bez generowania obrazu:  --self-test
"""

import argparse
import ctypes
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path, PurePath, PureWindowsPath
from types import SimpleNamespace

try:
    import torch
except ImportError:  # --self-test ma o tym powiedzieć, zamiast się wywrócić
    torch = None


# ================= KONFIGURACJA DOMYŚLNA =================

DEFAULT_MODEL_SOURCE = "black-forest-labs/flux-3-image-klein"

DEFAULT_RAMDISK_DIR = (
    "/mnt/ramdisk" if os.name != "nt" else "R:\\"
)

PROMPT = (
    "Realistic macro photograph of a hermit crab using a soda can as its shell, "
    "partially emerging from the can, captured with sharp detail and natural colors, "
    "on a sunlit beach with soft shadows and a shallow depth of field, with blurred "
    "ocean waves in the background. The can has the text `BFL Diffusers` on it and "
    "it has a color gradient that start with #FF5733 at the top and transitions "
    "to #33FF57 at the bottom."
)

# Tej linii szuka polecenie PowerShell z instrukcji dla Windows, więc zostaje bez zmian.
WIDTH, HEIGHT = 1024, 1024
STEPS = 16

# ========================================================

GIB = 1024 ** 3

MIN_PYTHON = (3, 11)
MIN_VERSIONS = {
    "torch": (2, 6),
    "diffusers": (0, 42),      # pierwsze wydanie z FLUX.3
    "transformers": (5, 2),    # pierwsze wydanie z klasą Qwen3_5, której wymaga FLUX.3 w diffusers
    "accelerate": (1, 1),
    "safetensors": (0, 8),
}
# Od 0.16, bo w 0.15 nowy format INT8 niszczy małe wagi BF16 (błąd do 100%).
MIN_TORCHAO = (0, 16)
# FlashInfer (natywne NVFP4) odmawia pracy, gdy jego dwa pakiety mają różne wersje.
FLASHINFER_INSTALL = "pip install flashinfer-python==0.6.13 flashinfer-cubin==0.6.13"

# Ograniczenia modelu podane przez Black Forest Labs.
MIN_SIDE, MAX_SIDE, SIDE_STEP = 64, 4096, 16

# Zapas VRAM na fragmentację i bufory robocze bibliotek NVIDIA oraz zapas RAM na sam program.
VRAM_RESERVE = int(0.8 * GIB)
RAM_RESERVE = 2 * GIB

# Pamięć na obliczenia transformera, w MiB na jeden token (token = 16x16 pikseli).
# Liczby pochodzą z symulacji modelu w pełnym rozmiarze
# Pierwsza wersja programu na L4 zużyła 20,97 GB (raport L4), a symulacja daje 20,96 GB.
MIB_PER_TOKEN = {"bf16": 0.15, "native_fp8": 0.20, "fp32": 0.30}

# Dodatkowy bufor na rozpakowanie największej warstwy w locie.
UNPACK_BUFFER = {"INT8": 0.15, "FP8": 0.75, "NVFP4": 1.05}

# Dekoder VAE (FP32) na jeden kafelek 1024x1024, razem z buforami splotów. Policzone z pomiaru
# na A100: pierwsza wersja programu zużyła 22,80 GB, z czego 18,91 GB to same wagi.
VAE_TILE_BYTES = int(3.9 * GIB)

# Przybliżone rozmiary wag w GiB po usunięciu gałęzi nieużywanych w trybie tekst -> obraz.
# Używa ich tylko tabela w --self-test. Podczas generowania program liczy prawdziwe rozmiary.
MODEL_GIB = {
    "transformer": {"BF16": 9.09, "INT8": 4.55, "FP8": 5.17, "NVFP4": 4.5, "FP32": 18.18},
    "text_encoder": {"BF16": 7.49, "INT8": 4.11},
    "vae": 0.31,
}

# Ile pobiera się z Hugging Face w każdym wariancie (wagi, enkoder tekstu, VAE).
DOWNLOAD_GIB = {"": 19.0, "fp8r": 14.5, "nvfp4": 13.6}


class UserError(RuntimeError):
    """Problem, który użytkownik może naprawić sam: pokazujemy sam komunikat, bez śladu stosu."""


# ========================================================
# TRYBY WAG
# ========================================================

@dataclass(frozen=True)
class Mode:
    tag: str
    variant: str = ""     # podkatalog variants/ z gotowymi wagami, "" = zwykłe wagi BF16
    kind: str = ""        # format, którego oczekujemy w pliku wariantu
    unpack_to: str = ""   # "bf16" albo "fp32" = jednorazowa dekwantyzacja po wczytaniu


MODES = {
    mode.tag: mode for mode in (
        Mode("BF16"),
        Mode("FP32"),
        Mode("INT8"),
        Mode("FP8", variant="fp8r", kind="FP8R"),
        Mode("NVFP4", variant="nvfp4", kind="NVFP4"),
        Mode("NVFP4_DEQUANT_BF16", variant="nvfp4", kind="NVFP4", unpack_to="bf16"),
        Mode("NVFP4_DEQUANT_FP32", variant="nvfp4", kind="NVFP4", unpack_to="fp32"),
    )
}


def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="Uniwersalny generator FLUX.3"
    )

    weights = parser.add_argument_group("format wag")
    weights.add_argument(
        "--int8", "-INT8",
        action="store_true",
        help="Kwantyzacja INT8 przy starcie (transformer i enkoder tekstu o połowę mniejsze)"
    )
    weights.add_argument(
        "--fp8", "-FP8",
        action="store_true",
        help="Gotowy wariant FP8 (variants/fp8r). Natywnie na Ada, Hopper i Blackwell, "
             "na starszych kartach z dekwantyzacją do BF16/FP16"
    )
    weights.add_argument(
        "--nvfp4", "-NVFP4",
        action="store_true",
        help="Używa wariantu NVFP4 (dla GPU NVIDIA Blackwell)"
    )
    weights.add_argument(
        "--nvfp4-dequant-bf16", "-NVFP4_DEQUANT_BF16",
        action="store_true",
        help="EKSPERYMENT: rozpakowuje NVFP4 raz do BF16, działa także na A100"
    )
    weights.add_argument(
        "--nvfp4-dequant-fp32", "-NVFP4_DEQUANT_FP32",
        action="store_true",
        help="EKSPERYMENT: rozpakowuje NVFP4 raz do FP32 (dwa razy więcej pamięci niż BF16)"
    )
    weights.add_argument(
        "--dtype",
        choices=("bf16", "fp16"),
        default="bf16",
        help="Typ obliczeń transformera na GPU. fp16 jest eksperymentalne, dla kart bez BF16 (np. T4)"
    )

    memory = parser.add_argument_group("pamięć")
    memory.add_argument(
        "--cpu", "-cpu",
        action="store_true",
        help="Wymusza CPU offload (pożycza pamięć RAM, gdy brakuje VRAM)"
    )
    memory.add_argument(
        "--offload",
        choices=("auto", "none", "component", "block"),
        default="auto",
        help="auto: program dobiera sam; none: wszystko na GPU; component: całe modele na zmianę; "
             "block: tylko jeden blok naraz (karty 6-12 GB)"
    )

    source = parser.add_argument_group("model i dyski")
    source.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_SOURCE,
        help="Ścieżka lokalna do modelu lub repozytorium Hugging Face"
    )
    source.add_argument(
        "--ramdisk",
        type=str,
        default=None,
        help="Ścieżka do RAMDisku (ustaw 'none', aby wyłączyć kopiowanie). "
             f"Domyślnie {DEFAULT_RAMDISK_DIR}, jeśli taki RAMDisk istnieje"
    )

    image = parser.add_argument_group("obraz")
    image.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Opcjonalny stały SEED (domyślnie losowy)"
    )
    image.add_argument(
        "--prompt",
        type=str,
        default=PROMPT,
        help="Opis generowanego obrazu (domyślnie opis kraba)"
    )
    image.add_argument("--width", type=int, default=WIDTH, help=f"Szerokość w pikselach (domyślnie {WIDTH})")
    image.add_argument("--height", type=int, default=HEIGHT, help=f"Wysokość w pikselach (domyślnie {HEIGHT})")
    image.add_argument("--steps", type=int, default=STEPS, help=f"Liczba kroków (domyślnie {STEPS})")

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Sprawdza komputer, biblioteki, formaty i pliki modelu bez generowania obrazu"
    )

    args = parser.parse_args(argv)

    if args.cpu and args.offload == "none":
        parser.error("--cpu wymusza offload, a --offload none go wyłącza. Zostaw jedną z tych opcji.")

    return args


def choose_mode(args, device):
    """Jeden tryb wag na uruchomienie. Kolejność jak w pierwszej wersji: NVFP4 wygrywa z INT8."""

    requested = [
        (flag, tag) for flag, tag, active in (
            ("--nvfp4-dequant-bf16", "NVFP4_DEQUANT_BF16", args.nvfp4_dequant_bf16),
            ("--nvfp4-dequant-fp32", "NVFP4_DEQUANT_FP32", args.nvfp4_dequant_fp32),
            ("--nvfp4", "NVFP4", args.nvfp4),
            ("--fp8", "FP8", args.fp8),
            ("--int8", "INT8", args.int8),
        ) if active
    ]

    if not requested:
        return MODES["BF16" if device == "cuda" else "FP32"]

    kept_flag, kept_tag = requested[0]
    for flag, _ in requested[1:]:
        print(f"[UWAGA] Tryb {kept_flag} wyklucza {flag}. Wyłączam {flag}.")

    return MODES[kept_tag]


def check_image_settings(width, height, steps):

    for name, side in (("--width", width), ("--height", height)):
        if side % SIDE_STEP or not MIN_SIDE <= side <= MAX_SIDE:
            raise UserError(
                f"{name} {side}: bok musi być wielokrotnością {SIDE_STEP} "
                f"w zakresie {MIN_SIDE}-{MAX_SIDE}."
            )

    if steps < 1:
        raise UserError(f"--steps {steps}: potrzebny jest co najmniej 1 krok.")


# ========================================================
# WYKRYWANIE SPRZĘTU I BIBLIOTEK
# ========================================================

@dataclass
class GpuInfo:
    name: str
    capability: tuple
    total: int
    free: int

    @property
    def architecture(self):
        major, minor = self.capability
        if major >= 10:
            return "Blackwell"
        if major == 9:
            return "Hopper"
        if (major, minor) == (8, 9):
            return "Ada"
        if major == 8:
            return "Ampere"
        if major == 7:
            return "Turing" if minor == 5 else "Volta"
        return "starsza niż Volta"

    @property
    def has_bf16(self):
        return self.capability >= (8, 0)

    @property
    def has_fp8(self):
        return self.capability >= (8, 9)

    @property
    def has_nvfp4(self):
        return self.capability >= (10, 0)


def version_tuple(text):
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def system_name():
    name = f"{platform.system()} {platform.release()}"
    if os.name == "nt":
        name = f"Windows {platform.version()}"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        name += " (Google Colab)"
    return name


def ram_bytes():
    """(całkowity RAM, wolny RAM) w bajtach; zera, gdy system tego nie podaje."""

    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in (
                    "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                    "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual",
                )
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys, status.ullAvailPhys
        return 0, 0

    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        values = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in lines if ":" in line}
        return values.get("MemTotal", 0), values.get("MemAvailable", 0)
    except (OSError, ValueError, IndexError):
        return 0, 0


def peak_process_ram():
    """Szczytowe zużycie RAM przez ten program w bajtach (0, gdy nie da się odczytać)."""

    try:
        if os.name == "nt":
            import psutil
            return psutil.Process().memory_info().peak_wset
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if platform.system() == "Darwin" else peak * 1024
    except (ImportError, AttributeError, OSError):
        return 0


def explain_missing_cuda():
    """Dlaczego PyTorch nie widzi karty i co z tym zrobić."""

    if torch.version.cuda is None:
        return (
            "Zainstalowany PyTorch to wersja bez CUDA. Zainstaluj wersję dla kart NVIDIA, np.: "
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        )
    if shutil.which("nvidia-smi") is None:
        return "Nie widać sterownika NVIDIA (brak polecenia nvidia-smi)."
    return (
        f"Sterownik NVIDIA jest, ale CUDA {torch.version.cuda} nie wystartowała. "
        "Najczęściej sterownik jest za stary dla tej wersji PyTorch."
    )


def detect_gpu():
    """Dane pierwszej karty CUDA albo None. Sprawdza też, czy karta naprawdę liczy."""

    if torch is None or not torch.cuda.is_available():
        return None

    try:
        probe = torch.ones(8, device="cuda", dtype=torch.bfloat16)
        (probe * 2).sum().item()
    except RuntimeError as error:
        raise UserError(
            f"Karta {torch.cuda.get_device_name(0)} jest widoczna, ale nie liczy w tej wersji PyTorch "
            f"({torch.__version__}).\nPowód: {str(error).splitlines()[0]}"
        ) from error

    free, total = torch.cuda.mem_get_info()
    return GpuInfo(
        name=torch.cuda.get_device_name(0),
        capability=tuple(torch.cuda.get_device_capability(0)),
        total=total,
        free=free,
    )


def check_library(package, minimum):
    """Komunikat o brakującej lub zbyt starej bibliotece albo None, gdy wszystko gra."""

    found = installed_version(package)
    wanted = ".".join(map(str, minimum))
    if found is None:
        return f"brak biblioteki {package}, zainstaluj: pip install -U \"{package}>={wanted}\""
    if version_tuple(found) < minimum:
        return f"{package} {found} jest za stare, zainstaluj: pip install -U \"{package}>={wanted}\""
    return None


# ========================================================
# RAMDISK
# ========================================================

def already_on_ramdisk(source: PurePath, ram: PurePath) -> bool:
    """Czy model leży już na RAMDisku (w Windows wystarczy ta sama litera dysku)."""

    if source == ram or ram in source.parents:
        return True

    return (
        isinstance(source, PureWindowsPath)
        and source.drive != ""
        and source.drive.upper() == ram.drive.upper()
    )


def filesystem_type(path, mounts=None):
    """Typ systemu plików z /proc/mounts, np. 'tmpfs'. Pusty tekst, gdy nie wiadomo."""

    if mounts is None:
        try:
            mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    best_point, best_type = None, ""
    for line in mounts.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        point = PurePath(parts[1].replace("\\040", " "))
        if point == PurePath(path) or point in PurePath(path).parents:
            if best_point is None or len(point.parts) >= len(best_point.parts):
                best_point, best_type = point, parts[2]
    return best_type


def find_ramdisk(ramdisk_arg):
    """
    Zwraca (ścieżka albo None, opis).

    Ścieżkę podaną przez użytkownika respektujemy zawsze, także gdy to zwykły katalog.
    Domyślnej używamy tylko wtedy, gdy RAMDisk naprawdę tam jest.
    """

    if ramdisk_arg is not None and ramdisk_arg.strip().lower() in ("", "none"):
        return None, "wyłączony (--ramdisk none)"

    explicit = ramdisk_arg is not None
    text = ramdisk_arg if explicit else DEFAULT_RAMDISK_DIR
    if re.fullmatch(r"[A-Za-z]:", text):
        text += "\\"  # samo "R:" oznacza w Windows bieżący katalog dysku, a nie jego początek
    path = Path(text).expanduser()

    if explicit and not path.exists():
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            return None, f"nie można użyć {path}: {error}"

    if not path.is_dir():
        return None, f"nie ma {path}"
    path = path.resolve()

    kind = "" if os.name == "nt" else filesystem_type(path)
    if kind in ("tmpfs", "ramfs"):
        return path, f"{path} ({kind})"
    if not kind:
        return path, str(path)
    if explicit:
        return path, f"{path} (zwykły katalog, {kind})"
    return None, f"{path} to zwykły katalog na dysku, nie RAMDisk"


def looks_like_path(text):
    return bool(
        text.startswith((".", "/", "~", "\\"))
        or "\\" in text
        or re.match(r"[A-Za-z]:", text)
        or text.count("/") > 1
    )


def is_needed(relative: str, mode: Mode) -> bool:
    """Czy plik z katalogu modelu jest potrzebny w danym trybie (reszta nie zajmuje RAMDisku)."""

    top = relative.split("/")[0]
    if top in ("text_encoder", "vae") or relative == "modular_model_index.json":
        return True
    if top == "transformer":
        return not mode.variant or relative == "transformer/config.json"
    return bool(mode.variant) and relative.startswith(f"variants/{mode.variant}/")


def files_to_copy(source: Path, target: Path, mode: Mode):
    """Pliki potrzebne w tym trybie, których na RAMDisku nie ma albo są niepełne."""

    missing = []
    for file in sorted(source.rglob("*")):
        relative = file.relative_to(source).as_posix()
        if not file.is_file() or not is_needed(relative, mode):
            continue
        copy = target / relative
        size = file.stat().st_size
        if not copy.is_file() or copy.stat().st_size != size:
            missing.append((file, copy, size))
    return missing


def redirect_hf_cache(ram_path: Path):
    """
    Pobieranie z Hugging Face prosto na RAMDisk.

    HF_HOME zostaje nietknięte, bo tam leży token z `hf auth login`. Musi się wykonać
    przed importem huggingface_hub, które czyta te zmienne tylko raz.
    """

    cache = ram_path / "hf_cache"
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    os.environ["HF_XET_CACHE"] = str(cache / "xet")

    if "huggingface_hub" in sys.modules:
        from huggingface_hub import constants
        constants.HF_HUB_CACHE = os.environ["HF_HUB_CACHE"]

    print(f"[RAMDisk] Cache Hugging Face przekierowany do RAMDisku: {cache}")


def stage_model_to_ramdisk(model_source: str, ramdisk_arg, mode: Mode) -> str:
    """
    Kopiuje model do RAMDisku tylko wtedy, gdy jeszcze go tam nie ma.
    Bez RAMDisku program czyta model prosto z podanego katalogu.
    """

    ram_path, ram_info = find_ramdisk(ramdisk_arg)
    source_path = Path(model_source).expanduser()

    # Przypadek 1: model z Hugging Face

    if not source_path.exists():
        if looks_like_path(model_source):
            raise UserError(
                f"Nie ma katalogu modelu: {model_source}\n"
                f"Pobierz go poleceniem:\n  {download_command(mode, model_source)}"
            )
        cached = ram_path and any((ram_path / "hf_cache" / "hub").glob("models--*"))
        needed = DOWNLOAD_GIB[mode.variant] * GIB
        if ram_path is None:
            print(f"[RAMDisk] {ram_info}. Model trafi do zwykłego cache Hugging Face.")
        elif not cached and shutil.disk_usage(ram_path).free < needed:
            print(
                f"[RAMDisk] Za mało miejsca na pobranie modelu (potrzeba {needed / GIB:.0f} GB). "
                "Model trafi do zwykłego cache Hugging Face."
            )
        else:
            redirect_hf_cache(ram_path)
        return model_source

    if not source_path.is_dir():
        raise UserError(f"--model ma wskazywać katalog z modelem, a nie plik: {model_source}")

    # Przypadek 2: model lokalny

    resolved_source = source_path.resolve()

    if ram_path is None:
        print(f"[RAMDisk] {ram_info}. Ładuję model z {resolved_source}.")
        return str(resolved_source)

    if already_on_ramdisk(resolved_source, ram_path):
        print(
            f"[RAMDisk] Model znajduje się już w pamięci RAM "
            f"({resolved_source}). Pomijam kopiowanie."
        )
        return str(resolved_source)

    target_path = ram_path / (resolved_source.name or "model")
    missing = files_to_copy(resolved_source, target_path, mode)

    if not missing:
        print(f"[RAMDisk] Model już znajduje się w pamięci: {target_path}")
        return str(target_path)

    needed = sum(size for _, _, size in missing)
    free = shutil.disk_usage(ram_path).free
    if needed > free:
        print(
            f"[RAMDisk] Za mało miejsca: potrzeba {needed / GIB:.1f} GB, wolne {free / GIB:.1f} GB. "
            f"Ładuję model z {resolved_source}."
        )
        return str(resolved_source)

    print(
        f"[RAMDisk] Kopiowanie {needed / GIB:.1f} GB z {resolved_source} "
        f"do {target_path} (ochrona SSD)..."
    )
    started = time.time()
    for file, copy, _ in missing:
        copy.parent.mkdir(parents=True, exist_ok=True)
        partial = copy.with_name(copy.name + ".part")  # przerwana kopia nie udaje gotowej
        shutil.copyfile(file, partial)
        os.replace(partial, copy)
    print(f"[RAMDisk] Skopiowano w {time.time() - started:.1f} s.")

    return str(target_path)


# ========================================================
# PLIKI MODELU I FORMATY CHECKPOINTÓW
# ========================================================

def download_command(mode: Mode, target):
    """Gotowe polecenie pobierające tylko to, czego dany tryb potrzebuje."""

    if mode.variant:
        patterns = [f"variants/{mode.variant}/*", "transformer/config.json"]
    else:
        patterns = ["transformer/*"]
    patterns += ["text_encoder/*", "vae/*", "modular_model_index.json"]
    # Nowe `hf` przyjmuje jeden wzorzec na flagę, stąd powtórzone --include.
    includes = " ".join(f'--include "{pattern}"' for pattern in patterns)
    return f"hf download {DEFAULT_MODEL_SOURCE} {includes} --local-dir {target}"


def download_error(what, error):
    return UserError(
        f"Nie udało się pobrać {what} z Hugging Face.\n"
        "Zaloguj się poleceniem `hf auth login` i zaakceptuj licencję na stronie modelu.\n"
        f"Powód: {str(error).splitlines()[0] if str(error) else type(error).__name__}"
    )


def missing_weights(folder: Path):
    """Brakujące pliki wag w katalogu komponentu (z uwzględnieniem podziału na części)."""

    for index in folder.glob("*.safetensors.index.json"):
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        return [f"{folder.name}/{shard}" for shard in sorted(shards) if not (folder / shard).is_file()]
    if any(folder.glob("*.safetensors")):
        return []
    return [f"{folder.name}/*.safetensors"]


def missing_model_files(root: Path, mode: Mode):
    """Czego brakuje w lokalnym katalogu, aby uruchomić dany tryb."""

    missing = [] if (root / "modular_model_index.json").is_file() else ["modular_model_index.json"]
    folders = ["text_encoder", "vae"] + ([] if mode.variant else ["transformer"])
    for name in folders:
        missing += missing_weights(root / name)
    if mode.variant and not (root / "variants" / mode.variant / "model.safetensors").is_file():
        missing.append(f"variants/{mode.variant}/model.safetensors")
    return missing


@dataclass
class CheckpointInfo:
    kind: str
    label: str
    flow_map: bool = False
    quantized: int = 0
    tensors: int = 0
    dtypes: dict = field(default_factory=dict)


def read_safetensors_header(path):
    """Nagłówek pliku safetensors: nazwy, typy i kształty bez wczytywania wag."""

    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if not 2 <= length <= min(size - 8, 100_000_000):
                raise ValueError("nagłówek ma niemożliwą długość")
            header = json.loads(file.read(length))
        end = 8 + length + max((t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"), default=0)
        if end != size:
            raise ValueError(f"plik ma {size} bajtów, a powinien mieć {end}: pobieranie zostało przerwane")
        return header
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserError(f"Nie da się odczytać {path}: {error}") from error


def inspect_checkpoint(path) -> CheckpointInfo:
    """
    Rozpoznaje format po typach i kształtach tensorów, a nie po nazwie pliku.

    FP8R:  waga E4M3 [N, K]       + skala wiersza FP32 [N]
    NVFP4: waga U8   [N, K/2]     + skala bloku E4M3 [N, K/16] + skala globalna FP32 + skala wejścia
    """

    header = read_safetensors_header(path)
    header.pop("__metadata__", None)
    dtypes = Counter(tensor["dtype"] for tensor in header.values())
    flow_map = any(key.endswith("ref_time_in.in_layer.weight") for key in header)

    def result(kind, label, quantized=0):
        return CheckpointInfo(kind, label, flow_map, quantized, len(header), dict(dtypes))

    if any(key.endswith(".comfy_quant") or key.endswith("scaled_fp8") for key in header):
        return result("COMFY", "pakiet dla ComfyUI (inne nazwy i skale niż w wariantach BFL)")

    layers = [key[: -len(".weight_scale")] for key in header if key.endswith(".weight_scale")]
    problems, kinds = [], Counter()
    for name in layers:
        weight, scale = header.get(f"{name}.weight"), header[f"{name}.weight_scale"]
        if weight is None or len(weight["shape"]) != 2:
            problems.append(name)
            continue
        rows, columns = weight["shape"]
        if f"{name}.weight_scale_2" in header:
            kinds["NVFP4"] += 1
            valid = (
                weight["dtype"] == "U8" and scale["dtype"] == "F8_E4M3"
                and scale["shape"] == [rows, columns * 2 // 16]
                and f"{name}.input_scale" in header
            )
        else:
            kinds["FP8R"] += 1
            valid = weight["dtype"] == "F8_E4M3" and scale["dtype"] == "F32" and scale["shape"] == [rows]
        if not valid:
            problems.append(name)

    if problems or len(kinds) > 1:
        return result(
            "UNKNOWN",
            f"nieznany układ skal, warstwy: {len(problems) or len(layers)}, np. {(problems or layers)[0]}",
            len(layers),
        )
    if kinds["NVFP4"]:
        return result(
            "NVFP4",
            f"NVFP4: E2M1 po dwie wartości w bajcie, skale E4M3 na 16 wag, skwantyzowane warstwy: {len(layers)}",
            len(layers),
        )
    if kinds["FP8R"]:
        return result(
            "FP8R",
            f"FP8 E4M3 ze skalą FP32 na każdy wiersz (fp8r), skwantyzowane warstwy: {len(layers)}",
            len(layers),
        )
    if dtypes["F8_E5M2"]:
        return result("FP8_E5M2", "FP8 E5M2", dtypes["F8_E5M2"])
    if dtypes["F8_E4M3"]:
        return result("FP8_UNSCALED", "FP8 E4M3 bez tensorów ze skalą", dtypes["F8_E4M3"])
    if dtypes["I8"] or dtypes["U8"]:
        return result("UNKNOWN", "wagi całkowitoliczbowe w nieznanym układzie", dtypes["I8"] + dtypes["U8"])

    main_type = max(dtypes, key=dtypes.get, default="pusty plik")
    return result(main_type, f"zwykłe wagi {main_type}")


def locate_variant(model_path, variant):
    """Plik wariantu: lokalny albo pobrany z Hugging Face."""

    name = f"variants/{variant}/model.safetensors"
    local = Path(model_path) / name
    if local.is_file():
        return local
    if Path(model_path).is_dir():
        raise UserError(f"W {model_path} nie ma pliku {name}.")

    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo_id=str(model_path), filename=name))
    except OSError as error:
        raise download_error(f"{model_path}/{name}", error) from error


# ========================================================
# BIBLIOTEKI HUGGING FACE
# ========================================================

def import_libraries():
    """Import dopiero po ustawieniu cache, z czytelnym komunikatem przy złych wersjach."""

    problems = [p for p in (check_library(name, low) for name, low in MIN_VERSIONS.items()) if p]
    if problems:
        raise UserError("Problem z bibliotekami:\n  " + "\n  ".join(problems))

    try:
        from diffusers import (
            BFLQuantizationConfig,
            ComponentsManager,
            Flux3Transformer2DModel,
            ModularPipeline,
        )
        from diffusers.hooks import apply_group_offloading
        from diffusers.modular_pipelines import (
            InputParam, LoopSequentialPipelineBlocks, ModularPipelineBlocks
        )
        from transformers.utils import logging as transformers_logging
    except (ImportError, RuntimeError) as error:  # diffusers zamienia ImportError na RuntimeError
        raise UserError(
            f"Nie udało się załadować bibliotek: {error}\n"
            "Zaktualizuj je: pip install -U diffusers transformers accelerate"
        ) from error

    transformers_logging.set_verbosity_error()
    disable_optional_kernels()

    return SimpleNamespace(
        BFLQuantizationConfig=BFLQuantizationConfig,
        ComponentsManager=ComponentsManager,
        Flux3Transformer2DModel=Flux3Transformer2DModel,
        ModularPipeline=ModularPipeline,
        apply_group_offloading=apply_group_offloading,
        InputParam=InputParam,
        LoopSequentialPipelineBlocks=LoopSequentialPipelineBlocks,
        ModularPipelineBlocks=ModularPipelineBlocks,
    )


def disable_optional_kernels():
    """Wyłączenie opcjonalnych kerneli Triton / Liger w transformers."""

    from transformers import PreTrainedModel

    original = PreTrainedModel.from_pretrained.__func__
    if getattr(original, "_flux3_no_kernels", False):
        return

    def from_pretrained_no_kernels(cls, *args, **kwargs):
        kwargs["use_kernels"] = False
        return original(cls, *args, **kwargs)

    from_pretrained_no_kernels._flux3_no_kernels = True
    PreTrainedModel.from_pretrained = classmethod(from_pretrained_no_kernels)


# ========================================================
# CALLBACK POSTĘPU
# ========================================================

def make_callback_block(libs):
    """Blok wywołujący funkcję po każdym kroku odszumiania."""

    class CallbackOnStepEnd(libs.ModularPipelineBlocks):

        @property
        def inputs(self):
            return [
                libs.InputParam(
                    "callback_on_step_end",
                    type_hint=Callable,
                    description="Called after each denoising step"
                ),
                libs.InputParam("latents", required=True),
            ]

        def __call__(self, components, block_state, i, t):
            callback = block_state.callback_on_step_end
            if callback is not None:
                outputs = callback(components, i, t, {"latents": block_state.latents})
                block_state.latents = outputs.get("latents", block_state.latents)
            return components, block_state

    return CallbackOnStepEnd()


def walk_denoise_loops(block, loop_class):

    if isinstance(block, loop_class) and "denoiser" in block.sub_blocks:
        yield block

    for sub in getattr(block, "sub_blocks", {}).values():
        yield from walk_denoise_loops(sub, loop_class)


# ========================================================
# ROZMIAR W PAMIĘCI
# ========================================================

def tensor_bytes(tensor):
    """Prawdziwy rozmiar tensora. Tensory torchao udają BF16, więc liczymy ich zawartość."""

    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        return sum(tensor_bytes(getattr(tensor, name)) for name in names)
    return tensor.numel() * tensor.element_size()


def module_bytes(module):
    unique = {id(t): t for t in [*module.parameters(), *module.buffers()]}
    return sum(tensor_bytes(t) for t in unique.values())


def shared_weights(module):
    """Identyfikatory wag używanych w kilku miejscach naraz (np. lm_head i embed_tokens)."""

    uses = Counter(
        id(parameter)
        for child in module.modules()
        for parameter in child._parameters.values()
        if parameter is not None
    )
    return {key for key, count in uses.items() if count > 1}


def int8_layers(module):
    shared = shared_weights(module)
    return [
        (name, layer) for name, layer in module.named_modules()
        if isinstance(layer, torch.nn.Linear) and id(layer.weight) not in shared
    ]


def planned_bytes(component, mode: Mode, name: str):
    """Rozmiar komponentu po kwantyzacji lub rozpakowaniu, policzony przed wykonaniem pracy."""

    total = module_bytes(component)

    if mode.tag == "INT8" and name in ("transformer", "text_encoder"):
        for _, layer in int8_layers(component):
            total -= layer.weight.numel() * (layer.weight.element_size() - 1)

    if mode.unpack_to and name == "transformer":
        width = 4 if mode.unpack_to == "fp32" else 2
        for layer in packed_layers(component):
            total += layer.in_features * layer.out_features * width - module_bytes(layer)

    return total


def drop_unused_modules(pipe):
    """
    Usuwa części, których tryb tekst -> obraz nigdy nie wywołuje: gałąź obrazów
    referencyjnych w transformerze i wieżę wizyjną enkodera tekstu.
    """

    freed = 0
    for name in ("mode_blocks", "x_embedders", "early_stream_modulations", "single_stream_modulations"):
        group = getattr(pipe.transformer, name, None)
        if isinstance(group, torch.nn.ModuleDict) and "image_cond" in group:
            freed += module_bytes(group["image_cond"])
            del group["image_cond"]

    encoder = getattr(pipe.text_encoder, "model", None)
    if isinstance(getattr(encoder, "visual", None), torch.nn.Module):
        freed += module_bytes(encoder.visual)
        encoder.visual = None

    return freed


# ========================================================
# KWANTYZACJA INT8
# ========================================================

def int8_config():
    """Konfiguracja torchao w dokładnym formacie (version=2, skala na każdy wiersz)."""

    problem = check_library("torchao", MIN_TORCHAO)
    if problem:
        raise UserError(f"Tryb --int8 wymaga biblioteki torchao: {problem}")

    from torchao.quantization import Int8WeightOnlyConfig
    return Int8WeightOnlyConfig(version=2)


def quantize_layer_int8(layer, config, device, keep_on):
    """Kwantyzuje jedną warstwę i zwraca względny błąd wag (0.01 = 1%)."""

    from torchao.quantization import quantize_

    original = layer.weight.detach().to(device)
    layer.weight = torch.nn.Parameter(original, requires_grad=False)
    quantize_(layer, config)

    reference = original.float()
    norm = reference.norm()
    difference = (layer.weight.dequantize().float() - reference).norm()
    error = (difference / norm.clamp(min=1e-30)).item()

    if keep_on != device:
        layer.weight = torch.nn.Parameter(layer.weight.detach().to(keep_on), requires_grad=False)
    return error


def apply_int8_quantization(pipe, device, keep_on="cpu"):
    """
    Kwantyzuje warstwy Linear transformera i enkodera tekstu, jedną po drugiej.

    Na GPU trafia zawsze tylko jedna warstwa (do ok. 0,6 GB razem z buforami), więc
    działa to także na 6 GB. Każda warstwa jest sprawdzana liczbowo.
    """

    config = int8_config()
    print("[INT8] Kwantyzacja wag modelu do INT8, warstwa po warstwie...")

    for name in ("transformer", "text_encoder"):
        component = getattr(pipe, name, None)
        if not isinstance(component, torch.nn.Module):
            continue

        before = module_bytes(component)
        worst_name, worst = "", 0.0
        layers = int8_layers(component)
        for layer_name, layer in layers:
            error = quantize_layer_int8(layer, config, device, keep_on)
            if not error <= 0.25:  # łapie też NaN
                raise UserError(
                    f"Kwantyzacja INT8 zniszczyła wagi {name}.{layer_name} (błąd {error:.0%}). "
                    f"torchao {installed_version('torchao')} liczy źle: zaktualizuj je."
                )
            if error > worst:
                worst_name, worst = layer_name, error

        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f" -> Skwantyzowano: {name} (warstwy: {len(layers)}, "
            f"{before / GIB:.1f} -> {module_bytes(component) / GIB:.1f} GB, "
            f"największy błąd wag {worst:.1%} w {worst_name})"
        )


# ========================================================
# WARIANTY FP8 I NVFP4
# ========================================================

@contextmanager
def transformer_config(model_path, info: CheckpointInfo):
    """
    Katalog z transformer/config.json w formacie diffusers.

    config.json z variants/ jest w formacie BFL i się do tego nie nadaje. Gdy użytkownik
    nie pobrał folderu transformer/, odtwarzamy konfigurację: domyślne wymiary klasy
    Flux3Transformer2DModel to dokładnie FLUX.3 Image Klein.
    """

    if not Path(model_path).is_dir() or (Path(model_path) / "transformer" / "config.json").is_file():
        yield str(model_path)
        return

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "transformer"
        target.mkdir()
        (target / "config.json").write_text(
            json.dumps({"_class_name": "Flux3Transformer2DModel", "flow_map": info.flow_map}),
            encoding="utf-8",
        )
        yield folder


def packed_layers(module):
    """Warstwy Linear z wagami FP8 lub NVFP4 (mają obok wagi tensor ze skalą)."""
    return [m for m in module.modules() if isinstance(m, torch.nn.Linear) and hasattr(m, "weight_scale")]


def load_variant_transformer(libs, model_path, mode: Mode, dtype):
    """Wczytuje gotowy transformer FP8 lub NVFP4. Zwraca (transformer, opis formatu)."""

    weights = locate_variant(model_path, mode.variant)
    info = inspect_checkpoint(weights)
    if info.kind != mode.kind:
        raise UserError(
            f"Plik {weights} to: {info.label}.\n"
            f"Tryb {mode.tag} obsługuje tylko format {mode.kind} z katalogu variants/{mode.variant} "
            f"w repozytorium {DEFAULT_MODEL_SOURCE}. Samo rzutowanie typu dałoby błędne wagi."
        )

    compute = torch.float32 if mode.unpack_to == "fp32" else dtype
    print(f"[{mode.tag}] Ładowanie transformera: {info.label}")

    with transformer_config(model_path, info) as config:
        transformer = libs.Flux3Transformer2DModel.from_single_file(
            str(weights),
            config=config,
            subfolder="transformer",
            flow_map=info.flow_map,
            quantization_config=libs.BFLQuantizationConfig(compute_dtype=compute),
            dtype=compute,
        )

    if transformer.dtype != compute:
        raise RuntimeError(f"Transformer ma typ {transformer.dtype}, a powinien mieć {compute}.")
    loaded = len(packed_layers(transformer))
    if loaded != info.quantized:
        raise RuntimeError(f"Skwantyzowane warstwy w pliku: {info.quantized}, a po wczytaniu: {loaded}.")
    return transformer, info.label


def dequantize_transformer(transformer):
    """
    EKSPERYMENT: rozpakowuje wagi NVFP4 jeden raz, zamiast przy każdym kroku.

    To nie jest emulacja Blackwell. Karta Blackwell kwantyzuje do NVFP4 także
    aktywacje, a tutaj aktywacje zostają w BF16 lub FP32. Plik na dysku się nie zmienia.
    """

    count = len(packed_layers(transformer))
    transformer.dequantize()

    for name, layer in transformer.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        if hasattr(layer, "weight_scale") or tuple(layer.weight.shape) != (layer.out_features, layer.in_features):
            raise RuntimeError(f"Dekwantyzacja NVFP4 pominęła warstwę {name}.")
        if not torch.isfinite(layer.weight).all():
            raise RuntimeError(f"Dekwantyzacja NVFP4 dała NaN lub Inf w warstwie {name}.")
    return count


def check_flashinfer():
    """Zepsutą instalację FlashInfer lepiej zgłosić od razu niż w pierwszym kroku generowania."""

    try:
        import flashinfer  # noqa: F401
    except Exception as error:  # noqa: BLE001  zależnie od wersji leci ImportError, RuntimeError albo OSError
        raise UserError(
            f"FlashInfer jest zainstalowany, ale nie działa: {error}\n"
            f"Zainstaluj oba pakiety w tej samej wersji: {FLASHINFER_INSTALL}\n"
            "albo odinstaluj je: wtedy wagi NVFP4 będą rozpakowywane przy każdym kroku."
        ) from error


def precision_note(mode: Mode, gpu, dtype_name):
    """Co dokładnie dzieje się z liczbami w tym trybie na tej karcie."""

    if mode.tag == "INT8":
        return f"wagi INT8 ze skalą na każdy wiersz, obliczenia {dtype_name}"
    if mode.tag == "FP8":
        if gpu is not None and gpu.has_fp8:
            return "natywne FP8 (torch._scaled_mm), wagi i aktywacje w FP8"
        return f"wagi FP8 w pamięci, dekwantyzacja do {dtype_name} tuż przed użyciem warstwy"
    if mode.tag == "NVFP4":
        if gpu is not None and gpu.has_nvfp4 and find_spec("flashinfer") is not None:
            return "natywne NVFP4 (FlashInfer), wagi i aktywacje w NVFP4"
        return f"wagi NVFP4 w pamięci, dekwantyzacja do {dtype_name} przy każdym użyciu warstwy"
    if mode.unpack_to:
        return f"EKSPERYMENT: wagi NVFP4 rozpakowane raz do {mode.unpack_to.upper()}, aktywacje bez kwantyzacji"
    return f"obliczenia {dtype_name}"


def print_hardware_notes(mode: Mode, gpu, dtype_name):
    """Zrozumiałe ostrzeżenia, gdy karta nie pasuje do trybu."""

    if gpu is None:
        return

    if mode.tag == "FP8" and not gpu.has_fp8:
        print(
            f"[FP8] {gpu.name} ({gpu.architecture}) nie liczy natywnie w FP8: potrzebna jest karta Ada, "
            f"Hopper lub Blackwell. Wagi zostają w FP8 (połowa pamięci), a obliczenia idą w {dtype_name}."
        )
    if mode.tag == "NVFP4":
        if not gpu.has_nvfp4:
            print(
                f"[NVFP4] {gpu.name} ({gpu.architecture}) nie liczy natywnie w NVFP4: potrzebna jest karta "
                f"Blackwell. Wagi będą rozpakowywane do {dtype_name} przy każdym kroku. "
                "Przy dużej ilości VRAM szybsze jest -NVFP4_DEQUANT_BF16."
            )
        elif find_spec("flashinfer") is None:
            print(
                "[NVFP4] Karta obsługuje NVFP4, ale brakuje biblioteki FlashInfer, więc wagi będą rozpakowywane "
                f"przy każdym kroku. Instalacja: {FLASHINFER_INSTALL}"
            )
    if mode.unpack_to:
        print(
            "[NVFP4] Tryb eksperymentalny: rozpakowane wagi NVFP4 są mniej dokładne niż oryginalne BF16. "
            "Jeśli karta mieści BF16, tryb domyślny da lepszy obraz w tym samym czasie."
        )
    if not gpu.has_bf16 and dtype_name == "BF16":
        print(
            f"[UWAGA] {gpu.name} ({gpu.architecture}) nie ma sprzętowego BF16. Obliczenia będą wolniejsze, "
            "a mechanizm attention pójdzie w FP16, żeby zmieścić się w pamięci. "
            "Szybsze może być --dtype fp16 (eksperymentalne)."
        )
    if dtype_name == "FP16":
        print("[UWAGA] FP16 jest eksperymentalne: przy przepełnieniu program zatrzyma się z komunikatem o NaN/Inf.")


def use_fp16_attention():
    """
    Dla kart Turing i Volta (np. T4) PyTorch ma oszczędne attention tylko w FP16 i FP32.
    W BF16 buduje pełną macierz, a przy 2048x2048 to ponad 12 GB. Dlatego samo attention
    liczymy w FP16: zapytania i klucze są w FLUX.3 znormalizowane, więc się w nim mieszczą.
    """

    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention
    if getattr(original, "_flux3_fp16", False):
        return

    def attention(query, key, value, attn_mask=None, **kwargs):
        if query.dtype != torch.bfloat16:
            return original(query, key, value, attn_mask=attn_mask, **kwargs)
        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.half()
        result = original(query.half(), key.half(), value.half(), attn_mask=attn_mask, **kwargs)
        return result.to(torch.bfloat16)

    attention._flux3_fp16 = True
    functional.scaled_dot_product_attention = attention


# ========================================================
# OFFLOADING
# ========================================================

def text_token_count(prompt):
    """Enkoder dopełnia prompt do wielokrotności 80 tokenów; 1 token to mniej więcej 3 znaki."""
    return min(8192, max(1, math.ceil(len(prompt) / 3 / 80)) * 80)


def estimate_activations(mode: Mode, gpu, width, height, text_tokens=240):
    """Szacunkowa pamięć na obliczenia transformera, bez samych wag (w bajtach)."""

    image_tokens = (width // SIDE_STEP) * (height // SIDE_STEP)
    tokens = image_tokens + text_tokens

    if mode.unpack_to == "fp32":
        rate = MIB_PER_TOKEN["fp32"]
    elif mode.tag == "FP8" and gpu is not None and gpu.has_fp8:
        rate = MIB_PER_TOKEN["native_fp8"]
    else:
        rate = MIB_PER_TOKEN["bf16"]

    return int(max(tokens * rate * 1024 ** 2, UNPACK_BUFFER.get(mode.tag, 0) * GIB))


def vae_decode_bytes(width, height, tile=1024):
    return int(VAE_TILE_BYTES * min(tile ** 2, width * height) / 1024 ** 2)


def choose_vae_tile(width, height, vae_size, free):
    """Bok kafelka VAE. Mniejszy niż 1024 px tylko wtedy, gdy większy nie mieści się nawet sam na karcie."""

    for tile in (1024, 512):
        if vae_size + vae_decode_bytes(width, height, tile) + VRAM_RESERVE <= free:
            return tile
    return 256


def choose_offload(sizes, activations, vae_decode, free, force_cpu=False):
    """
    none:       wszystko na GPU
    component:  całe modele na zmianę
    block:      na GPU tylko aktualnie liczony blok
    """

    peaks = {
        "none": sum(sizes.values()) + max(activations, vae_decode),
        "component": max(
            sizes["transformer"] + activations,
            sizes["text_encoder"] + 0.2 * GIB,
            sizes["vae"] + vae_decode,
        ),
    }
    for plan in ("component",) if force_cpu else ("none", "component"):
        if peaks[plan] + VRAM_RESERVE <= free:
            return plan
    return "block"


class FitOrOffload:
    """
    Strategia dla ComponentsManager. Domyślna liczy rozmiar INT8 dwa razy za duży
    i zostawia stałe 3 GB na obliczenia, co nie wystarcza powyżej 2048x2048.
    """

    def __init__(self, extra):
        self.extra = extra  # {id(modelu): bajty na obliczenia}

    def __call__(self, hooks, model_id, model, execution_device):
        free = torch.cuda.mem_get_info()[0]
        free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        needed = module_bytes(model) + self.extra.get(id(model), 0) + VRAM_RESERVE
        return [] if needed <= free else list(hooks)


def keep_weights_in_place():
    """
    diffusers 0.42 i 0.43 po policzeniu bloku kopiuje jego wagi z karty z powrotem do RAM. To dwa razy
    więcej przesyłania i tyle zajętego RAM, ile waży model. Od 0.44 wystarcza low_cpu_mem_usage=True:
    oryginał zostaje w RAM, a karta dostaje kopię. Tutaj starsze wersje dostają to samo.

    Obie metody mają już potrzebny kod, ale tylko w gałęzi dla strumieni CUDA (stream).
    """

    from diffusers.hooks.group_offloading import ModuleGroup

    if "keep_cpu_copies" in ModuleGroup.__init__.__code__.co_names or hasattr(ModuleGroup, "_flux3_in_place"):
        return

    def use_kept_copy(method):
        def wrapper(self):
            if self.stream is not None or self.offload_to_disk_path is not None:
                return method(self)
            self._to_cpu = lambda tensor, _: tensor.detach()  # wagi już są w RAM: sam odnośnik, bez kopii
            saved = self.record_stream
            self.stream, self.record_stream = "bez strumienia", True
            try:
                return method(self)
            finally:
                self.stream, self.record_stream = None, saved
        return wrapper

    ModuleGroup._init_cpu_param_dict = use_kept_copy(ModuleGroup._init_cpu_param_dict)
    ModuleGroup._offload_to_memory = use_kept_copy(ModuleGroup._offload_to_memory)
    ModuleGroup._flux3_in_place = True


def ram_needed(mode: Mode, plan, sizes):
    """
    Zwykły RAM zajmowany na stałe przez wagi (w bajtach). Wagi czytane wprost z plików się nie
    liczą, bo system może je w każdej chwili zwolnić i wczytać ponownie.
    """

    both = sizes["transformer"] + sizes["text_encoder"]
    if plan == "component" or (plan == "block" and mode.tag == "INT8"):
        return both  # cały model wraca z karty jako nowa kopia, a INT8 to zawsze nowe tensory
    if plan == "block" and mode.unpack_to:
        return sizes["transformer"]
    return 0


def apply_offload(libs, pipe, plan, device, activations, vae_decode):

    if plan == "none":
        pipe.to(device)
        return

    if plan == "component":
        manager = libs.ComponentsManager()
        for name in ("text_encoder", "transformer", "vae"):
            manager.add(name, getattr(pipe, name))
        manager.enable_auto_cpu_offload(
            device=device,
            offload_strategy=FitOrOffload({id(pipe.transformer): activations, id(pipe.vae): vae_decode}),
        )
        return

    keep_weights_in_place()
    # "mode_blocks" to słownik z listami bloków. Bez block_modules siedziałby cały na GPU.
    pipe.transformer.enable_group_offload(
        onload_device=torch.device(device),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        block_modules=["mode_blocks"],
        low_cpu_mem_usage=True,
    )
    libs.apply_group_offloading(
        pipe.text_encoder,
        onload_device=torch.device(device),
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        low_cpu_mem_usage=True,
    )
    pipe.vae.to(device)


OFFLOAD_LABELS = {
    "none": "brak (cały model na GPU)",
    "component": "całe modele na zmianę RAM/GPU, gdy brakuje VRAM",
    "block": "blokowy (na GPU tylko aktualny blok)",
    "cpu": "nie dotyczy (obliczenia na CPU)",
}


# ========================================================
# VAE
# ========================================================

def protect_vae_from_oom(vae, tile=1024):
    """
    VAE Tiling oraz ratunek na sam koniec: gdy przy dekodowaniu zabraknie VRAM, program
    zmniejsza kafelki i próbuje ponownie, zamiast tracić gotowy wynik wszystkich kroków.
    """

    vae.enable_tiling()
    while vae.tile_sample_min_size > tile:
        vae.tile_sample_min_size //= 2
        vae.tile_latent_min_size //= 2
    original_decode = vae.decode

    def decode(latents, *args, **kwargs):
        while True:
            try:
                return original_decode(latents, *args, **kwargs)
            except torch.OutOfMemoryError:
                if vae.tile_sample_min_size <= 256:
                    raise
                vae.tile_sample_min_size //= 2
                vae.tile_latent_min_size //= 2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"\n[VAE] Za mało VRAM, dekoduję kafelkami {vae.tile_sample_min_size} px.")

    vae.decode = decode


# ========================================================
# ŁADOWANIE
# ========================================================

def load_pipeline(libs, model_path, mode: Mode, dtype):
    """Potok bez prompt_upsamplera, z callbackiem postępu. Zwraca (potok, opis formatu wag)."""

    print("\nŁadowanie FLUX.3 bez prompt_upsampler...")

    try:
        base_pipe = libs.ModularPipeline.from_pretrained(model_path)
    except OSError as error:
        if Path(model_path).is_dir():
            raise
        raise download_error(model_path, error) from error
    blocks = base_pipe.blocks

    if "prompt_upsampler" in blocks.sub_blocks:
        blocks.sub_blocks.pop("prompt_upsampler")
        print(" -> Usunięto 9B prompt_upsampler z potoku.")

    loops = list(walk_denoise_loops(blocks, libs.LoopSequentialPipelineBlocks))
    if not loops:
        raise RuntimeError("Nie znaleziono pętli odszumiania.")
    for loop in loops:
        loop.sub_blocks["callback"] = make_callback_block(libs)
        loop.set_progress_bar_config(disable=True)  # zostaje jeden pasek postępu zamiast dwóch

    pipe = blocks.init_pipeline(model_path)
    dtypes = {"vae": torch.float32, "default": torch.bfloat16 if dtype == torch.float16 else dtype}

    if mode.variant:
        # Bez "transformer" na liście: inaczej wczytałby się też pełny BF16.
        names = [name for name in pipe.pretrained_component_names if name != "transformer"]
        pipe.load_components(names=names, dtype=dtypes)
        transformer, label = load_variant_transformer(libs, model_path, mode, dtype)
        pipe.update_components(transformer=transformer)
    else:
        pipe.load_components(dtype={**dtypes, "transformer": dtype})
        label = f"zwykłe wagi BF16 (diffusers), wczytane jako {str(dtype).removeprefix('torch.')}"

    missing = [
        name for name in ("text_encoder", "tokenizer", "vae", "transformer")
        if getattr(pipe, name, None) is None
    ]
    if missing:
        raise UserError(f"Nie wczytały się komponenty: {', '.join(missing)}. Powód jest w komunikacie powyżej.")

    return pipe, label


# ========================================================
# GENEROWANIE
# ========================================================

def generate(pipe, args, seed):

    from tqdm.auto import tqdm

    generator = torch.Generator(device="cpu").manual_seed(seed)

    with tqdm(
        total=args.steps,
        desc="Generating",
        unit="it",
        dynamic_ncols=True,
        smoothing=0.1,
        mininterval=0.1
    ) as progress:

        def progress_callback(pipeline, step_index, timestep, callback_kwargs):

            if not torch.isfinite(callback_kwargs["latents"]).all():
                raise UserError(
                    f"W kroku {step_index + 1} pojawiły się wartości NaN lub Inf, więc obraz byłby czarny. "
                    "Spróbuj bez --dtype fp16 albo w trybie domyślnym BF16."
                )

            delta = min(step_index + 1, args.steps) - progress.n
            if delta > 0:
                progress.update(delta)

            return callback_kwargs

        # no_grad zamiast inference_mode: offloading podmienia wagi w trakcie liczenia,
        # a tensorów z inference_mode nie wolno potem modyfikować.
        with torch.no_grad():
            result = pipe(
                prompt=args.prompt,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                generator=generator,
                callback_on_step_end=progress_callback,
                output="images",
            )

    return result[0]


def save_image(image, path, width, height):
    """Zapisuje PNG i sprawdza, czy na dysku jest naprawdę to, co miało powstać."""

    from PIL import Image

    if image.size != (width, height):
        raise RuntimeError(f"Obraz ma {image.size[0]}x{image.size[1]}, a miał mieć {width}x{height}.")
    if all(low == high for low, high in image.convert("RGB").getextrema()):
        print("[UWAGA] Obraz jest jednolitą plamą. Wynik jest prawie na pewno błędny.")

    image.save(path)

    with Image.open(path) as saved:
        saved.load()
        if saved.size != (width, height):
            raise RuntimeError(f"Zapisany plik {path} jest uszkodzony.")


# ========================================================
# RAPORT URUCHOMIENIA
# ========================================================

def base_report(gpu):

    total_ram, free_ram = ram_bytes()
    libraries = ", ".join(
        f"{name} {installed_version(name)}"
        for name in ("diffusers", "transformers", "accelerate", "torchao")
        if installed_version(name)
    )
    report = {
        "System operacyjny": system_name(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__ if torch is not None else "brak",
        "CUDA": (torch.version.cuda or "brak") if torch is not None else "brak",
        "Biblioteki": libraries or "brak",
        "GPU": gpu.name if gpu else "brak",
        "Compute capability": f"{gpu.capability[0]}.{gpu.capability[1]} ({gpu.architecture})" if gpu else "brak",
        "VRAM": f"{gpu.total / GIB:.2f} GB (wolne na starcie {gpu.free / GIB:.2f} GB)" if gpu else "brak",
        "RAM": f"{total_ram / GIB:.1f} GB (wolne na starcie {free_ram / GIB:.1f} GB)",
    }
    return report


def print_report(report):

    width = max(map(len, report))
    print("\n================ RAPORT URUCHOMIENIA ================")
    for name, value in report.items():
        print(f"{name:<{width}} : {value}")
    print("=====================================================")


def add_memory_peaks(report, device):

    if device == "cuda":
        report["Szczytowy VRAM"] = (
            f"{torch.cuda.max_memory_allocated() / GIB:.2f} GB przydzielone, "
            f"{torch.cuda.max_memory_reserved() / GIB:.2f} GB zarezerwowane"
        )
    peak = peak_process_ram()
    if peak:
        report["Szczytowy RAM programu"] = f"{peak / GIB:.2f} GB"


# ========================================================
# SELF-TEST
# ========================================================

def e4m3_reference():
    """Wszystkie 256 wartości FP8 E4M3 policzone z definicji bitów: 1 znak, 4 wykładnik, 3 mantysa."""

    values = []
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exponent, mantissa = (code >> 3) & 0xF, code & 0x7
        if exponent == 0xF and mantissa == 0x7:
            values.append(math.nan)
        elif exponent == 0:
            values.append(sign * mantissa / 8 * 2.0 ** -6)
        else:
            values.append(sign * (1 + mantissa / 8) * 2.0 ** (exponent - 7))
    return torch.tensor(values)


def e2m1_reference():
    """Wszystkie 16 wartości FP4 E2M1 policzone z definicji bitów: 1 znak, 2 wykładnik, 1 mantysa."""

    values = []
    for code in range(16):
        sign = -1.0 if code & 0x8 else 1.0
        exponent, mantissa = (code >> 1) & 0x3, code & 0x1
        magnitude = mantissa * 0.5 if exponent == 0 else (1 + mantissa / 2) * 2.0 ** (exponent - 1)
        values.append(sign * magnitude)
    return torch.tensor(values)


def decode_nvfp4_reference(weight, weight_scale, weight_scale_2):
    """
    Niezależny dekoder NVFP4 do porównań. Parzysty element siedzi w młodszych 4 bitach bajtu,
    a waga = E2M1 * skala bloku (E4M3, jedna na 16 wag) * skala globalna (FP32).
    """

    rows = weight.shape[0]
    codes = torch.stack([weight & 0x0F, weight >> 4], dim=-1).reshape(rows, -1)
    values = e2m1_reference()[codes.long()]
    block_scale = e4m3_reference()[weight_scale.view(torch.uint8).long()]
    return values * (block_scale * weight_scale_2).repeat_interleave(16, dim=1)


def relative_error(result, reference):
    result, reference = result.float().cpu(), reference.float().cpu()
    return ((result - reference).norm() / reference.norm()).item()


def self_test_numbers(gpu):
    """Testy liczbowe kwantyzacji na małych macierzach. Zwraca listę (stan, nazwa, opis)."""

    device = "cuda" if gpu else "cpu"
    dtype = torch.bfloat16 if gpu else torch.float32
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(256, 512, generator=generator) * 0.02
    inputs = torch.randn(64, 512, generator=generator)
    reference = inputs @ weight.T
    results = []

    def run(name, limit, test):
        try:
            error = test()
        except UserError as problem:
            results.append(("POMINIĘTO", name, str(problem)))
        except Exception as problem:  # noqa: BLE001  self-test ma opisać awarię, a nie się na niej wywrócić
            results.append(("BŁĄD", name, f"{type(problem).__name__}: {str(problem).splitlines()[0]}"))
        else:
            state = "OK" if error <= limit else "BŁĄD"
            results.append((state, name, f"błąd {error:.3%} (limit {limit:.1%})"))

    def int8():
        config = int8_config()
        layer = torch.nn.Linear(512, 256, bias=False)
        layer.weight = torch.nn.Parameter(weight.to(dtype), requires_grad=False)
        quantize_layer_int8(layer, config, device, device)
        return relative_error(layer(inputs.to(device, dtype)), reference)

    def fp8_codes():
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        return 0.0 if torch.equal(codes.nan_to_num(-1), e4m3_reference().nan_to_num(-1)) else 1.0

    def bfl_layer(kind):
        from diffusers.quantizers.bfl import utils as bfl
        if kind == "fp8r":
            layer = bfl.BFLFP8RLinear(512, 256, bias=False, compute_dtype=dtype)
            layer.weight.data, layer.weight_scale = bfl.quantize_fp8r(weight)
        else:
            layer = bfl.BFLNVFP4Linear(512, 256, bias=False, compute_dtype=dtype)
            layer.weight.data, layer.weight_scale, layer.weight_scale_2 = bfl.quantize_nvfp4(weight)
            layer.input_scale = inputs.abs().amax() / (448.0 * 6.0)
        return relative_error(layer.to(device)(inputs.to(device, dtype)), reference)

    def nvfp4_decoder():
        from diffusers.quantizers.bfl.utils import dequantize_nvfp4
        packed = torch.randint(0, 256, (32, 256), dtype=torch.uint8, generator=generator)
        scales = torch.randint(1, 0x7F, (32, 32), dtype=torch.uint8, generator=generator).view(torch.float8_e4m3fn)
        global_scale = torch.tensor(3.7e-4)
        ours = decode_nvfp4_reference(packed, scales, global_scale)
        return relative_error(dequantize_nvfp4(packed, scales, global_scale), ours)

    run(f"INT8 na {device}", 0.03, int8)
    run("FP8 E4M3: 256 kodów zgodnych z definicją", 0.0, fp8_codes)
    if find_spec("diffusers") is not None:
        native_fp8 = "natywnie" if gpu and gpu.has_fp8 else "z dekwantyzacją"
        run(f"FP8 {native_fp8} na {device}", 0.06, lambda: bfl_layer("fp8r"))
        run("NVFP4: dekoder zgodny z definicją", 1e-6, nvfp4_decoder)
        run(f"NVFP4 na {device}", 0.25, lambda: bfl_layer("nvfp4"))
    return results


def self_test_model(model, gpu):
    """Czy w lokalnym katalogu jest komplet plików i czy mają właściwy format."""

    root = Path(model).expanduser()
    if not root.is_dir():
        if looks_like_path(model):
            return [("BŁĄD", "Pliki modelu", f"nie ma katalogu {model}")]
        return [("POMINIĘTO", "Pliki modelu", f"{model} to repozytorium w sieci, nic nie pobieram")]

    results, ready = [], []
    for tag in ("BF16", "FP8", "NVFP4"):
        mode = MODES[tag]
        missing = missing_model_files(root, mode)
        name = f"Pliki trybu {tag}" + (" i INT8" if tag == "BF16" else "")
        if missing:
            results.append(("POMINIĘTO", name, f"brakuje: {', '.join(missing)}"))
            continue
        if mode.variant:
            try:
                info = inspect_checkpoint(root / "variants" / mode.variant / "model.safetensors")
            except UserError as problem:
                results.append(("BŁĄD", name, str(problem)))
                continue
            if info.kind != mode.kind:
                results.append(("BŁĄD", name, f"zły format: {info.label}"))
                continue
            results.append(("OK", name, info.label))
        else:
            results.append(("OK", name, "komplet"))
        ready.append(tag)

    if not ready:
        results.append(("BŁĄD", "Pliki modelu", f"żaden tryb nie ma kompletu plików w {root}"))
    return results


def mode_table(gpu, width, height):
    """Co zadziała na tej karcie: tryb, przewidywany offload i sposób liczenia."""

    rows = []
    for tag, mode in MODES.items():
        if tag == "FP32":
            continue
        base = {"NVFP4_DEQUANT_BF16": "BF16", "NVFP4_DEQUANT_FP32": "FP32"}.get(tag, tag)
        sizes = {
            "transformer": int(MODEL_GIB["transformer"][base] * GIB),
            "text_encoder": int(MODEL_GIB["text_encoder"]["INT8" if tag == "INT8" else "BF16"] * GIB),
            "vae": int(MODEL_GIB["vae"] * GIB),
        }
        activations = estimate_activations(mode, gpu, width, height)
        vae_decode = vae_decode_bytes(width, height, choose_vae_tile(width, height, sizes["vae"], gpu.free))
        plan = choose_offload(sizes, activations, vae_decode, gpu.free)
        fits = plan != "block" or block_peak(sizes, activations, vae_decode) + VRAM_RESERVE <= gpu.free
        rows.append((tag, OFFLOAD_LABELS[plan] if fits else "za mało VRAM", precision_note(mode, gpu, "BF16")))
    return rows


def block_peak(sizes, activations, vae_decode):
    """Szczyt VRAM w trybie blokowym: jeden blok i warstwy wspólne (ok. 9% transformera), VAE i obliczenia."""
    return max(0.09 * sizes["transformer"] + activations, vae_decode) + sizes["vae"]


def run_self_test(args):

    print("\n=== SELF-TEST FLUX.3 (bez generowania obrazu) ===")
    results = []

    def show(state, name, detail):
        results.append(state)
        print(f"[{state}] {name}: {detail}")

    show("OK", "System", f"{system_name()}, Python {platform.python_version()}")
    if sys.version_info < MIN_PYTHON:
        show("BŁĄD", "Python", f"potrzebny jest Python {'.'.join(map(str, MIN_PYTHON))} lub nowszy")

    total_ram, free_ram = ram_bytes()
    show("OK", "RAM", f"{total_ram / GIB:.1f} GB, wolne {free_ram / GIB:.1f} GB")

    ram_path, ram_info = find_ramdisk(args.ramdisk)
    show("OK", "RAMDisk", ram_info if ram_path else f"{ram_info}; program użyje zwykłego katalogu")

    for package, minimum in MIN_VERSIONS.items():
        problem = check_library(package, minimum)
        show("BŁĄD" if problem else "OK", package, problem or installed_version(package))
    problem = check_library("torchao", MIN_TORCHAO)
    show("UWAGA" if problem else "OK", "torchao (tylko dla INT8)", problem or installed_version("torchao"))

    if torch is None:
        print("\nWynik: bez PyTorch nie da się sprawdzić niczego więcej.")
        return 1

    gpu = None
    try:
        gpu = detect_gpu()
    except UserError as problem:
        show("BŁĄD", "GPU", str(problem))
    else:
        if gpu is None:
            show("UWAGA", "GPU", explain_missing_cuda())
        else:
            show(
                "OK", "GPU",
                f"{gpu.name}, compute capability {gpu.capability[0]}.{gpu.capability[1]} ({gpu.architecture}), "
                f"VRAM {gpu.total / GIB:.2f} GB, wolne {gpu.free / GIB:.2f} GB"
            )
            yes_no = {True: "tak", False: "nie"}
            show(
                "OK", "Formaty liczone natywnie",
                f"BF16 {yes_no[gpu.has_bf16]}, FP8 {yes_no[gpu.has_fp8]}, NVFP4 {yes_no[gpu.has_nvfp4]}"
            )

    for row in self_test_numbers(gpu):
        show(*row)
    for row in self_test_model(args.model, gpu):
        show(*row)

    if gpu is not None:
        print(f"\nTryby na tej karcie przy {args.width}x{args.height} (szacunek):")
        for tag, plan, note in mode_table(gpu, args.width, args.height):
            print(f"  {tag:<20} offload: {plan}; {note}")

    failed = results.count("BŁĄD")
    print(f"\nWynik: {results.count('OK')} OK, {results.count('UWAGA')} uwag, "
          f"{results.count('POMINIĘTO')} pominiętych, {failed} błędów.")
    return 1 if failed else 0


# ========================================================
# PROGRAM GŁÓWNY
# ========================================================

def run_generation(args, report):

    check_image_settings(args.width, args.height, args.steps)

    # SEED

    seed = (
        args.seed
        if args.seed is not None
        else int.from_bytes(os.urandom(4), "big")
    )

    # Urządzenie, tryb i typ danych

    gpu = detect_gpu()
    device = "cuda" if gpu else "cpu"
    mode = choose_mode(args, device)

    if device == "cpu":
        dtype = torch.float32
    else:
        dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    if mode.tag == "INT8" and dtype == torch.float16:
        print("[UWAGA] INT8 w FP16 przepełnia się przy sumowaniu, więc liczę w BF16.")
        dtype = torch.bfloat16
    if mode.unpack_to == "bf16":
        dtype = torch.bfloat16
    dtype_name = {torch.float32: "FP32", torch.bfloat16: "BF16", torch.float16: "FP16"}[dtype]

    if gpu:
        torch.cuda.reset_peak_memory_stats()
        if not gpu.has_bf16:
            use_fp16_attention()

    report.update(base_report(gpu))

    # ====================================================
    # INFORMACJE
    # ====================================================

    print("\n=== FLUX.3 IMAGE KLEIN (UNIVERSAL) ===")
    print(f"PyTorch: {torch.__version__} | Device: {device}")
    if gpu:
        print(f"GPU: {gpu.name} ({gpu.total / GIB:.2f} GB VRAM)")
    else:
        print(f"[UWAGA] Liczę na CPU, to potrwa bardzo długo. {explain_missing_cuda()}")
    print(f"Tryb: {mode.tag} | {precision_note(mode, gpu, dtype_name)}")
    print(f"Rozdzielczość: {args.width}x{args.height} | Kroki: {args.steps} | SEED: {seed}")
    print(f"\nPrompt:\n{args.prompt}\n")
    print_hardware_notes(mode, gpu, dtype_name)

    # ====================================================
    # 1. PRZYGOTOWANIE MODELU
    # ====================================================

    if mode.tag == "INT8":
        int8_config()  # brak torchao zgłaszamy od razu, a nie po wczytaniu 20 GB
    if mode.tag == "NVFP4" and gpu and gpu.has_nvfp4 and find_spec("flashinfer") is not None:
        check_flashinfer()

    model_path = stage_model_to_ramdisk(args.model, args.ramdisk, mode)
    report["Model"] = model_path

    if Path(model_path).is_dir():
        missing = missing_model_files(Path(model_path), mode)
        if missing:
            raise UserError(
                f"W {model_path} brakuje plików dla trybu {mode.tag}: {', '.join(missing)}\n"
                f"Pobierz je poleceniem:\n  {download_command(mode, model_path)}"
            )

    # ====================================================
    # 2. ŁADOWANIE MODELU
    # ====================================================

    start_load = time.time()
    libs = import_libraries()
    pipe, checkpoint_label = load_pipeline(libs, model_path, mode, dtype)
    report["Format checkpointu"] = checkpoint_label
    report["Tryb precyzji"] = f"{mode.tag}: {precision_note(mode, gpu, dtype_name)}"

    if not getattr(pipe.transformer.config, "flow_map", True) and args.steps == STEPS:
        print("[UWAGA] To model bazowy (niedestylowany). Zalecane jest --steps 50.")

    freed = drop_unused_modules(pipe)
    if freed:
        print(f" -> Pominięto części nieużywane w trybie tekst -> obraz ({freed / GIB:.1f} GB).")

    # ====================================================
    # 3. WYBÓR OFFLOADINGU
    # ====================================================

    plan, vae_tile = "cpu", 1024
    activations = estimate_activations(mode, gpu, args.width, args.height, text_token_count(args.prompt))
    vae_decode = 0

    if device == "cuda":
        sizes = {
            name: planned_bytes(getattr(pipe, name), mode, name)
            for name in ("transformer", "text_encoder", "vae")
        }
        vae_tile = choose_vae_tile(args.width, args.height, sizes["vae"], gpu.free)
        vae_decode = vae_decode_bytes(args.width, args.height, vae_tile)
        if vae_tile < 1024:
            print(f"[Pamięć] Mało wolnego VRAM: VAE będzie dekodować kafelkami {vae_tile} px zamiast 1024 px.")
        free_ram = ram_bytes()[1] or math.inf

        def fits_in_ram(candidate):
            needed = ram_needed(mode, candidate, sizes)
            return needed == 0 or needed + RAM_RESERVE <= free_ram

        plan = args.offload
        if plan == "auto":
            plan = choose_offload(sizes, activations, vae_decode, gpu.free, force_cpu=args.cpu)
            if plan != "none" and not args.cpu:
                whole = sum(sizes.values()) + max(activations, vae_decode) + VRAM_RESERVE
                print(
                    f"[Pamięć] Całość na karcie wymagałaby ok. {whole / GIB:.1f} GB VRAM, "
                    f"a wolne jest {gpu.free / GIB:.1f} GB. Włączam CPU offload."
                )
            if plan == "component" and not fits_in_ram(plan) and fits_in_ram("block"):
                print("[Pamięć] Za mało wolnego RAM, żeby odkładać do niego całe modele. Wybieram offload blokowy.")
                plan = "block"
        if plan == "block" and block_peak(sizes, activations, vae_decode) + VRAM_RESERVE > gpu.free:
            print(
                f"[UWAGA] {args.width}x{args.height} potrzebuje ok. "
                f"{(block_peak(sizes, activations, vae_decode) + VRAM_RESERVE) / GIB:.1f} GB VRAM nawet "
                "z offloadingiem blokowym. Może zabraknąć pamięci: zmniejsz --width i --height."
            )
        print(f"[Pamięć] Offloading: {OFFLOAD_LABELS[plan]}.")

        if not fits_in_ram(plan):
            tip = "-FP8 lub tryb domyślny, oba z --offload block" if plan == "block" else "--offload block"
            print(
                f"[UWAGA] Ten tryb potrzebuje ok. {(ram_needed(mode, plan, sizes) + RAM_RESERVE) / GIB:.0f} GB "
                f"wolnego RAM, a jest {free_ram / GIB:.0f} GB. Mniej RAM zużywa {tip}."
            )
    report["Offloading"] = OFFLOAD_LABELS[plan]

    # ====================================================
    # 4. KWANTYZACJA INT8 LUB DEKWANTYZACJA NVFP4
    # ====================================================

    keep_on = device if plan == "none" else "cpu"

    if mode.tag == "INT8":
        apply_int8_quantization(pipe, device, keep_on)

    if mode.unpack_to:
        started = time.time()
        if plan == "none":
            pipe.transformer.to(device)
        count = dequantize_transformer(pipe.transformer)
        print(f"[{mode.tag}] Rozpakowano warstwy: {count}, w {time.time() - started:.1f} s.")

    # ====================================================
    # 5. ROZMIESZCZENIE NA GPU I VAE TILING
    # ====================================================

    if device == "cuda":
        apply_offload(libs, pipe, plan, device, activations, vae_decode)
    protect_vae_from_oom(pipe.vae, vae_tile)

    load_time = time.time() - start_load
    report["Czas ładowania"] = f"{load_time:.1f} s"
    print(f"Model gotowy w {load_time:.1f} s.")

    # ====================================================
    # 6. GENEROWANIE I ZAPIS OBRAZU
    # ====================================================

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    offload_tag = {"cpu": "CPU", "none": "GPU"}.get(plan, "CPUoffload")
    output_path = Path(
        f"flux3_{mode.tag}_{offload_tag}_"
        f"{args.width}x{args.height}_{seed}_{timestamp}.png"
    ).resolve()

    report["Obraz"] = f"{args.width}x{args.height}, kroki: {args.steps}, SEED {seed}"
    print("\nGenerowanie obrazu...")

    start_gen = time.time()
    try:
        image = generate(pipe, args, seed)
    finally:
        report["Czas generowania"] = f"{time.time() - start_gen:.1f} s"
        add_memory_peaks(report, device)

    save_image(image, output_path, args.width, args.height)
    report["Plik"] = str(output_path)
    print(f"\nZapisano: {output_path}")


def out_of_memory_help(args, report):

    tips = []
    if report.get("Offloading") != OFFLOAD_LABELS["block"]:
        tips.append("dodaj --offload block")
    if max(args.width, args.height) > 512:
        tips.append(
            f"zmniejsz obraz, np. --width {max(512, args.width // 32 * 16)} --height {max(512, args.height // 32 * 16)}"
        )
    tips.append("zamknij inne programy używające karty (przeglądarka, gry)")
    return "Zabrakło pamięci VRAM. Spróbuj:\n" + "\n".join(f"  - {tip}" for tip in tips)


def is_out_of_ram(error):
    """PyTorch zgłasza brak zwykłego RAM jako RuntimeError, inaczej w Windows i inaczej w Linuksie."""
    text = str(error)
    return isinstance(error, MemoryError) or "not enough memory" in text or "can't allocate memory" in text


def main(argv=None):
    """Kody wyjścia: 0 = obraz gotowy, 1 = self-test z błędami, 2 = problem do naprawienia, 3 = brak pamięci."""

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # stara konsola Windows nie zna wszystkich znaków

    args = parse_args(argv)

    if args.self_test:
        return run_self_test(args)

    if torch is None:
        print("[BŁĄD] Brak PyTorch. Uruchom z --self-test, aby zobaczyć, czego brakuje.")
        return 2

    report = {}
    try:
        run_generation(args, report)
        code = 0
    except UserError as error:
        print(f"\n[BŁĄD] {error}")
        report["Wynik"] = "BŁĄD: " + str(error).splitlines()[0]
        code = 2
    except torch.OutOfMemoryError as error:
        print(f"\n[BŁĄD] {out_of_memory_help(args, report)}\nSzczegóły: {str(error).splitlines()[0]}")
        report["Wynik"] = "BŁĄD: za mało VRAM"
        code = 3
    except (MemoryError, RuntimeError) as error:
        if not is_out_of_ram(error):
            raise
        print("\n[BŁĄD] Zabrakło zwykłej pamięci RAM. Zamknij inne programy albo użyj -FP8 --offload block.")
        report["Wynik"] = "BŁĄD: za mało RAM"
        code = 3

    if len(report) > 1:
        print_report(report)
    return code


# ========================================================
# START
# ========================================================

if __name__ == "__main__":
    sys.exit(main())
