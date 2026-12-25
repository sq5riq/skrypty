# Flux3 / RTX A2000 6GB / >64 RAM / RAMDrive

Uruchamianie modelu **FLUX.3 (`black-forest-labs/flux-3-image-klein`)** na systemie Windows w całkowicie izolowanym środowisku umieszczonym w pamięci RAM (**RAMDrive**). Rozwiązanie zaprojektowane pod stację roboczą z dużą ilością pamięci operacyjnej.

## Dlaczego RAMDrive?
* **Zero zużycia dysku SSD:** Środowisko wirtualne Pythona (`flux3`), pamięć podręczna instalatora (`uv`), cache Hugging Face oraz wagi modelu są przechowywane wyłącznie w ulotnej pamięci RAM (`R:\`).
* **Maksymalna szybkość ładowania:** Odczyt kilkudziesięciogigabajtowego modelu oraz kwantyzacja wag do `INT8` odbywają się bezpośrednio z pamięci RAM.

---

## 1. Przygotowanie RAMDrive (OSFMount)

1. Uruchom program **OSFMount** jako administrator.
2. Kliknij **Mount new...** i wybierz opcję **Empty RAM drive**.
3. Ustaw rozmiar dysku (**Drive size**): minimum **40 GB**.
4. W sekcji **Drive emulation** wybierz **Physical Drive Emulation**, a następnie kliknij **Mount**.
```powershell
# lub punkt 1 do 4 w PowerShell w trybie administratora
& 'C:\Program Files\OSFMount\OSFMount.com' -a -t vm -o physical -s 40G
```
5. Otwórz systemowe narzędzie **Zarządzanie dyskami** (*Disk Management*), potwierdź **Inicjowanie dysku** klikając **OK**.
6. Kliknij prawym przyciskiem myszy na nowo utworzonym, nieprzydzielonym obszarze dysku i wybierz **Nowy wolumin prosty...**
7. Przypisz literę dysku **R:** oraz sformatuj go w systemie plików **NTFS**.

---

## 2. Konfiguracja środowiska na dysku `R:\`

Otwórz **PowerShell** i wklej poniższe polecenia, aby przejść na RAM-dysk oraz przekierować na niego wszystkie pliki tymczasowe, cache i instalację:

```powershell
# Przejście na RAM-dysk R:\ i utworzenie folderu tymczasowego
R:
New-Item -ItemType Directory -Force -Path "R:\temp" | Out-Null

# Zezwolenie na uruchamianie skryptów w bieżącej sesji
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Przekierowanie zmiennych środowiskowych na RAM-dysk R:\
$env:UV_INSTALL_DIR = "R:\uv-bin"
$env:UV_CACHE_DIR = "R:\uv-cache"
$env:TMP = "R:\temp"
$env:TEMP = "R:\temp"
$env:HF_HOME = "R:\hf_cache"
```

---

## 3. Instalacja `uv` oraz środowiska wirtualnego

Zainstaluj menedżer pakietów `uv` bezpośrednio na RAM-dysku i utwórz środowisko Pythona:

```powershell
# Instalacja uv
pip install --target R:\uv-bin uv
$env:Path = "R:\uv-bin\bin;$env:Path"

# Utworzenie i aktywacja środowiska wirtualnego
uv venv R:\flux3
R:\flux3\Scripts\Activate.ps1
```
*(Po aktywacji przed znakiem zachęty w konsoli pojawi się `(flux3) PS R:\>`).*

---

## 4. Instalacja pakietów (CUDA + Diffusers)

W aktywnym środowisku `(flux3)` zainstaluj wszystkie wymagane zależności dla karty **RTX A2000 6 GB**:

```powershell
# 1. Biblioteki ekosystemu Hugging Face
uv pip install transformers accelerate tqdm huggingface_hub sentencepiece protobuf

# 2. PyTorch z obsługą CUDA 12.8 (NVIDIA RTX A2000)
$pt_url = "https://download." + "pytorch.org" + "/whl/cu128"
uv pip install torch torchvision --reinstall --index-url $pt_url

# 3. Najnowsza wersja diffusers z GitHuba (obsługa ModularPipeline / FLUX.3)
$diff_repo = "git+https://github.com" + "/huggingface/diffusers.git"
uv pip install $diff_repo

# 4. Weryfikacja wykrywania karty graficznej
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

## 5. Logowanie do Hugging Face i pobranie modelu

Zaloguj się za pomocą swojego tokena dostępu (**Read** token z konta Hugging Face), a następnie pobierz bazowe wagi modelu na RAM-dysk (wykluczając folder `variants/`, który zawiera dodatkowe 11,5 GB pre-kwantyzowanych wariantów):

```powershell
# Logowanie
hf auth login

# Pobranie bazowego modelu (31,8 GB zamiast 43,3 GB) na dysk R:\
hf download black-forest-labs/flux-3-image-klein --exclude "variants/*" --local-dir R:\FLUX3
```

---

## 6. Pobranie skryptu i uruchomienie generowania (`flux3.py`)

Pobierz skrypt bezpośrednio z repozytorium na RAM-dysk (`R:\flux3.py`) wraz z automatyczną zmianą domyślnej rozdzielczości z `2048x2048` na `512x512` (pod kartę graficzną 6 GB VRAM):

```powershell
# Pobranie skryptu i ustawienie rozdzielczości 512x512 (Y, ENTER)
$script_url = "https://raw." + "githubusercontent.com" + "/sq5riq/skrypty/main/ai-informatyk/colab_GPU/flux3_2048_ramdisk.py"
(Invoke-WebRequest -Uri $script_url).Content -replace "WIDTH, HEIGHT = 2048, 2048", "WIDTH, HEIGHT = 512, 512" | Set-Content -Path "R:\flux3.py" -Encoding UTF8
```

Następnie przejdź do folderu na dysku SSD, w którym mają zapisywać się wygenerowane obrazy (np. na Pulpit), i uruchom generator z kwantyzacją `--int8` oraz zrzucaniem warstw do RAM (`--cpu`):

```powershell
# Przejście na Pulpit (aby wygenerowane obrazy .png zapisały się na stałym dysku, a nie w RAM)
cd $HOME\Desktop

# Uruchomienie generowania
python R:\flux3.py --model R:\FLUX3 --int8 --cpu
```

*(Opcjonalnie z własnym opisem i stałym ziarnem losowości)*:
```powershell
python R:\flux3.py --model R:\FLUX3 --int8 --cpu --seed 42 --prompt "Cyberpunk street at night, photorealistic, 8k"
```

## 7. Google Colab G4: wariant NVFP4 (jeszcze nieprzetestowany) lub karty NVIDIA RTX50 (Blackwell)

### Pobieranie wag w NVFP4 do RAMDisku

W komórce notebooka Colab:
```bash
!hf download black-forest-labs/flux-3-image-klein \
  --include "variants/nvfp4/*" \
  --exclude "transformer/*" "prompt_upsampler/*" "variants/fp8r/*" \
  --local-dir /mnt/ramdisk/FLUX3
!python flux3.py --model /mnt/ramdisk/FLUX3 --ramdisk /mnt/ramdisk --nvfp4 --cpu
```
