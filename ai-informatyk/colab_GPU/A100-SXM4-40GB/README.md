# FLUX.3 Image Klein (Google Colab + RAMDisk)

Minimalistyczna instrukcja uruchamiania modelu `black-forest-labs/flux-3-image-klein` w rozdzielczości **2048x2048** w środowisku Google Colab z wykorzystaniem RAMDisku (omija wolny dysk wirtualny i przyspiesza ładowanie wag).

🎥 **Przebieg uruchomienia:** [Zobacz film na YouTube: test FLUX3 na Colab A100 40GB](https://www.youtube.com/watch?v=3TWaaSdOyPo)  

---

## Wymagania wstępne

1. **Środowisko Colab:** Środowisko wykonawcze z GPU (zalecane A100 lub L4/T4 z włączonym trybem `-INT8` lub `--cpu`).
2. **Klucz Hugging Face:**
   * Na swoim koncie w Hugging Face wygeneruj token dostępu typu **Read**.
   * W Google Colab otwórz zakładkę **Sekrety** (ikona klucza po lewej stronie).
   * Dodaj nowy sekret o nazwie `HF_TOKEN`, wklej wygenerowany klucz i włącz dostęp dla notatnika.

---

## Uruchomienie krok po kroku (kolejne komórki w Colab)

### 1. Utworzenie RAMDisku (30 GB)
```bash
!mkdir -p /mnt/ramdisk && mount -t tmpfs -o size=30G tmpfs /mnt/ramdisk
```

### 2. Logowanie do Hugging Face
```python
import os
from google.colab import userdata
from huggingface_hub import login

token = userdata.get("HF_TOKEN")
if not token:
    raise RuntimeError("Brak HF_TOKEN w sekretach Colab!")

os.environ["HF_TOKEN"] = token
login(token=token, add_to_git_credential=False)
print("Logowanie do Hugging Face zakończone.")
```

### 3. Pobranie modelu bezpośrednio do pamięci RAM
```bash
!hf download black-forest-labs/flux-3-image-klein \
  --exclude "variants/*" \
  --local-dir /mnt/ramdisk/FLUX3
```

### 4. Pobranie skryptu generującego
```bash
!wget -q -O flux3_2048_ramdisk.py "https://raw.githubusercontent.com/sq5riq/skrypty/refs/heads/main/ai-informatyk/colab_GPU/flux3_2048_ramdisk.py"
```

### 5. Generowanie obrazów (przykłady)

*Uwaga: Parametr `--ramdisk none` wyłącza wewnętrzne kopiowanie przez skrypt, ponieważ model został już pobrany bezpośrednio do `/mnt/ramdisk/FLUX3` w kroku 3.*

**Domyślny prompt (BF16 oraz INT8):**
```bash
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 42
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none -INT8 --seed 42
```

**Własne prompty (porównanie pełnej precyzji i kwantyzacji INT8):**
```bash
# Przykład 1: Filiżanka espresso
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 --prompt "A weathered ceramic espresso cup with rising steam, close-up on a dark oak café counter. Morning sunlight from a side window casts long diagonal shadows, shallow depth of field, 50mm lens look, realistic glaze and wood grain."
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 -INT8 --prompt "A weathered ceramic espresso cup with rising steam, close-up on a dark oak café counter. Morning sunlight from a side window casts long diagonal shadows, shallow depth of field, 50mm lens look, realistic glaze and wood grain."

# Przykład 2: Szklany kubek
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 --prompt "Replace the white ceramic cup with a clear glass mug of black coffee, keeping its size and spot. Keep the table, background, lighting, and shadows unchanged."
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 -INT8 --prompt "Replace the white ceramic cup with a clear glass mug of black coffee, keeping its size and spot. Keep the table, background, lighting, and shadows unchanged."

# Przykład 3: Łódź na wodzie
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 --prompt "Locked-off medium shot. A slow breeze ripples the water across the reflection, the tied skiff rocks lightly, soft clouds drift. Audio: faint lapping water, distant gull, no music."
!python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 --ramdisk none --seed 0 -INT8 --prompt "Locked-off medium shot. A slow breeze ripples the water across the reflection, the tied skiff rocks lightly, soft clouds drift. Audio: faint lapping water, distant gull, no music."
```

### 6. Spakowanie i pobranie wygenerowanych obrazów
```python
import glob
from google.colab import files

# Pakuje wszystkie pliki flux3_*.png do jednego archiwum obrazy_flux3.zip
!zip -q obrazy_flux3.zip flux3_*.png

# Pobiera archiwum na Twój komputer
files.download("obrazy_flux3.zip")
```

---

## Parametry skryptu

* `--model` – ścieżka do lokalnego katalogu z modelem lub nazwa repozytorium HF.
* `--ramdisk` – ścieżka do RAMDisku (ustaw `none`, jeśli model już tam jest).
* `--int8` / `-INT8` – włącza kwantyzację wag (wymaga biblioteki `torchao`, oszczędza ok. 50% VRAM/RAM).
* `--cpu` / `-cpu` – wymusza *CPU offload* przy mniejszej ilości pamięci VRAM.
* `--seed` – ziarno generatora (domyślnie losowe).
* `--prompt` – własny opis obrazu do wygenerowania.


