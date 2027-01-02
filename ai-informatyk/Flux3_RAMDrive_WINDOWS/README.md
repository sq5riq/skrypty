# Flux3 / RTX A2000 6GB / >64 RAM / RAMDrive (wersja 2)
rozbudowana wersja https://github.com/sq5riq/skrypty/tree/main/ai-informatyk/colab_GPU

---

Uruchamianie modelu **FLUX.3 (`black-forest-labs/flux-3-image-klein`)** na systemie Windows w całkowicie izolowanym środowisku umieszczonym w pamięci RAM (**RAMDrive**). Rozwiązanie zaprojektowane pod stację roboczą z dużą ilością pamięci operacyjnej.

## Dlaczego RAMDrive?
* **Zero zużycia dysku SSD:** Środowisko wirtualne Pythona (`flux3`), pamięć podręczna instalatora (`uv`), cache Hugging Face oraz wagi modelu są przechowywane wyłącznie w ulotnej pamięci RAM (`R:\`).
* **Maksymalna szybkość ładowania:** Odczyt modelu oraz kwantyzacja wag do `INT8` odbywają się bezpośrednio z pamięci RAM.

---

## 1. Przygotowanie RAMDrive (OSFMount)

1. Uruchom program **OSFMount** jako administrator.
2. Kliknij **Mount new...** i wybierz opcję **Empty RAM drive**.
3. Ustaw rozmiar dysku (**Drive size**): minimum **40 GB**.
4. W sekcji **Drive emulation** wybierz **Physical Drive Emulation**, a następnie kliknij **Mount**.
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

Zainstaluj menedżer pakietów `uv` bezpośrednio na RAM-dysku i utwórz środowisko Pythona (3.11 lub nowszy):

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

W aktywnym środowisku `(flux3)` zainstaluj wszystkie wymagane zależności dla karty; test był wykonywany na **RTX A2000 6 GB**:

```powershell
# 1. Biblioteki ekosystemu Hugging Face
uv pip install transformers accelerate tqdm huggingface_hub sentencepiece protobuf

# 2. PyTorch z obsługą CUDA 12.8 (NVIDIA RTX A2000)
$pt_url = "https://download." + "pytorch.org" + "/whl/cu128"
uv pip install torch torchvision --reinstall --index-url $pt_url

# 3. diffusers z obsługą ModularPipeline / FLUX.3 (od wersji 0.42 wystarcza zwykłe wydanie)
uv pip install -U "diffusers>=0.42"

# 4. NOWE: torchao, bez którego --int8 nie działa
uv pip install -U "torchao>=0.16"

# 5. Weryfikacja wykrywania karty graficznej
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

## 5. Logowanie do Hugging Face i pobranie modelu

Zaakceptuj licencję na stronie modelu, zaloguj się za pomocą swojego tokena dostępu (**Read** token z konta Hugging Face), a następnie pobierz wagi modelu na RAM-dysk:

```powershell
# Logowanie
hf auth login

# BF16 i INT8: tylko potrzebne pliki (20,3 GB)
hf download black-forest-labs/flux-3-image-klein --include "transformer/*" --include "text_encoder/*" --include "vae/*" --include "modular_model_index.json" --local-dir R:\FLUX3
```

Zamiast tego możesz pobrać gotowy wariant FP8 (ok. 15,5 GB):
```powershell
hf download black-forest-labs/flux-3-image-klein --include "variants/fp8r/*" --include "transformer/config.json" --include "text_encoder/*" --include "vae/*" --include "modular_model_index.json" --local-dir R:\FLUX3
```

---

## 6. Pobranie skryptu

```powershell
$script_url = "https://raw." + "githubusercontent.com" + "/sq5riq/skrypty/main/ai-informatyk/Flux3_RAMDrive_WINDOWS/flux3_ramdisk_v2.py"
Invoke-WebRequest -Uri $script_url -OutFile "R:\flux3_ramdisk_v2.py"
```

---

## 7. Sprawdzenie i uruchomienie generowania

Przejdź do folderu na dysku SSD, w którym mają zapisywać się wygenerowane obrazy (np. na Pulpit):

```powershell
# Przejście na Pulpit (aby wygenerowane obrazy .png zapisały się na stałym dysku, a nie w RAM)
cd $HOME\Desktop

# Sprawdzenie karty, bibliotek i plików modelu, bez generowania obrazu
python R:\flux3_ramdisk_v2.py --self-test --model R:\FLUX3

# Pierwszy obraz: mały, z kwantyzacją INT8
python R:\flux3_ramdisk_v2.py --model R:\FLUX3 --int8 --cpu --width 512 --height 512
```

Pozostałe tryby:
```powershell
# Bez kwantyzacji (najlepsza jakość, najwięcej danych do przesłania); domyślnie 1024x1024
python.exe R:\flux3_ramdisk_v2.py --model R:\flux3  --prompt "$text"
# Gotowe wagi FP8 (po pobraniu wariantu fp8r); domyślny prompt 
python R:\flux3_ramdisk_v2.py --model R:\FLUX3 --fp8 --width 512 --height 512
# konwersja w locie do INT8; opcjonalnie z własnym opisem i stałym ziarnem losowości
python R:\flux3_ramdisk_v2.py --model R:\FLUX3 --int8 --cpu --seed 42 --prompt "Cyberpunk street at night, photorealistic, 8k"
# **Wagi NVFP4 (automatyczna konwersja w locie do BF16 przy braku wsparcia sprzętowego)**
$text = "A weathered ceramic espresso cup with rising steam, close-up on a dark oak café counter. Morning sunlight from a side window casts long diagonal shadows, shallow depth of field, 50mm lens look, realistic glaze and wood grain."
python.exe .\flux3_ramdisk_v2.py --ramdisk none --model R:\flux3 --nvfp4-dequant-bf16 --width 1024 --height 1024 --seed 0 --prompt "$text"

```
## 8. Underclocking rdzenia GPU
**Ograniczenie VRAM**: Gdy rozmiar modelu przekracza pamięć GPU, następuje automatycznie włączenie trybu **offloading do RAM po PCIe**, co powoduje spadek wydajności o rząd wielkości. Zalecany jest wtedy **underclocking rdzenia GPU** przy pozostawieniu maksymalnego taktowania pamięci VRAM. 


## 8. Underclocking rdzenia GPU

> [!WARNING]
> Pomimo ustawienia prędkości wentylatora na 100%, karta maksymalnie obciążona obliczeniami po kilku minutach osiąga w punkcie Hot Spot temperaturę 100°C, a taktowanie zegara GPU zostaje ograniczone do ok. 1050 MHz. Z tego względu dłuższe testy będą wykonywane przy obniżonym taktowaniu do 795 MHz.

* **Ograniczenie VRAM i wąskie gardło PCIe:** Gdy rozmiar modelu przekracza pojemność pamięci VRAM, następuje automatyczne uruchomienie trybu **offloadingu do pamięci operacyjnej (RAM) przez magistralę PCIe**. Powoduje to spadek wydajności o rząd wielkości – w tym scenariuszu wąskim gardłem staje się przepustowość magistrali, a nie moc obliczeniowa samego rdzenia.

* **Brak spadku wydajności (a nawet jej wzrost):** Obniżenie zegara rdzenia podczas **offloadingu** nie spowalnia wykonywania obliczeń, ponieważ rdzeń i tak oczekuje na transfer danych z RAM. Co więcej, ograniczenie poboru mocy zapobiega przegrzewaniu się układu (*thermal throttling*), które w przeciwnym razie wymusiłoby automatyczną redukcję taktowania pamięci VRAM – a to bezpośrednio uderza w szybkość przetwarzania.



```powershell
#blokuje zakres zegarów rdzenia (od 210 MHz do 795 MHz)
nvidia-smi -lgc 210,795
#przywrócenie ustawień fabrycznych
nvidia-smi -rgc

```
---

## 9. Test Flux3 na RTX A2000 6GB

**1024x1024** 
| Format | GPU Clock AVG | Memory Used Max | Czas ładowania | Czas generowania |
| :--- | :---: | :---: | :---: | :---: |
| BF16 | 1320 MHz | 2170 MB | 10 s | 55 s |
| INT8 | 1250 MHz | 2174 MB | 20 s | 50 s |
| FP8 | 1280 MHz | 2170 MB | 10 s | 55 s |
| NVFP4 | 1280 MHz | 2170 MB | 26 s | 53 s |

> [!NOTE]
> Pomimo ustawienia wentylatorów na 100%, karta maksymalnie obciążona obliczeniami po kilku minutach osiąga w punkcie Hot Spot temperaturę 100°C, a taktowanie zegara GPU zostaje ograniczone do ok. 1050 MHz. Z tego względu dłuższe testy będą wykonywane przy obniżonym taktowaniu do 795 MHz.

**BF16** | GPU Clock **795 MHz** | Memory Clock **1425.25 MHz** | kroki: 16 | SEED 42
| Rozmiar | VRAM | VRAM +<br>Shared RAM | RAM | Power AVG | PCIe Avg [RX 99%]*<br>Bus Interface Load | Czas<br>generowania |
| :--- | :---: | :---: | :---: | :---: | :---: |:---: |
| 2048x2048 | 5903 MB | 6 GB | 18.5 GB |  45 W |  1% | 6 minut |
| 2560x2560 | 6091 MB | 9 GB | 18.5 GB |  26 W | 5.82[11.90] GB/s<br>AVG 40%; MAX 50% | 2 h 38 min |
| 3072x2072 | 6121 MB | 12 GB | 24.5 GB |  26 W | 5.61[9.14] GB/s<br>AVG 39%; MAX 58% | 3 h 49 min |
| 4096x4096 | - MB | - GB | - GB |  - | xx% | - |
* **Interfejs:** PCIe 4.0 x16 (praca w trybie **PCIe 3.0 x16** z uwagi na ograniczenia kontrolera w Intel Core i7-9700).
