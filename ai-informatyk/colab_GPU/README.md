# FLUX.3 Image Klein (2048×2048) – Uniwersalny Generator z RAMDiskiem

Uniwersalny skrypt w Pythonie (`flux3_2048_ramdisk.py`) do generowania obrazów w natywnej rozdzielczości **2048×2048** za pomocą modelu **FLUX.3 Image Klein** (`black-forest-labs/flux-3-image-klein`).

Skrypt został zoptymalizowany pod kątem dużych rozdzielczości i ochrony dysków SSD:
* **Wsparcie dla RAMDisku:** automatycznie wykrywa, czy model znajduje się już w pamięci RAM (`R:\` w Windows lub `/mnt/ramdisk` w Linux/Colab) i ładuje go bez ponownego kopiowania ani zapisywania na dysku SSD.
* **Usunięty moduł *9B Prompt Upsampler*:** zwalnia kilkanaście gigabajtów pamięci VRAM/RAM przy zachowaniu pełnej jakości modelu bazowego.
* **Włączony *VAE Tiling*:** bezpieczne dekodowanie obrazu 4 MP (2048×2048) bez błędów *CUDA Out of Memory*.
* **Trzy tryby pracy:** pełna precyzja `BF16`, kwantyzacja `-INT8` (oszczędność ~50% pamięci) oraz `-cpu` (pożyczanie pamięci RAM przy mniejszym VRAM).

---

## Część 1: Utworzenie RAMDisku (20 GB) i pobranie modelu

### Krok 1. Założenie dysku w pamięci RAM (20 GB)

#### Opcja A: Windows 10 / 11 ([OSFMount](https://www.osforensics.com/tools/mount-disk-images.html))
1. Pobierz i zainstaluj darmowy program **[OSFMount](https://www.osforensics.com/tools/mount-disk-images.html)** (wersja 64-bit).
2. Otwórz **Wiersz polecenia (CMD) lub PowerShell jako Administrator** i utwórz dysk `R:` o pojemności **20 GB**:
   ```cmd
   & "C:\Program Files\OSFMount\OSFMount.com" -a -t vm -s 20G -o format:NTFS:"RAMDisk" -m R:
   ```
*(Aby usunąć RAMDisk po zakończeniu pracy i zwolnić RAM, wpisz jako Administrator: `& "C:\Program Files\OSFMount\OSFMount.com" -d -m R:`)*


#### Opcja B: Linux / Google Colab (A100 / G4 z dużą ilością RAM)
Zamontuj system plików `tmpfs` o pojemności min. **20 GB** w katalogu `/mnt/ramdisk`:
```bash
sudo mkdir -p /mnt/ramdisk
sudo mount -t tmpfs -o size=20G tmpfs /mnt/ramdisk
df -h /mnt/ramdisk
```
*(W Google Colab pomiń `sudo`: `!mkdir -p /mnt/ramdisk && mount -t tmpfs -o size=20G tmpfs /mnt/ramdisk`).*

---

### Krok 2. Instalacja zależności i pobranie modelu do RAMDisku

1. Zainstaluj wymagane pakiety Pythona:
   ```bash
   pip install -q -U torch torchvision torchaudio --index-url https://pytorch.org
   pip install -q -U git+https://github.com transformers accelerate sentencepiece protobuf torchao huggingface_hub
   ```

2. Zaloguj się do Hugging Face (jeśli repozytorium wymaga akceptacji warunków licencji):
   ```bash
   huggingface-cli login
   ```

### krok 3. Logowanie do Hugging Face i pobieranie modelu na RAMDisk

Model [black-forest-labs/flux-3-image-klein](https://huggingface.co) wymaga zalogowania się na konto Hugging Face (z wygenerowanym tokenem dostępu *Read*).

1. **Zaloguj się do Hugging Face:**
   * **Lokalnie (Windows / Linux):** wpisz w terminalu i wklej swój token:
     ```bash
     hf auth login
     ```
   * **Google Colab:** wklej swój token w zakładce **Sekrety** (ikona klucza po lewej stronie) pod nazwą `HF_TOKEN` lub uruchom w komórce kodu:
     ```python
     from huggingface_hub import notebook_login
     notebook_login()
     ```

2. **Pobierz model bezpośrednio do RAMDisku (z pominięciem dysku SSD):**
   Użyj flagi `--exclude "variants/*"`, aby pobrać wyłącznie główną wersję **BF16** (~19 GiB) i nie zapchać pamięci RAM dodatkowymi wariantami skwantyzowanymi (~11,5 GB):

   * **Windows (`R:\FLUX3`):**
     ```powershell
     hf download black-forest-labs/flux-3-image-klein --exclude "variants/*" --local-dir R:\FLUX3
     ```
   * **Linux / Google Colab (`/mnt/ramdisk/FLUX3`):**
     ```bash
     hf download black-forest-labs/flux-3-image-klein --exclude "variants/*" --local-dir /mnt/ramdisk/FLUX3
     ```



---

## Część 2: Uruchamianie programu i wybór trybu pamięci

Skrypt automatycznie rozpoznaje, że wskazany folder (`R:\FLUX3` lub `/mnt/ramdisk/FLUX3`) znajduje się już w pamięci RAM, i uruchamia go bezpośrednio bez kopiowania.

### 1. Pełna moc GPU (`BF16`) – karty 32 GB+ VRAM (RTX 4090 / A100 / G4)
Najszybszy tryb bez kompresji wag. Cały model rezyduje w pamięci karty graficznej.
* **Windows:**
  ```cmd
  python flux3_2048_ramdisk.py --model R:\FLUX3
  ```
* **Linux / Google Colab:**
  ```bash
  python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3
  ```

### 2. Tryb kwantyzacji (`-INT8`) – karty 16–24 GB VRAM (RTX 4080 / Colab L4)
Kompresuje wagi transformera i enkoderów tekstu do 8 bitów (`torchao`), zmniejszając zapotrzebowanie na VRAM i RAM o połowę.
```bash
python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 -INT8
```

### 3. Tryb niskiego VRAM (`-cpu`) – karty 8–12 GB VRAM (z dużą ilością RAM)
Włącza `enable_auto_cpu_offload` – przechowuje nieaktywne moduły w pamięci RAM i przesyła do VRAM tylko aktualnie przetwarzany blok.
```bash
python flux3_2048_ramdiskpy --model /mnt/ramdisk/FLUX3 -cpu
```

### 4. Maksymalna oszczędność (`-INT8 -cpu`) – słabsze karty (np. Colab T4 15 GB)
Łączy kwantyzację 8-bitową z przerzucaniem bloków do pamięci RAM.
```bash
python flux3_2048_ramdisk.py --model /mnt/ramdisk/FLUX3 -INT8 -cpu
```

---

## Wszystkie dostępne parametry (`flux3_2048_ramdisk.py`)

| Parametr | Opis | Wartość domyślna |
| :--- | :--- | :--- |
| `--model <ścieżka>` | Lokalna ścieżka do katalogu z modelem (np. `R:\FLUX3`) lub nazwa repozytorium na Hugging Face. | `black-forest-labs/flux-3-image-klein` |
| `-INT8` / `--int8` | Włącza kwantyzację wag do 8 bitów (`torchao`). | Wyłączone (`BF16`) |
| `-cpu` / `--cpu` | Włącza automatyczny *CPU offload* (pożyczanie pamięci RAM przy mniejszym VRAM). | Wyłączone (całość na GPU) |
| `--ramdisk <ścieżka>` | Katalog docelowy RAMDisku (używany, gdy model jest kopiowany z dysku SSD lub pobierany z HF). Wpisz `none`, aby wyłączyć. | `R:\` (Windows) / `/mnt/ramdisk` (Linux) |
| `--seed <liczba>` | Pozwala wymusić konkretny numer ziarna (SEED) w celu odtworzenia identycznego obrazu. | Losowy (4 bajty z `os.urandom`) |

### Format nazwy pliku wyjściowego
Wygenerowane obrazy zapisują się automatycznie w bieżącym katalogu z informacją o użytym trybie, rozdzielczości oraz wylosowanym ziarnie `SEED`:
```text
flux3_BF16_GPU_2048x2048_2847194021.png
flux3_INT8_CPUoffload_2048x2048_918273645.png
```
