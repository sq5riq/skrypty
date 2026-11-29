# HVX Benchmarks na Qualcomm Hexagon DSP (ARM64)

Kod testowy dla platformy **Arduino VENTUNO Q**, wykorzystującej procesor Qualcomm Snapdragon z DSP Hexagon i akceleracją **HVX (Hexagon Vector eXtensions)**.

Więcej informacji o płytce:
https://www.arduino.cc/product-ventuno-q/

---

## Czym jest HVX?

**HVX (Hexagon Vector eXtensions)** to rozszerzenie SIMD (Single Instruction, Multiple Data) opracowane przez Qualcomm dla procesorów sygnałowych (DSP) z rodziny Hexagon.

HVX umożliwia wydajne wykonywanie równoległych obliczeń na dużych blokach danych przy niskim poborze energii. Technologia ta jest wykorzystywana między innymi do:

- przetwarzania obrazu,
- widzenia komputerowego,
- operacji DSP,
- filtracji sygnałów,
- inferencji AI,
- przetwarzania multimediów.

### Najważniejsze cechy

- Dedykowany koprocesor SIMD.
- Własne rejestry i jednostki wykonawcze.
- Obsługa wektorów o długości do **1024 bitów (128 bajtów)**.
- Możliwość jednoczesnego przetwarzania:
  - 128 elementów 8-bitowych,
  - 64 elementów 16-bitowych,
  - 32 elementów 32-bitowych.
- Bardzo korzystny stosunek wydajności do poboru energii.

---

## Wymagania

- Linux ARM64 (aarch64)
- Qualcomm SoC wyposażony w DSP Hexagon v75 lub nowszy
- Biblioteka FastRPC (`libcdsprpc`)
- Dostęp do Qualcomm Hexagon SDK

---

# 1. Instalacja SDK i kompilatora ARM64

Utworzenie katalogu roboczego:

```bash
mkdir ~/app
cd ~/app
```

Pobranie Qualcomm Hexagon SDK:

```bash
wget https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.4.0.2/Hexagon_SDK_lnx.zip
unzip Hexagon_SDK_lnx.zip
```

Przejście do katalogu narzędzi:

```bash
cd Hexagon_SDK/6.4.0.2/tools/HEXAGON_Tools/19.0.04
```

Usunięcie wersji x86:

```bash
rm -rf *
```

Pobranie kompilatora dla ARM64:

```bash
wget https://softwarecenter.qualcomm.com/api/download/software/tools/Hexagon_open_access/Linux/ARM64/Debian/19.0.02/Hexagon_open_access.Core.19.0.02.Linux-ARM64.tar.gz
```

Rozpakowanie:

```bash
tar xvf Hexagon_open_access.Core.19.0.02.Linux-ARM64.tar.gz
```

---

# 2. Kopiowanie plików rozruchowych

Wyciągnięcie z SDK dwóch plików pośredniczących:

- loadera dla procesora ARM,
- biblioteki szkieletowej dla Hexagona.

```bash
export SDK=~/app/Hexagon_SDK/6.4.0.2
```

Kopia programu rozruchowego:

```bash
cp $SDK/libs/run_main_on_hexagon/ship/UbuntuARM_aarch64/run_main_on_hexagon ~/app/
```

Kopia biblioteki dla DSP:

```bash
cp $SDK/libs/run_main_on_hexagon/ship/hexagon_toolv19_v75/librun_main_on_hexagon_skel.so ~/app/
```

Po wykonaniu operacji katalog powinien wyglądać podobnie do:

```text
app/
├── run_main_on_hexagon
├── librun_main_on_hexagon_skel.so
├── bench_vrmpy.cpp
└── wynik_vrmpy.txt
```

---

# 3. Konfiguracja FastRPC

Jednorazowa konfiguracja systemu Linux:

```bash
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 /usr/lib/aarch64-linux-gnu/libcdsprpc.so
sudo ldconfig
```

Weryfikacja:

```bash
ldconfig -p | grep cdsprpc
```

---

# 4. Kompilacja kodu HVX

Ustawienie zmiennych środowiskowych:

```bash
export SDK=~/app/Hexagon_SDK/6.4.0.2
export TOOLS=$SDK/tools/HEXAGON_Tools/19.0.04/Tools/bin
export DSP_LIBRARY_PATH=$(pwd)
```

Kompilacja programu dla Hexagon v75 z obsługą HVX 128B:

```bash
$TOOLS/hexagon-clang++ \
    -mv75 \
    -mhvx=v75 \
    -mhvx-length=128B \
    -fpic \
    -shared \
    -O2 \
    -I$SDK/rtos/qurt/computev75/include/qurt \
    -I$SDK/incs \
    -I$SDK/incs/stddef \
    bench_vrmpy.cpp \
    -o bench_vrmpy.so
```

Po kompilacji powstanie biblioteka:

```text
bench_vrmpy.so
```

---

# 5. Uruchomienie na DSP

Program uruchamiany jest przy użyciu loadera dostarczanego przez SDK:

```bash
./run_main_on_hexagon 3 \
    bench_vrmpy.so \
    unsigned_pd=1 \
    stack_size=0x50000
```

Wartość:

```text
3
```

oznacza wykorzystanie procesora DSP Hexagon.

---

# 6. Odczyt wyników

Przykład odczytu rezultatów:

```bash
cat wynik_vrmpy.txt
```

---

# Przykład pełnej sesji

```bash
export SDK=~/app/Hexagon_SDK/6.4.0.2
export TOOLS=$SDK/tools/HEXAGON_Tools/19.0.04/Tools/bin
export DSP_LIBRARY_PATH=$(pwd)

$TOOLS/hexagon-clang++ \
    -mv75 \
    -mhvx=v75 \
    -mhvx-length=128B \
    -fpic \
    -shared \
    -O2 \
    -I$SDK/rtos/qurt/computev75/include/qurt \
    -I$SDK/incs \
    -I$SDK/incs/stddef \
    bench_vrmpy.cpp \
    -o bench_vrmpy.so

./run_main_on_hexagon 3 \
    bench_vrmpy.so \
    unsigned_pd=1 \
    stack_size=0x50000

cat wynik_vrmpy.txt
```

---

# Uwagi

- Projekt wykorzystuje architekturę **Hexagon v75**.
- Flaga `-mhvx-length=128B` aktywuje pełną szerokość rejestrów HVX (1024 bity).
- `run_main_on_hexagon` umożliwia uruchamianie bibliotek DSP bez pełnego środowiska SDK.
- `DSP_LIBRARY_PATH` musi wskazywać katalog zawierający biblioteki `.so` przeznaczone dla DSP.
- Komunikacja pomiędzy procesorem ARM a DSP realizowana jest przez **FastRPC (`libcdsprpc`)**.

---

## Licencja

Przykładowy kod demonstracyjny. Upewnij się, że korzystasz z Qualcomm Hexagon SDK zgodnie z warunkami licencji Qualcomm.
