# Safetensors Dtype & Quantization Analyzer

Narzędzie w języku Python służące do błyskawicznej analizy zawartości plików `.safetensors` (bez konieczności ładowania całego modelu do pamięci RAM czy VRAM). Skrypt odczytuje wyłącznie nagłówek JSON pliku, podsumowując liczbę tensorów, prawdziwą liczbę parametrów oraz udział poszczególnych typów danych (`BF16`, `FP16`, `F8_E4M3`, `I8`, `NVFP4`).

Program oraz zawarte poniżej wyniki zostały przygotowane jako materiał pomocniczy do wpisu na blogu:  
**[Karta graficzna, ale nie do grania](https://marcinnoga75.blogspot.com/2026/12/karta-graficzna-ale-nie-do-grania.html)**

---

## Możliwości skryptu

* **Błyskawiczne działanie:** Analizuje modele o rozmiarze 10–50+ GB w ułamku sekundy (czyta tylko pierwsze kilkadziesiąt kilobajtów nagłówka).
* **Zero dodatkowych bibliotek:** Wykorzystuje wyłącznie standardową bibliotekę Pythona (`json`, `struct`, `os`, `sys`, `glob`).
* **Obsługa modeli wieloczęściowych:** Potrafi sumować statystyki z wielu plików naraz (np. `00001-of-00002`) lub całego katalogu.
* **Rozpoznawanie kwantyzacji mieszanej:** Automatycznie wykrywa wagi 4-bitowe spakowane w `U8` (`NVFP4`), rozdzielając je od współczynników skalujących (`F8_E4M3`, `F32`) i przeliczając rzeczywistą liczbę parametrów modelu.

---


## Sposób użycia

```bash
# Pojedynczy plik modelu
python info.py model.safetensors

# Model podzielony na wiele części
python info.py diffusion_pytorch_model-00001-of-00002.safetensors diffusion_pytorch_model-00002-of-00002.safetensors

# Cały katalog zawierający pliki .safetensors
python info.py sciezka/do/katalogu/transformer
```

---

## Wyniki testów (model `flux-3-image-klein` – 5,55 mld parametrów)

Poniższe zestawienie pokazuje realny udział warstw nieskompresowanych (`BF16`) oraz skwantyzowanych w różnych wariantach tego samego modelu:

| Format modelu | Rozmiar pliku | Udział pełnej precyzji (BF16) | Udział warstw skompresowanych (kwantyzacja) |
| :--- | :--- | :--- | :--- |
| **BF16** | **11,10 GB** | **100%** | **0%** *(model bazowy)* |
| **INT8** | **6,44 GB** | **16%** | **84%** (`I8`) |
| **FP8** | **6,44 GB** | **16%** | **84%** (`F8_E4M3`) |
| **NVFP4** | **5,28 GB** | **27%** | **73%** (`NVFP4` + skala `F8_E4M3`) |

### Kluczowe wnioski z pomiarów

1. **INT8 oraz FP8** mają niemal identyczny rozmiar (6,44 GB) i identyczny podział warstw (84% parametrów skwantyzowanych, 16% pozostawionych w pełnym `BF16`).
2. **NVFP4** (5,28 GB) daje stosunkowo niewielką oszczędność miejsca względem formatów 8-bitowych (~1,16 GB różnicy), ponieważ twórcy musieli pozostawić znacznie większą część modelu w nieskompresowanym `BF16` (27% parametrów / 56,85% objętości pliku), aby zachować jakość generowanego obrazu.
