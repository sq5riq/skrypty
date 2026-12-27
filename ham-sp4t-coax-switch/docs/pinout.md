# Schemat połączeń i rozpiska złączy (Pinout)
## Główna skrzynka rozdzielcza + przekaźniki sterujące (wersja na 5 złączy GX16)

---

## ⚡ Architektura zasilania – 3 niezależne napięcia w systemie

Aby uniknąć pomyłek podczas montażu i serwisowania, zasilanie podzielono na trzy wyraźne szyny:

| Szyna napięcia | Źródło i droga przesyłu | Zabezpieczenie / konwersja | Co zasila na górze? |
| :--- | :--- | :--- | :--- |
| **1. `48 V` (Główne)** | Z dołu kablem dwużyłowym (`2 × 1,0 mm²`) do dolnego złącza **GX16-4** | Załączane z dołu tylko na czas pracy | Wejście przetwornicy DC-DC (`48 V → 12,5 V`) oraz przelot na **PA** i **Magistralę BUS** |
| **2. `12,5 V` (Mocowe)** | Wytwarzane w skrzynce z linii `48 V` (przetwornica DC-DC) | Dioda zabezpieczająca + bezpiecznik | **Wzmacniacz PA** (do 3 A) oraz cewki przekaźników **SP4T #1** i **SP4T #2** (do 1 A) |
| **3. `13,8 V AUX` (Logika)** | Z dołu kablem sieciowym **LAN (Pin 5)** do dolnego **RJ45** | Lokalna przetwornica step-down na `5 V` | **Mikrokontroler (MCU)**, czujniki (1-Wire, RS-485) oraz elektronika w skrzynkach na **Magistrali BUS** (działa ciągle, nawet gdy `48 V` jest wyłączone) |

> ⚠️ **KRYTYCZNE – SEPARACJA MAS:** Masy **GND (48 V)** oraz **GND (12,5 V / AUX)** **nie mogą być ze sobą połączone** (ani wewnątrz skrzynki, ani w podłączanych urządzeniach). Nawet nieizolowane przetwornice miewają bocznik pomiarowy lub klucz po stronie ujemnej – zwarcie mas spowoduje uszkodzenie przetwornicy!

---

## 📦 Fizyczne rozmieszczenie złączy na obudowie (Góra / Dół)

### ⬆️ GÓRNA ŚCIANKA OBUDOWY (Wyjścia na urządzenia na maszcie)
* **GX16-7 #1 (Góra)** – dedykowany port **wzmacniacza mocy (PA 23 cm)**,
* **GX16-5 #1 (Góra)** – sterowanie cewkami przekaźnika **SP4T #1** *(sterowany z kabla LAN)*,
* **GX16-5 #2 (Góra)** – sterowanie cewkami przekaźnika **SP4T #2** *(sterowany lokalnie z MCU)*.

### ⬇️ DOLNA ŚCIANKA OBUDOWY (Wejścia z dołu + magistrala przelotowa)
* **GX16-4 (Dół)** – wejście głównego zasilania `48 V` z dołu (+ wyjście serwisowe `12,5 V`),
* **Hermetyczne gniazdo RJ45 (Dół)** – linie sterujące z dołu, zasilanie `13,8 V AUX` oraz magistrala RS-485,
* **GX16-7 #2 (Dół)** – **magistrala rozszerzeń (BUS / AUX)** do szeregowego łączenia kolejnych zewnętrznych skrzynek.

---

## 1. [DÓŁ] Magistrala zasilania – GX16-4 (1× gniazdo)

* **Linia `+48 V`:** główne zasilanie wchodzące z dołu kablem `2 × 1,0 mm²` (pobór ok. 1 A).
* **Linia `+12,5 V`:** wyjście z przetwornicy DC-DC (`48 V → 12,5 V`) zabezpieczone **diodą i bezpiecznikiem**.

| Pin | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **`+48 V`** | Zasilanie główne (wejście z dołu) |
| **2** | **`GND (48 V)`** | Masa zasilania `48 V` |
| **3** | **`+12,5 V`** | Wyjście z przetwornicy DC-DC (po diodzie i bezpieczniku) |
| **4** | **`GND (12,5 V)`** | Masa zasilania `12,5 V` |

> **Wskazówka montażowa:** Ze względu na prąd do 3 A na linii `12,5 V` należy stosować przewody o przekroju min. `1,0 mm²` (AWG 17) lub dwie żyły po `0,5 mm²` połączone równolegle.

---

## 2. [GÓRA] Wyjścia sterowania przekaźnikami SP4T – GX16-5 (2× gniazdo)

Oba gniazda znajdują się **na górnej ściance skrzynki**. Zastosowanie złączy 5-pinowych uniemożliwia pomyłkowe wpięcie kabli sterujących przekaźnikami do gniazd zasilania głównego lub portów 7-pinowych.

* **Przekaźnik koncentryczny SP4T #1:** sterowany **z dołu kablem LAN** (przekaźniki wykonawcze **P1–P3**).
* **Przekaźnik koncentryczny SP4T #2:** sterowany **lokalnie z mikrokontrolera (MCU)** (przekaźniki wykonawcze **P6–P8**).

> ⚠️ **UWAGA – POLARYZACJA CEWEK (WSPÓLNY PLUS `+12,5 V`):**
> Przekaźniki **EPX Microwave Inc. SP4T-1A-12A (12 VDC)** posiadają **wspólny plus (`+`)** dla wszystkich cewek (zasilany z szyny **`+12,5 V`** po diodzie i bezpieczniku). Przełączanie odbywa się poprzez **zwieranie odpowiedniego wyprowadzenia cewki do masy (`GND`)**.

| Pin | Sygnał | Opis dla **SP4T #1** *(sterowanie z LAN)* | Opis dla **SP4T #2** *(sterowanie z MCU)* |
| :---: | :--- | :--- | :--- |
| **1** | **`+12,5 V (COM +)`** | **Wspólny plus (`+`)** zasilania cewek | **Wspólny plus (`+`)** zasilania cewek |
| **2** | **`Cewka 1 (GND)`** | Port 1 (KF) – **P1 podaje `GND`** | Port 1 – **MCU 1 → P6 podaje `GND`** |
| **3** | **`Cewka 2 (GND)`** | Port 2 (70 cm) – **P2 podaje `GND`** | Port 2 – **MCU 2 → P7 podaje `GND`** |
| **4** | **`Cewka 3 (GND)`** | Port 3 (23 cm) – **P3 podaje `GND`** | Port 3 – **MCU 3 → P8 podaje `GND`** |
| **5** | **`GND`** | Masa pomocnicza / ekran | Masa pomocnicza / ekran |

> **Uwaga:** Przekaźnik **SP4T #1** w stanie spoczynkowym (brak masy na cewkach 1–3) domyślnie łączy **antenę pasma 2 m**.

---

## 3. Port wzmacniacza PA [GÓRA] oraz Magistrala rozszerzeń [DÓŁ] – GX16-7 (2× gniazdo)

Fizyczny podział na obudowie (**PA na górze**, **Magistrala na dole**) zmniejsza ryzyko pomyłki, jednak z uwagi na identyczny typ złącza (**GX16-7**) oba gniazda i wtyki muszą być **trwale oznaczone kolorami oraz opisem** (np. **czerwony = PA 23 cm [GÓRA]**, **niebieski = MAGISTRALA BUS [DÓŁ]**).

> 🛑 **OSTRZEŻENIE – RÓŻNE NAPIĘCIA NA PINIE 3:**
> Górny port **PA 23 cm** podaje **`+12,5 V` (do 3 A) na pinie 3** oraz **sygnał PTT na pinie 4**. Dolny port **Magistrali (BUS)** podaje na pinie 3 napięcie **`+13,8 V AUX`** oraz magistralę **1-Wire** na pinie 4.

### A. [GÓRA] Gniazdo GX16-7 #1 – Wzmacniacz mocy (PA 23 cm)

| Pin | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **`+48 V`** | Plus zasilania głównego (opcjonalnie dla PA `48 V` lub lokalnej przetwornicy) |
| **2** | **`GND (48 V)`** | Masa zasilania głównego **(nie łączyć z pinem 7!)** |
| **3** | **`+12,5 V (EN PA)`** | Zasilanie wzmacniacza PA (do 3 A, z przetwornicy po diodzie i bezpieczniku) załączane przez **P4** |
| **4** | **`PTT`** | Kluczowanie nadawania PA (sterowane przekaźnikiem **P5** / optoizolacją) |
| **5** | **`RS-485 A+`** | Magistrala telemetryczna PA – linia nieodwracająca |
| **6** | **`RS-485 B-`** | Magistrala telemetryczna PA – linia odwracająca |
| **7** | **`GND (12,5 V / AUX)`** | Masa zasilania `12,5 V`, masa PTT, ekran oraz masa odniesienia RS-485 |

### B. [DÓŁ] Gniazdo GX16-7 #2 – Magistrala rozszerzeń (BUS / AUX – kolejne skrzynki)

| Pin | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **`+48 V`** | Główna szyna zasilania dla kolejnych skrzynek (przekaźniki, przetwornice) |
| **2** | **`GND (48 V)`** | Masa szyny `48 V` **(nie łączyć z pinem 7!)** |
| **3** | **`+13,8 V AUX`** | Zasilanie pomocnicze z kabla LAN (podtrzymuje MCU/czujniki, gdy `48 V` jest wyłączone) |
| **4** | **`1-Wire`** | Magistrala czujników temperatury (np. DS18B20) do mikrokontrolera |
| **5** | **`RS-485 A+`** | Główna magistrala komunikacyjna między skrzynkami – linia nieodwracająca |
| **6** | **`RS-485 B-`** | Główna magistrala komunikacyjna między skrzynkami – linia odwracająca |
| **7** | **`GND (AUX / RS-485)`** | Masa zasilania pomocniczego, ekran oraz masa odniesienia RS-485 i 1-Wire |

---

## 4. [DÓŁ] Sterowanie z dołu (Gniazdo LAN RJ45) oraz sterowanie lokalne (MCU)

Podział przekaźników wykonawczych wewnątrz skrzynki:
* **P1 – P5:** sterowane fizycznymi sygnałami z dołu przez **dolne gniazdo LAN (RJ45)**,
* **P6 – P8:** sterowane bezpośrednio z wyjść **mikrokontrolera (MCU)** wewnątrz skrzynki.

### A. [DÓŁ] Złącze sygnałowe LAN (RJ45 – listwa śrubowa)

| Pin RJ45 | Kolor / Para (T568B) | Przekaźnik | Sygnał | Funkcja / Opis |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Biało-pomarańczowy (Para 2) | **P1** | **SP4T #1: Cewka 1** | **podaje `GND` na pin 2 (SP4T #1 – Port 1: KF)** |
| **2** | Pomarańczowy (Para 2) | **P2** | **SP4T #1: Cewka 2** | **podaje `GND` na pin 3 (SP4T #1 – Port 2: 70 cm)** |
| **3** | Biało-zielony (Para 3) | **P5** | **PA: PTT** | Kluczowanie nadawania (PTT) na pinie 4 (GX16-7 #1) |
| **4** | Niebieski (Para 1) | — | **`RS-485 A+`** | Magistrala danych RS-485 (linia nieodwracająca) |
| **5** | Biało-niebieski (Para 1) | — | **`RS-485 B-`** | Magistrala danych RS-485 (linia odwracająca) |
| **6** | Zielony (Para 3) | **P3 + P4** | **SP4T #1: Cewka 3 + EN PA** | **P3: podaje `GND` na pin 4 (SP4T #1 – 23 cm)** + **P4: podaje `+12,5 V` na pin 3 (PA)** * |
| **7** | Biało-brązowy (Para 4) | — | **`+13,8 V AUX`** | Napięcie pomocnicze z dołu (przetwornica `5 V`, MCU oraz dolna magistrala BUS) ** |
| **8** | Brązowy (Para 4) | — | **`GND (AUX)`** | Masa zasilania pomocniczego, sterowania oraz magistrali danych RS-485 |


### B. Sterowanie lokalne z mikrokontrolera (MCU → Górny przekaźnik SP4T #2)

| Wyjście MCU | Przekaźnik wykonawczy | Cel ([GÓRA] Złącze GX16-5 #2) | Funkcja / Opis |
| :---: | :---: | :--- | :--- |
| **MCU 1** | **P6** | **SP4T #2: Cewka 1 (Pin 2)** | **podaje `GND` na pin 2 (SP4T #2)** |
| **MCU 2** | **P7** | **SP4T #2: Cewka 2 (Pin 3)** | **podaje `GND` na pin 3 (SP4T #2)** |
| **MCU 3** | **P8** | **SP4T #2: Cewka 3 (Pin 4)** | **podaje `GND` na pin 4 (SP4T #2)** |



*\* **Pin 4 (Interlock):** Steruje jednocześnie przekaźnikiem antenowym (P3 – podanie masy na Cewkę 3 w SP4T #1) oraz przekaźnikiem zasilania wzmacniacza (P4 – podanie `+12,5 V` na PA). Wzmacniacz 23 cm otrzyma zasilanie tylko wtedy, gdy przełącznik jest ustawiony na właściwą antenę. Stan spoczynkowy (brak sygnału na P1–P3) łączy antenę 2 m.*

*\*\* **Linia `+13,8 V AUX` (Pin 5):** Zasyla przetwornicę `5 V`, mikrokontroler w skrzynce głównej oraz skrzynki podpięte do dolnej magistrali BUS w sytuacji, gdy główna linia `+48 V` (oraz przetwornica `+12,5 V`) jest wyłączona. Ze względu na spadek napięcia na długim kablu CAT6 przetwornica step-down na `5 V` powinna mieć szeroki zakres wejściowy (np. `7 V – 24 V`).*

*\*\*\* **Uwaga dotycząca PoE:** Nie wolno podłączać standardowych zasilaczy Passive PoE, ponieważ podanie masy na pin 7 uszkodzi układ RS-485.*

### C. [DÓŁ] Kabel zasilający główny (`2 × 1,0 mm²` do GX16-4)

| Żyła | Pin GX16-4 | Sygnał | Opis |
| :---: | :---: | :--- | :--- |
| **1** | **Pin 1** | **`+48 V`** | Plus zasilania głównego (wejście na przetwornicę `12,5 V` oraz przelot na GX16) |
| **2** | **Pin 2** | **`GND (48 V)`** | Masa zasilania głównego oraz przelot na GX16) **(nie łączyć z masą `12,5 V` / `AUX`!)** |
