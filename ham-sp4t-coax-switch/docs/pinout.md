# Schemat połączeń i rozpiska złączy (Pinout)
## Główna skrzynka rozdzielcza + przekaźniki sterujące

W projekcie zastosowano mechaniczne rozróżnienie złączy (**GX16-4** dla magistrali zasilania, **GX16-5** dla sterowania przekaźnikiem SP4T oraz **hermetyczne gniazdo RJ45** ze złączem śrubowym dla linii sterujących i magistrali RS-485), co całkowicie eliminuje ryzyko omyłkowego podłączenia przewodów.

---

## 1. Magistrala zasilania (3x gniazdo równoległe) – GX16-4

Wszystkie trzy gniazda (wejście zasilania z dołu, wyjście zasilania na wzmacniacz 23 cm oraz gniazdo zapasowe) mają identyczny układ wyprowadzeń. Wyjście zasilania na wzmacniacz 23 cm jest załączane dodatkowym przekaźnikiem wykonawczym (P4).

* **Linia +48 V:** główne zasilanie wchodzące do skrzynki (pobór do ok. 2 A).
* **Linia +13,8 V:** wyjście z przetwornicy DC-DC zabezpieczone diodą i bezpiecznikiem (wzmacniacz 25 W @ 1296 MHz pobiera do 4 A przy 13,8 V).

| Pin | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **+48 V** | Zasilanie główne (wejście) |
| **2** | **GND** | Masa zasilania 48 V |
| **3** | **+13,8 V** | Wyjście z przetwornicy DC-DC (zasilanie PA 23 cm) |
| **4** | **GND** | Masa zasilania 13,8 V |

> **Wskazówka montażowa:** Ze względu na prąd do 4 A na linii 13,8 V zaleca się stosowanie przewodów o przekroju 1,0 mm² (AWG 17) lub dwóch żył po 0,5 mm² połączonych równolegle.

---

## 2. Wyjście sterowania przekaźnikiem SP4T – GX16-5

Zastosowanie złącza 5-pinowego uniemożliwia wpięcie kabla sterującego do gniazd zasilania magistrali.

> ⚠️ **UWAGA – POLARYZACJA CEWEK (WSPÓLNY PLUS):**
> Zastosowany przekaźnik koncentryczny **EPX Microwave Inc. SP4T-1A-12A (12 VDC)** posiada **wspólny plus (+)** dla wszystkich cewek. Przełączanie poszczególnych portów odbywa się poprzez **zwieranie odpowiedniego wyprowadzenia cewki do masy (GND)**.

| Pin | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **+12 V / +13,8 V (COM +)** | **Wspólny plus (+)** zasilania cewek przekaźnika SP4T * |
| **2** | **Cewka 1 (GND)** | Załączenie portu antenowego nr 1 (KF) – **aktywne stanem niskim (GND)** |
| **3** | **Cewka 2 (GND)** | Załączenie portu antenowego nr 2 (pol. H 70 cm) – **aktywne stanem niskim (GND)** |
| **4** | **Cewka 3 (GND)** | Załączenie portu antenowego nr 3 (pol. H 23 cm) – **aktywne stanem niskim (GND)** |
| **5** | **GND (AUX)** | Masa pomocnicza / ekran (zapas dla elektroniki przy przekaźniku) |

*\* Zaleca się wpięcie szeregowo jednej lub dwóch diod prostowniczych (np. 1N4007) na linii wspólnego plusa, aby obniżyć napięcie z 13,8 V do nominalnych 12 V–12,5 V dla cewek przekaźnika.*

> **Uwaga:** Przekaźnik SP4T w stanie spoczynkowym (brak masy na cewkach 1–3) domyślnie łączy **antenę pasma 2 m w polaryzacji poziomej (H)**.

---

## 3. Sterowanie analogowe + magistrala RS-485 (Gniazdo LAN RJ45)

Linia sygnałowa doprowadzona z dołu skrętką komputerową (hermetyczne gniazdo RJ45 zakończone listwą śrubową) oraz osobnym kablem zasilającym (2 × 1,0 mm²). Złącze służy do sterowania przekaźnikami wykonawczymi (P1–P6), które kluczują **masę (GND)** na cewki przekaźnika SP4T oraz załączają zasilanie wzmacniacza.

### Złącze sygnałowe (RJ45 – listwa śrubowa)

| Pin RJ45 | Przekaźnik | Sygnał | Funkcja / Opis |
| :---: | :---: | :--- | :--- |
| **1** | P1 | **Cewka 1** | Sterowanie P1 → podanie **GND** na Cewkę 1 SP4T – Port 1 (KF) |
| **2** | P2 | **Cewka 2** | Sterowanie P2 → podanie **GND** na Cewkę 2 SP4T – Port 2 (pol. H 70 cm) |
| **3** | P3 + P4 | **Cewka 3 + EN PA** | Sterowanie P3 (**GND** na Cewkę 3 – 23 cm) + P4 (zasilanie PA 23 cm) * |
| **4** | P5 | **PTT** | Kluczowanie nadawania (PTT) wzmacniacza mocy |
| **5** | P6 | **POL / AUX** | Przekaźnik dodatkowy (zmiana polaryzacji anteny) |
| **6** | — | **RS-485 A+** | Magistrala danych RS-485 (linia nieodwracająca) |
| **7** | — | **RS-485 B-** | Magistrala danych RS-485 (linia odwracająca) |
| **8** | — | **+13,8 V AUX** | Zasilanie pomocnicze (przetwornica 5 V i mikrokontroler) ** |

*\* Pin 3 steruje jednocześnie przekaźnikiem antenowym (P3 – podanie masy na Cewkę 3) oraz przekaźnikiem zasilania wzmacniacza (P4). Stanowi to sprzętowe zabezpieczenie (interlock) – wzmacniacz 23 cm otrzyma zasilanie tylko wtedy, gdy przełącznik jest ustawiony na właściwą antenę. Stan spoczynkowy (brak sygnału na P1–P3) łączy antenę 2 m w polaryzacji H.*

*\*\* Linia +13,8 V zasila przetwornicę 5 V oraz mikrokontroler odpowiedzialny za pomiar napięć i temperatur w sytuacji, gdy główna linia +48 V jest odłączona (główne zasilanie 48 V jest załączane tylko na czas pracy przełącznika lub wzmacniacza).*

### Kabel zasilający (2 × 1,0 mm²)

| Żyła | Sygnał | Opis |
| :---: | :--- | :--- |
| **1** | **+48 V** | Plus zasilania głównego |
| **2** | **GND** | Masa zasilania oraz wspólna masa odniesienia dla RS-485 i sterowania |

