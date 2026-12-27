**Zdalny przełącznik antenowy SP4T**

W tym repozytorium znajdziesz kompletny projekt zdalnego sterowania oraz dedykowanej obudowy dla przekaźnika koncentrycznego SP4T, stworzony z myślą o zastosowaniach krótkofalarskich.

*Tu będzie opis – jak będę robił, będę uzupełniał.*

**Zawartość repozytorium**

- `/hardware` – schematy ideowe oraz projekty płytek drukowanych (PCB) układu sterującego.
- `/firmware` – oprogramowanie dla mikrokontrolera obsługujące przełączanie portów oraz komunikację zdalną.
- `/enclosure` – pliki projektowe (STEP/STL) dedykowanej obudowy przystosowanej do druku 3D lub obróbki CNC:
  - [Mocowanie przekaźnika – plik źródłowy OpenSCAD (mocowanie.scad)](enclosure/mocowanie.scad)
  - [Mocowanie przekaźnika – gotowy model do druku 3D (mocowanie.stl)](enclosure/mocowanie.stl)
- `/docs` – dokumentacja techniczna, lista elementów (BOM) oraz instrukcja montażu:
  - [Schemat połączeń i rozpiska złączy (pinout.md)](docs/pinout.md)
