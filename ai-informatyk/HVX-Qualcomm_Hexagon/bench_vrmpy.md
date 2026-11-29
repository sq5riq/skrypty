# Poprawność programu (bez nanoszenia poprawek) <br> sprawdzone przez Claude Opus 5.5 Extra 

*Co jest dobrze*
- Liczenie operacji: jedno vrmpy na wektorze 128 B to 128 mnożeń + 128 dodawań, czyli 256 op. Zgadza się.
- Pomiar jest spójny. W obu testach zegar wychodzi ok. 1,49 GHz, a 383 GOPS to dokładnie 1 vrmpy na cykl dla całego DSP.

*Dlaczego „2 rdzenie” nie są udowodnione*
- Przy 1 wątku każda iteracja czeka na wynik poprzedniej, bo jest tylko jeden akumulator reg_acc. Skompilowałem tę pętlę: wychodzi łańcuch vrmpy, każde zależne od poprzedniego. Te 2 cykle na iterację to więc czas oczekiwania na wynik (opóźnienie), a nie granica mocy obliczeniowej.
- 4 wątki to 4 niezależne łańcuchy, więc to czekanie się nakłada i znika. Takie samo x2 dałby 1 wątek z 2 akumulatorami na jednej jednostce.
- Kompilator wkłada 2 vrmpy do jednego pakietu. Czyli nawet jeden wątek teoretycznie może robić więcej niż 1 vrmpy na cykl.
- Test przeskakuje z 1 od razu na 4 wątki, więc nie widać, przy ilu wątkach skalowanie się zatrzymuje.
- Program nie rezerwuje kontekstów HVX (qurt_hvx_lock). Nie wiesz więc, ile kontekstów dostał Twój proces. Według Qualcomma liczba obsługiwanych kontekstów wektorowych zależy od implementacji, a kontekst to zestaw rejestrów dla wątku, niekoniecznie osobny rdzeń liczący.

*Drobne błędy*
- result_check jest liczony, ale nigdzie nie wypisany. Powinien wyjść -589934592, bo 8×10⁹ przekracza zakres int32 i licznik się „przekręca”.
- Komentarz „256 GOPS na wątek” jest mylący: to 256 mld operacji, czyli ilość pracy, a nie tempo.
- „4.00 cyklu (na całą czwórkę)” to w rzeczywistości cykle na iterację jednego wątku. Licząc całą czwórkę razem, wychodzi 1 cykl na iterację.
- Brak sprawdzania, czy memalign i qurt_thread_create się udały.
- W README: VENTUNO Q ma Qualcomm Dragonwing IQ8 (QCS8275), a nie Snapdragona.

*Plik bench_vrmpy_v2.cpp*
- pyta system o liczbę kontekstów HVX (qurt_hvx_get_units)
- każdy wątek rezerwuje swój kontekst
- test A: 1 wątek z 1, 2, 4 i 8 akumulatorami
- test B: od 1 do 6 wątków; test C: od 1 do 4 wątków po 4 akumulatory
- sprawdza wynik kontrolny i podaje vrmpy na cykl dla całego DSP

Jak to czytać: jeśli 1 wątek z 2+ akumulatorami dojdzie do ok. 1 vrmpy na cykl, to x2 brało się z opóźnienia. Prawdziwy limit DSP to miejsce, w którym vrmpy na cykl przestaje rosnąć.
---
Nie mam tu Hexagon SDK. Sprawdziłem kompilację zwykłym clangiem dla Hexagon v73 z zastępczymi nagłówkami QuRT, a nie kompilatorem Qualcomma dla v75. Jeśli qurt_hvx_lock będzie nieznane, dopisz #include "qurt_hvx.h". Kompiluje się i uruchamia tak samo jak w README, wynik trafia do wynik_vrmpy_v2.txt.
