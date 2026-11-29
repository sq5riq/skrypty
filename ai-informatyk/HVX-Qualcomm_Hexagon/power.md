# Test poboru mocy – Arduino Ventuno Q

## Platforma testowa i zasilanie
* **Urządzenie:** Arduino Ventuno Q
* **Źródło zasilania:** Akumulator PARKSIDE Smart PAPS 204 A1 (20 V, 4.0 Ah, 80 Wh)
* **Poziom naładowania akumulatora:** 2/3 diody LED
* **Urządzenie pomiarowe:** UNIT-T USB Tester UT658DUAL

## Wyniki pomiarów

| Scenariusz obciążenia | Czas zużycia 1 Wh | Napięcie chwilowe | Natężenie chwilowe | Moc średnia |
| :--- | :---: | :---: | :---: | :---: |
| **IDLE (spoczynek)** | 8 min 17 s | 17.85 V | 0.46 A | 7.2 W |
| **HVX INT8** | 6 min 15 s | 17.71 V | 0.52 A |  9.6 W |
| **7-Zip + HVX** | 4 min 35 s | 17.53 V | 0.73 A | 13.0 W |
| **LLM CPU** E2B-q4_0 | 4 min 36 s | 16.89 V | 0.80 A | 13.0 W |
| **LLM GPU** E2B-q4_0 | 4 min 28 s | 17.07 V | 0.82 A | 13.3 W |

```bash
arduino@SQ5RIQ21:~/.cache/geniex/models/google/gemma-4-E2B-it-qat-q4_0-gguf$ ls -lh
total 4.1G
-rw-rw-r-- 1 arduino arduino 942M Nov 29 14:28 gemma-4-E2B-it-mmproj.gguf
-rw-rw-r-- 1 arduino arduino 3.2G Nov 29 14:28 gemma-4-E2B_q4_0-it.gguf
-rw-rw-r-- 1 arduino arduino  376 Nov 29 14:28 geniex.json
```
```bash
geniex infer google/gemma-4-E2B-it-qat-q4_0-gguf --compute cpu --nctx 8192 --power-mode burst
— 6.1 tok/s • 1945 tok • 0.7 s first token —
HTOP Mem: 6.63G/14.9G
```
```bash
geniex infer google/gemma-4-E2B-it-qat-q4_0-gguf --compute gpu --nctx 8192 --power-mode burst
— 3.2 tok/s • 2048 tok • 0.8 s first token —
HTOP Mem: 9.53G/14.9G
```

## Test stabilności termicznej (7-Zip + HVX INT8)
Przeprowadzono 5-minutowy test jednoczesnego obciążenia CPU (`7z b`) oraz jednostki wektorowej (`HVX INT8`). 

* **Throttling termiczny:** Nie wystąpił.
* **Stabilność wydajności:** Uzyskane wyniki były w pełni powtarzalne przez cały czas trwania testu.
* **Chłodzenie:** Wentylator nie zwiększył swojej prędkości obrotowej.

```bash
7-Zip 23.01 (arm64) : Copyright (c) 1999-2023 Igor Pavlov : 2023-06-20
 64-bit arm_v:8 locale=C.UTF-8 Threads:8 OPEN_MAX:1024

Compiler: 13.2.0 GCC 13.2.0
Linux : 6.8.0-1090-qcom : #95-Ubuntu SMP PREEMPT_DYNAMIC Wed Oct 14 19:21:31 UTC 2026 : aarch64
PageSize:4KB THP:madvise hwcap:119FFF:CRC32:SHA1:SHA2:AES:ASIMD
LE

1T CPU Freq (MHz):  1690  1952  2334  2335  2333  2334  2334
4T CPU Freq (MHz):  380%  2078  380%  2096

RAM size:   15284 MB,  # CPU hardware threads:   8
RAM usage:   1779 MB,  # Benchmark threads:      8

                        Compressing  |                  Decompressing
Dict      Speed Usage    R/U Rating  |      Speed Usage    R/U Rating
          KiB/s     %   MIPS   MIPS  |      KiB/s     %   MIPS   MIPS

Avr1:     14194   713   2088  14876  |     214584   646   2894  18684
Avr2:     14287   715   2094  14965  |     212724   641   2890  18523
Avr3:     14137   704   2105  14823  |     210840   634   2894  18346
Avr4:     14212   706   2105  14876  |     211827   637   2893  18436
Avr5:     14163   707   2103  14848  |     213559   644   2890  18602
Avr6:     14497   721   2108  15186  |     216941   653   2894  18891
```
```bash
=== BENCHMARK INT8 VRMPY (256 ops/instrukcje) ===

[1 WATEK - 1x HVX]
Czas wykonania:   1.3461 s
Cykle/iteracje:   2.00 cyklu
Wydajnosc 1xHVX:  190.18 GOPS

[4 WATKI ROWNOLEGLE - 4x HVX]
Czas wykonania:   2.6724 s (przy 4x wiekszej pracy!)
Cykle/iteracje:   4.00 cyklu (na cala czworke)
Wydajnosc 4xHVX:  383.18 GOPS
Skalowanie:       2.01x szybciej
```
