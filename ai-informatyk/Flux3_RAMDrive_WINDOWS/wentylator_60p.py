import pynvml
import sys

def ustaw_wentylator(predkosc_procent):
    if not (0 <= predkosc_procent <= 100):
        print("Błąd: Prędkość musi być w przedziale od 0 do 100%.")
        return

    try:
        # Inicjalizacja biblioteki NVML
        pynvml.nvmlInit()
        
        # Pobranie uchwytu do pierwszej karty graficznej (indeks 0)
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        nazwa_karty = pynvml.nvmlDeviceGetName(handle)
        print(f"Wykryto kartę: {nazwa_karty}")

        # Pobranie liczby wentylatorów na karcie
        liczba_wentylatorow = pynvml.nvmlDeviceGetNumFans(handle)
        
        # Ustawienie prędkości dla każdego wentylatora
        for i in range(liczba_wentylatorow):
            pynvml.nvmlDeviceSetFanSpeed_v2(handle, i, predkosc_procent)
            print(f"Wentylator {i}: ustawiono na {predkosc_procent}%")

    except pynvml.NVMLError as err:
        print(f"Błąd NVIDIA NVML: {err}")
        print("Upewnij się, że uruchamiasz skrypt jako Administrator i sterowniki pozwalają na kontrolę wentylatorów.")
    finally:
        pynvml.nvmlShutdown()

def przywroc_auto():
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        liczba_wentylatorow = pynvml.nvmlDeviceGetNumFans(handle)
        
        for i in range(liczba_wentylatorow):
            pynvml.nvmlDeviceSetDefaultFanSpeed_v2(handle, i)
            print(f"Wentylator {i}: przywrócono tryb automatyczny.")
            
    except pynvml.NVMLError as err:
        print(f"Błąd: {err}")
    finally:
        pynvml.nvmlShutdown()

if __name__ == "__main__":
    # Przykład: ustawienie wentylatorów na 60%
    ustaw_wentylator(60)
    
    # Aby przywrócić tryb auto, odkomentuj poniższą linię:
    # przywroc_auto()
