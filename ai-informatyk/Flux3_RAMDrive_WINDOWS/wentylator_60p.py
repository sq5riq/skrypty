import pynvml
import sys

def ustaw_wentylator(predkosc_procent):
    if not (0 <= predkosc_procent <= 100):
        print("Błąd: Prędkość musi być w przedziale od 0 do 100%.")
        return

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        nazwa_karty = pynvml.nvmlDeviceGetName(handle)
        print(f"Wykryto kartę: {nazwa_karty}")

        liczba_wentylatorow = pynvml.nvmlDeviceGetNumFans(handle)
        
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
    if len(sys.argv) > 1:
        argument = sys.argv[1].lower()
        
        if argument == "auto":
            przywroc_auto()
        elif argument.isdigit():
            ustaw_wentylator(int(argument))
        else:
            print("Nieznany parametr. Użyj: 0-100 lub auto")
    else:
        print("Podaj parametr! Przykład: python wentylator_60p.py 60 lub python wentylator_60p.py auto")

