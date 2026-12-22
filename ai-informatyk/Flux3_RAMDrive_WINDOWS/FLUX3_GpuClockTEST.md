# FLUX.3 Image Klein – Test wydajności NVIDIA RTX A2000

## Porównanie czasu generowania obrazów przy różnych taktowaniach GPU (210 MHz / 795 MHz) w rozdzielczościach (512 / 1024 / 2048 px)

### Windows 11 | PowerShell | RAMDisk | RTX A2000 6 GB

**Parametry testu:**
- **GPU:** NVIDIA RTX A2000 6 GB
- **Taktowanie GPU:** 210 MHz oraz 795 MHz
- **Rozdzielczości:** 512×512, 1024×1024, 2048×2048
- **Wentylator:** 60% (około 4500 RPM)
- **Model:** FLUX.3 Image Klein

## Skrypt testowy PowerShell
```powershell
# fun Speed 60% - A2000 4500 RPM
python.exe .\wentylator_60p.py 60

$prompt = "A weathered ceramic espresso cup with rising steam, close-up on a dark oak café counter. Morning sunlight from a side window casts long diagonal shadows, shallow depth of field, 50mm lens look, realistic glaze and wood grain."

nvidia-smi -lgc 210,210
python R:\flux3_512.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt
nvidia-smi -lgc 795,795
python R:\flux3_512.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt

nvidia-smi -lgc 210,210
python R:\flux3_1024.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt
nvidia-smi -lgc 795,795
python R:\flux3_1024.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt

nvidia-smi -lgc 210,210
python R:\flux3_2048.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt
nvidia-smi -lgc 795,795
python R:\flux3_2048.py --model R:\FLUX3 --cpu --seed 42 --prompt $prompt

#rest GPU clock
nvidia-smi -rgc
#reset FUN speeed 
python.exe .\wentylator_60p.py auto

# $script_url = "https://raw." + "githubusercontent.com" + "/sq5riq/skrypty/main/ai-informatyk/colab_GPU/flux3_2048_ramdisk.py"
# (Invoke-WebRequest -Uri $script_url).Content -replace "WIDTH, HEIGHT = 2048, 2048", "WIDTH, HEIGHT = 512, 512" | Set-Content -Path "R:\flux3.py" -Encoding UTF8
# https://github.com/sq5riq/skrypty/blob/main/ai-informatyk/Flux3_RAMDrive_WINDOWS/wentylator_60p.py
```
