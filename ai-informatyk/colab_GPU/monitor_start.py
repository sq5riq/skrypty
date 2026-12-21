import datetime
import os
import subprocess

# Zatrzymanie ewentualnych starych procesów dmon przed startem
subprocess.run("pkill -f 'nvidia-smi dmon'", shell=True)

try:
  gpu_raw = (
      subprocess.check_output(
          "nvidia-smi --query-gpu=name --format=csv,noheader", shell=True
      )
      .decode("utf-8")
      .strip()
  )
  gpu_short = (
      gpu_raw.replace("NVIDIA ", "").replace("Tesla ", "").replace(" ", "-")
  )
except Exception:
  gpu_short = "NoGPU"

now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1)))
timestamp = now.strftime("%Y%m%d_%H%M")
log_filename = f"flux3_{timestamp}_Colab-{gpu_short}_raport.txt"

init_cmd = f"""
echo "=== RAPORT DIAGNOSTYCZNY: {timestamp} | GPU: {gpu_short} ===" > {log_filename}
echo -e "\\n--- 1. STAN POCZĄTKOWY GPU (nvidia-smi) ---" >> {log_filename}
nvidia-smi >> {log_filename} 2>&1

echo -e "\\n--- 2. PAMIĘĆ RAM CPU (free -h) ---" >> {log_filename}
free -h >> {log_filename} 2>&1

echo -e "\\n--- 3. ZAJĘTOŚĆ RAMDISK (/mnt/ramdisk) ---" >> {log_filename}
if [ -d "/mnt/ramdisk" ]; then
    df -h /mnt/ramdisk >> {log_filename} 2>&1
else
    echo "Katalog /mnt/ramdisk nie istnieje." >> {log_filename}
fi

echo -e "\\n--- 4. TELEMETRIA W CZASIE RZECZYWISTYM (nvidia-smi dmon -s put) ---" >> {log_filename}
"""
subprocess.run(init_cmd, shell=True)
subprocess.Popen(
    f"nohup nvidia-smi dmon -s put >> {log_filename} 2>&1 &", shell=True
)

print(f"✅ Start logowania z GitHuba -> {log_filename}")
