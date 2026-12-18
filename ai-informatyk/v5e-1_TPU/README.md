# FLUX.3 Image Klein (TPU)

Google Colab: wybierz środowisko **TPU**.

## Instalacja (terminal)

```bash
python -m pip install -U \
  torch torch_tpu \
  diffusers transformers accelerate \
  huggingface_hub safetensors \
  sentencepiece protobuf pillow tqdm
```


## Hugging Face

1. Uzyskaj dostęp do [modelu](https://huggingface.co/black-forest-labs/flux-3-image-klein) i utwórz [token Read](https://huggingface.co/settings/tokens).
2. W terminalu:

```bash
hf auth login
hf auth whoami
```

## Uruchomienie

```bash
python flux3.py
```

Wynik: `flux3_output768.png`.
