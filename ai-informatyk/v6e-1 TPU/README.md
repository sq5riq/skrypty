# FLUX.3 Image Klein (TPU)

Google Colab: wybierz środowisko **TPU**.

W czystym środowisku TPU na Colabie **torch** i **torch_tpu** są już preinstalowane w pasujących do siebie wersjach.

## Instalacja (terminal)

```bash
pip install -q "git+https://github.com/huggingface/diffusers.git" "transformers>=5.0.0" accelerate sentencepiece protobuf huggingface_hub tqdm pillow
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

Wynik: `flux3_output1024.png`.
