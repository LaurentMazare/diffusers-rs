#!/usr/bin/env python3
import gzip
import os
import shutil
import urllib.request

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

REPO = "Jinstudio/stable-diffusion-2-1"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")
VOCAB = "bpe_simple_vocab_16e6.txt"
VOCAB_URL = "https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz"

FILES = {
    "vae_v2.1":  "vae/diffusion_pytorch_model.safetensors",
    "unet_v2.1": "unet/diffusion_pytorch_model.safetensors",
    "clip_v2.1": "text_encoder/model.safetensors",
}

os.makedirs(DATA, exist_ok=True)

# Vocab
vocab_path = os.path.join(DATA, VOCAB)
if not os.path.exists(vocab_path):
    print("Getting vocab...")
    gz_path = vocab_path + ".gz"
    urllib.request.urlretrieve(VOCAB_URL, gz_path)
    with gzip.open(gz_path, "rb") as g, open(vocab_path, "wb") as f:
        f.write(g.read())
    os.remove(gz_path)

# Model weights
for name, path in FILES.items():
    out = os.path.join(DATA, f"{name}.safetensors")
    if os.path.exists(out):
        print(f"{name} already exists, skipping")
        continue
    print(f"Getting {name}...")
    src = hf_hub_download(REPO, path)
    if name == "clip_v2.1":
        tensors = {k: v for k, v in load_file(src).items() if "text_model" in k}
        save_file(tensors, out)
    else:
        shutil.copy(src, out)

print("Finished!")