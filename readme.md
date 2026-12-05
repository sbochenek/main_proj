instalacja

py -3.12 -m venv .venv_12

# dla obslugi CUDA  z kart graficznych
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install ultralytics supervision trackers PyQt5 lap
pip install -U "yt-dlp[default]"

winget install DenoLand.Deno