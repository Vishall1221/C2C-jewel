#!/usr/bin/env bash
# One-time setup on a Mac with Apple silicon (M1 / M2 / M3 / M4), macOS 14 or newer.
#   bash setup_mac.sh
# Then: put your Google Cloud project id in config.toml (GCP_PROJECT) and log in once:
#   gcloud auth application-default login
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3.12}"     # Python 3.12: PyAV and ONNX Runtime ship Apple-silicon wheels for it
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3.12 not found. Install it with:  brew install python@3.12"
  exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
  echo "Warning: this is not an arm64 shell (Rosetta?). The GPU (MPS) needs a native arm64 Python."
fi

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps rtmlib==0.0.16          # pose; --no-deps avoids a second OpenCV
python -c "import torch; print('torch', torch.__version__, '| Apple GPU (MPS):', torch.backends.mps.is_available())"
python -m c2c setup                                     # downloads every model into models/

echo
echo "Done. Next:"
echo "  1. config.toml -> [gemini] GCP_PROJECT = \"your-project-id\" (GCP_LOCATION stays \"global\")"
echo "  2. gcloud auth application-default login      (Google Cloud SDK: brew install --cask google-cloud-sdk)"
echo "  3. source .venv/bin/activate"
echo "     python -m c2c jewellery --video \"/path/to/video.mp4\""
