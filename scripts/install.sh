#!/usr/bin/env bash
# Live Voice Translator — installer for Ubuntu/Debian Linux.
# Per-language lazy downloads keep it light for weak computers:
#   ./scripts/install.sh          English only (default, smallest)
#   ./scripts/install.sh fr       + French (ar->en->fr pivot + French voice)
#   ./scripts/install.sh incoming + incoming en/fr->ar + Arabic voice
#   ./scripts/install.sh all      everything
#   ./scripts/install.sh quality  + NLLB-600M int8 (623 MB) + Whisper small
#   ./scripts/install.sh max      + NLLB-600M + Whisper large-v3-turbo (1.6 GB)
#   ./scripts/install.sh cloud    quality models (offline fallback)
#   LVT_QUALITY=1 ./scripts/install.sh   also Whisper small (quality mode)
# Downloads once, then fully offline. Builds Rust core if cargo exists;
# pure-Python fallback works without it.
set -euo pipefail
export HF_HUB_DISABLE_XET=1  # avoid HuggingFace xet download stalls
cd "$(dirname "$0")/.."
ROOT="$PWD"
WANT="${1:-en}"

echo "== 1/6 System packages (needs sudo) =="
# apt-get update is best-effort: a broken third-party repo (e.g. a
# repository with no Release file) must not stop the install when the
# other repos work and the packages below are already present.
if ! sudo apt-get update -qq; then
  echo "⚠ apt-get update reported errors (a third-party repository may be broken)."
  echo "  Continuing anyway — installing packages from the working repositories."
fi
sudo apt-get install -y python3 python3-venv python3-tk pulseaudio-utils espeak-ng ffmpeg

echo "== 2/6 Python environment =="
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt

fetch_mt() {  # $1=pair ar_en  $2=version 1_0
  pair="$1"; dest="models/$(echo "$pair" | tr _ -)"
  if [ ! -f "$dest/model/model.bin" ]; then
    echo "Downloading MT $pair ..."
    mkdir -p .tmp
    curl -sL -A "Mozilla/5.0" -o ".tmp/$pair.argosmodel" \
      "https://argos-net.com/v1/translate-$pair-$2.argosmodel"
    PAIR="$pair" .venv/bin/python - <<'PYEOF'
import zipfile, shutil, pathlib, os
pair = os.environ["PAIR"]
ex = pathlib.Path(".tmp/extract") / pair
zipfile.ZipFile(f".tmp/{pair}.argosmodel").extractall(ex)
src = next(ex.iterdir())
dest = pathlib.Path("models") / pair.replace("_", "-")
dest.mkdir(parents=True, exist_ok=True)
shutil.copytree(src / "model", dest / "model", dirs_exist_ok=True)
shutil.copy(src / "sentencepiece.model", dest / "sentencepiece.model")
shutil.rmtree(ex)
os.remove(f".tmp/{pair}.argosmodel")
print("MT ready:", dest)
PYEOF
  fi
}

echo "== 3/6 Translation models (offline after download) =="
mkdir -p models
fetch_mt ar_en 1_0
case "$WANT" in fr|all) fetch_mt en_fr 1_9 ;; esac
case "$WANT" in incoming|all) fetch_mt en_ar 1_0; fetch_mt fr_en 1_9 ;; esac

echo "== 4/6 Piper voices (per language, lazy) =="
VOICES="en_US-lessac-medium en_US-amy-low"
case "$WANT" in fr|all) VOICES="$VOICES fr_FR-siwis-medium" ;; esac
case "$WANT" in incoming|all) VOICES="$VOICES ar_JO-kareem-medium" ;; esac
.venv/bin/python -m piper.download_voices --download-dir models $VOICES

echo "== 5/6 Whisper + NLLB models =="
case "$WANT" in quality|max|cloud)
  if [ ! -f models/nllb-600m-int8/model.bin ] && [ ! -f models/nllb-600m-ocjs/model.bin ]; then
    echo "Downloading NLLB-200 distilled 600M int8 (~623 MB, CC-BY-NC)..."
    mkdir -p models/nllb-600m-int8
    for f in config.json model.bin sentencepiece.bpe.model shared_vocabulary.txt special_tokens_map.json tokenizer_config.json; do
      curl -sL -o "models/nllb-600m-int8/$f" \
        "https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main/$f"
    done
  fi
  echo "NLLB ready: models/nllb-600m-int8"
  # OCJS orbit pruning: ar/en/fr exact subspace, 623 -> 446 MB,
  # lesson terms 34/34 measured. Full model removed to save disk
  # on weak devices (set LVT_KEEP_FULL_NLLB=1 to keep it).
  if [ ! -f models/nllb-600m-ocjs/model.bin ] && [ -f models/nllb-600m-int8/model.bin ]; then
    .venv/bin/python scripts/prune_nllb.py
  fi
  if [ -z "${LVT_KEEP_FULL_NLLB:-}" ] && [ -f models/nllb-600m-ocjs/model.bin ]; then
    rm -rf models/nllb-600m-int8
    echo "OCJS NLLB ready: models/nllb-600m-ocjs (full model removed)"
  fi
  ;;
esac
WANT="$WANT" .venv/bin/python - <<'PYEOF'
import os
from faster_whisper import WhisperModel
want = os.environ.get("WANT", "en")
models = ["tiny", "base"]
if want in ("quality", "cloud") or os.environ.get("LVT_QUALITY"):
    models.append("small")
if want == "max":
    models.append("deepdml/faster-whisper-large-v3-turbo-ct2")
for m in models:
    WhisperModel(m, device="cpu", compute_type="int8")
    print("Whisper", m, "ready")
PYEOF

echo "== 6/6 Rust core (optional but recommended) =="
if command -v cargo >/dev/null 2>&1; then
  (cd rust && cargo build --release) && echo "Rust core built: rust/target/release/lvt-core" \
    || echo "⚠ Rust build failed — Python fallback still works (./run.sh --python)"
else
  echo "cargo not found — skipping Rust core. Install Rust: https://rustup.rs"
  echo "Then: cd rust && cargo build --release"
  echo "Python fallback works without it."
fi

echo "== 6/6 Rust core (optional but recommended) =="
if command -v cargo >/dev/null 2>&1; then
  (cd rust && cargo build --release) && echo "Rust core built: rust/target/release/lvt-core" \
    || echo "⚠ Rust build failed — Python fallback still works (./run.sh --python)"
else
  echo "cargo not found — skipping Rust core. Install Rust: https://rustup.rs"
  echo "Then: cd rust && cargo build --release"
  echo "Python fallback works without it."
fi

chmod +x scripts/*.sh run.sh 2>/dev/null || true
echo
echo "✓ Installed in $ROOT"
echo "  Next: ./scripts/setup-virtual-mic.sh   then   ./run.sh"
echo "  French: ./run.sh --lang fr    Incoming Arabic: ./run.sh --incoming text"
