#!/bin/bash
# Apple Silicon macOS only. Changes the project's isolated XGBoost copy.
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Faqat Apple Silicon macOS uchun."; exit 1; }
if .venv/bin/python -c "import xgboost" 2>/dev/null; then
    echo "XGBoost tayyor."
    exit 0
fi
checksum=f0d34883385b7aeefce47d23b3cc61783a66ea8ef8a3dcc5ee278381d082e982
archive=.venv/libomp.tar.gz
if [[ ! -f "$archive" ]]; then
    curl -fsSL -H 'Authorization: Bearer QQ==' "https://ghcr.io/v2/homebrew/core/libomp/blobs/sha256:$checksum" -o "$archive"
fi
echo "$checksum  $archive" | shasum -a 256 -c -
tar -xzf "$archive" -C .venv libomp/23.1.8/lib/libomp.dylib libomp/23.1.8/LICENSE.TXT
file=.venv/lib/python3.13/site-packages/xgboost/lib/libxgboost.dylib
cp "$file" "$file.local"
install_name_tool -add_rpath '@loader_path/../../../../../libomp/23.1.8/lib' "$file.local"
codesign --force -s - "$file.local"
mv "$file.local" "$file"
.venv/bin/python -c 'import xgboost; print(xgboost.__version__)'
