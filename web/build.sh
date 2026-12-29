#!/bin/sh
# Builds the engine and exports the network into a folder (default: the website's).
# Needs `rustup target add wasm32-unknown-unknown` and the .venv from ultimate-xos.
set -e
cd "$(dirname "$0")"
out="${1:-../../brendanbennett.github.io/src/ultimate-xos}"
cargo build --release --lib --target wasm32-unknown-unknown
mkdir -p "$out"
cp target/wasm32-unknown-unknown/release/ultimate_xos_web.wasm "$out/engine.wasm"
../ultimate-xos/.venv/bin/python export_weights.py ../ultimate-xos/best.ot "$out/weights.bin"
ls -l "$out"
