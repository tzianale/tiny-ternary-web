#!/bin/sh
# Build the static site into dist/. Needs the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.130.
set -eu
cd "$(dirname "$0")"
# keep local paths out of the binary
RUSTFLAGS="--remap-path-prefix=$PWD=. --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$(rustc --print sysroot)=rust" \
    cargo build --release --locked --target wasm32-unknown-unknown -p tiny-ternary-web
rm -rf dist
mkdir dist
wasm-bindgen --target web --no-typescript --remove-producers-section --remove-name-section --out-dir dist --out-name tiny_ternary \
    target/wasm32-unknown-unknown/release/tiny_ternary_web.wasm
cp web/* model/model.bin LICENSE dist/
