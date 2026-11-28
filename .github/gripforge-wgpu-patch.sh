#!/usr/bin/env bash
# GripForge fork: builds this branch against a branch of the GripForge wgpu fork (gripforgeai/wgpu), as a consumer
# patches it in. Every crate of the wgpu workspace that bevy pulls comes from that branch (one copy of each).
set -euo pipefail
branch=$1
mkdir -p .cargo
{
  echo '[patch.crates-io]'
  for c in wgpu wgpu-core wgpu-hal wgpu-types naga wgpu-naga-bridge wgpu-core-deps-wasm wgpu-core-deps-apple wgpu-core-deps-windows-linux-android wgpu-core-deps-emscripten; do
    echo "$c = { git = \"https://github.com/gripforgeai/wgpu\", branch = \"$branch\" }"
  done
} >> .cargo/config.toml
cat .cargo/config.toml
