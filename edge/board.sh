#!/bin/sh
# Builds for ARM Linux, copies the program and a model to a board, and measures there.
#   ./board.sh user@board model.dxe [directory on the board, by default duplex-edge in the home directory]
set -eu
[ $# -ge 2 ] || { sed -n '2,3p' "$0"; exit 1; }
board=$1 model=$2 dir=${3:-duplex-edge} target=aarch64-unknown-linux-musl
[ -f "$model" ] || { echo "$model does not exist; make it with: duplex-edge pack MODEL_DIR $model" >&2; exit 1; }
model=$(cd "$(dirname "$model")" && pwd)/$(basename "$model")
cd "$(dirname "$0")"
rustup target add $target 2>/dev/null
RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=yes" cargo build --release --locked --bin duplex-edge --target $target
# One connection for everything, so that a password is asked for once.
talk="-o ControlMaster=auto -o ControlPath=/tmp/duplex-%C -o ControlPersist=60"
ssh $talk "$board" "[ \"\$(uname -m)\" = aarch64 ] || { echo 'this board is not 64-bit ARM Linux' >&2; exit 1; }; mkdir -p '$dir'; free -m; df -h '$dir'"
scp $talk "${CARGO_TARGET_DIR:-target}/$target/release/duplex-edge" "$model" "$board:$dir/"
name=$(basename "$model")
ssh $talk "$board" "cd '$dir' && ./duplex-edge bench '$name'"
echo "To talk to it:  ssh -t $board \"cd '$dir' && ./duplex-edge chat '$name'\""
