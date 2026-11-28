#!/bin/sh
# Mojo -> LLVM IR -> Enzyme -> binary
set -e
rm -f "$(dirname "$(readlink -f "$0")")/cornell.bin"
S=$(dirname "$(readlink -f "$0")")
E=$HOME/src/Enzyme/build/Enzyme/LLVMEnzyme-23.so
RT=$(find "$HOME/work/gonzales/.venv" -name libKGENCompilerRTShared.so -printf "%h\n" -quit)
(cd "$HOME/work/gonzales" && uv run mojo build --emit llvm "$S/cornell.mojo" -o "$S/cornell.ll")
opt -load-pass-plugin="$E" -passes=enzyme "$S/cornell.ll" -o "$S/cornell.enz.bc" 2> "$S/enzyme.log"
clang -O2 -w "$S/cornell.enz.bc" -L"$RT" -lKGENCompilerRTShared -Wl,-rpath,"$RT" -lm -o "$S/cornell.bin"
