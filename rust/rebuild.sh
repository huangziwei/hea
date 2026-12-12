#!/usr/bin/env bash
# Rebuild the hea._rs extension (crate hea-rs) from rust/ and drop the compiled
# module into the source tree (hea/_rs.*.so), where the editable install finds it.
#
# build-backend is `maturin` now, so `uv sync` / `uv pip install -e .` build the
# extension on their own and this script is only needed to refresh it in place.
# Prefer it over `maturin develop`, which can leave a stale .so behind.
#
# Sandbox note: cargo cannot write ~/.cargo here, so CARGO_HOME is redirected
# into the workdir. Network is needed on the first build (crate downloads).
set -euo pipefail
cd "$(dirname "$0")/.."

export CARGO_HOME="${CARGO_HOME:-$PWD/.cargo-home}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"

.venv/bin/maturin build --release --interpreter .venv/bin/python -o target/wheels

whl="$(ls -t target/wheels/hea-*.whl | head -1)"
rm -rf target/wheel_extract
.venv/bin/python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('target/wheel_extract')" "$whl"
# macOS 27's dyld refuses a library built with the 27 SDK whose string table
# is not 8-byte aligned, which that SDK's linker produces whenever the
# extension imports an odd number of symbols; see align_strtab.py.
if [ "$(uname)" = Darwin ]; then
    .venv/bin/python rust/align_strtab.py target/wheel_extract/hea/_rs*.so
fi
# Install by rename, never by copying over the old file: a copy keeps the
# inode, and macOS kills (SIGKILL, exit 137) every process that then maps the
# library, because the kernel's cached code signature no longer matches it.
for so in target/wheel_extract/hea/_rs*.so; do
    tmp="hea/.$(basename "$so").new"
    cp "$so" "$tmp"
    mv -f "$tmp" "hea/$(basename "$so")"
done
echo "✓ installed $(ls hea/_rs*.so) from $(basename "$whl")"
