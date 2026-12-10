#!/bin/sh
# Fetch the RISC-V bare-metal GCC used by the differential harness.
#
# Downloads xPack GNU RISC-V Embedded GCC 15.2.0-1 (riscv-none-elf)
# and unpacks it under $RISKY_SCRATCH (default ~/workspace/scratch),
# then creates the riscv64-unknown-elf-* symlinks the runner uses
# for `nm`. Idempotent: skips the download/extract if already there.
#
# The toolchain is a build-time dependency, not part of the repo:
# nothing under $RISKY_SCRATCH is committed.
set -eu

SCRATCH="${RISKY_SCRATCH:-$HOME/workspace/scratch}"
VERSION="15.2.0-1"
TARBALL="xpack-riscv-none-elf-gcc-${VERSION}-linux-x64.tar.gz"
URL="https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v${VERSION}/${TARBALL}"
DIR="${SCRATCH}/xpack-riscv-none-elf-gcc-${VERSION}"

mkdir -p "$SCRATCH"
if [ ! -f "${SCRATCH}/${TARBALL}" ]; then
    echo "fetch-toolchain: downloading ${URL}"
    curl -fL -o "${SCRATCH}/${TARBALL}" "$URL"
else
    echo "fetch-toolchain: tarball already present, skipping download"
fi
if [ ! -d "$DIR" ]; then
    echo "fetch-toolchain: extracting to ${DIR}"
    tar -xzf "${SCRATCH}/${TARBALL}" -C "$SCRATCH"
else
    echo "fetch-toolchain: already extracted, skipping"
fi

mkdir -p "${SCRATCH}/tcbin"
for tool in gcc objdump ar nm objcopy readelf; do
    ln -sf "${DIR}/bin/riscv-none-elf-${tool}" "${SCRATCH}/tcbin/riscv64-unknown-elf-${tool}"
done

echo "fetch-toolchain: toolchain at ${DIR}"
echo "fetch-toolchain: add to PATH: ${DIR}/bin"
echo "fetch-toolchain: symlinks in ${SCRATCH}/tcbin"
"${DIR}/bin/riscv-none-elf-gcc" --version | head -1
