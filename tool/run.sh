#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <msa.fasta> <out.nwk> <threads>" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
device="${NBB_DEVICE:-auto}"
case "$device" in
  auto|cpu|gpu) ;;
  *) echo "NBB_DEVICE must be auto, cpu, or gpu" >&2; exit 2 ;;
esac

if [[ "$device" != cpu && -x "$script_dir/treebuild_gpu" ]]; then
  # The combined executable performs its own runtime probe and falls back in
  # auto mode, avoiding a second CUDA context creation on every timed run.
  exec "$script_dir/treebuild_gpu" "$1" "$2" "$3"
elif [[ "$device" == gpu ]]; then
  echo "NBB_DEVICE=gpu requested, but the CUDA executable was not built" >&2
  exit 3
fi

if [[ -x "$script_dir/treebuild_cpu" ]]; then
  exec "$script_dir/treebuild_cpu" "$1" "$2" "$3"
fi
echo "CinderTree is not built; run $script_dir/build.sh first" >&2
exit 4
