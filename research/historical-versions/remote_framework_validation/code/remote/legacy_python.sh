#!/usr/bin/env bash
run=$(cd "$(dirname "$0")" && pwd)
exec /root/miniconda3/bin/python "$run/legacy_torch.py" "$@"
