#!/bin/sh
cd "$(dirname "$0")" || exit 1
exec python3.12 -B -X utf8 workshop/start.py "$@"
