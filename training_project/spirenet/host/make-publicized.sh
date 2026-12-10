#!/usr/bin/env bash
# Regenerates host/publicized/sts2.dll (compile-time reference only) from the pinned host/game/sts2.dll.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dotnet run --project "$here/tools/Publicizer/Publicizer.csproj" -c Release -- \
  "$here/game/sts2.dll" "$here/publicized/sts2.dll" \
  --expect-sha256 ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d
