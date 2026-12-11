# Regenerates host\publicized\sts2.dll (compile-time reference only) from the pinned host\game\sts2.dll.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
dotnet run --project "$here\tools\Publicizer\Publicizer.csproj" -c Release -- `
  "$here\game\sts2.dll" "$here\publicized\sts2.dll"
if ($LASTEXITCODE -ne 0) { throw "Publicizer failed with exit code $LASTEXITCODE" }
