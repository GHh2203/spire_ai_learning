# Compile-Time Reference Assemblies (`mod/refs/`)

Game binaries are intentionally excluded from git (`*.dll` is gitignored here).
To build `SpireAdvisor.dll` from source, place the following three assemblies from your local Slay the Spire 2 (v0.113.1) installation into this directory (or pass `-p:Sts2RefsDir=<path>` to `dotnet build`):

1. `GodotSharp.dll` — copy from `<Slay the Spire 2>/data_sts2_windows_x86_64/GodotSharp.dll`
2. `0Harmony.dll` — copy from `<Slay the Spire 2>/data_sts2_windows_x86_64/0Harmony.dll`
3. `sts2.publicized.dll` — a publicized copy of `<Slay the Spire 2>/data_sts2_windows_x86_64/sts2.dll` (used at compile time only; at runtime the game loads its own `sts2.dll` with `IgnoresAccessChecksTo("sts2")`)
