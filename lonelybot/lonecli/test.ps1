# test.ps1 — PowerShell 7
$ErrorActionPreference = 'Stop'

# Chemins
$repoRoot      = Split-Path $PSScriptRoot -Parent                     # ...\open_spiel\lonelybot
$exe           = Join-Path $repoRoot 'target\release\lonecli.exe'     # binaire attendu
$openSpielRoot = Split-Path $repoRoot -Parent                         # ...\open_spiel
$outDir        = Join-Path $openSpielRoot 'lb_out_turn1\0000'

# Build si nécessaire (depuis la racine du repo lonelybot)
if (-not (Test-Path $exe)) {
  Write-Host 'Building lonecli (release) at repo root...'
  Push-Location $repoRoot
  cargo build -p lonecli --release
  Pop-Location
}
if (-not (Test-Path $exe)) { throw "Build failed: $exe not found" }

# Dossier sortie
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Générer 1 deal (seed=338, turn-1)
$dst = Join-Path $outDir 'graph_K1-338.csv'
& $exe graph 'klondike-solver' 338 1 $dst 1> ($dst + '.log') 2> ($dst + '.err')

Write-Host "OK -> $dst"
