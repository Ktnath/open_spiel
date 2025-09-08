# gen_turn1_parallel.ps1 — PowerShell 7+
param(
  [int]$N = 100000,                        # nombre de deals à générer
  [string]$SeedType = 'klondike-solver',
  [int]$Draw = 1,                           # turn-1
  [int]$ShardSize = 1000,                   # seeds par sous-dossier
  [int]$Throttle = [Environment]::ProcessorCount
)

$ErrorActionPreference = 'Stop'

# Chemins (binaire à la racine du repo lonelybot)
$repoRoot      = Split-Path $PSScriptRoot -Parent
$exe           = Join-Path $repoRoot 'target\release\lonecli.exe'
$openSpielRoot = Split-Path $repoRoot -Parent
$outRoot       = Join-Path $openSpielRoot 'lb_out_turn1'

# Build si nécessaire
if (-not (Test-Path $exe)) {
  Write-Host 'Building lonecli (release) at repo root...'
  Push-Location $repoRoot
  cargo build -p lonecli --release
  Pop-Location
}
if (-not (Test-Path $exe)) { throw "Build failed: $exe not found" }

# Dossier de sortie
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

# PARALLÈLE (⚠️ pas de -ArgumentList ; on utilise $using:)
0..($N-1) | ForEach-Object -Parallel {
  $sub = ('{0:D4}' -f [int]($_ / $using:ShardSize))
  $dir = Join-Path $using:outRoot $sub
  if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

  $dst = Join-Path $dir ("graph_K1-{0}.csv" -f $_)
  if (Test-Path $dst) { return }  # reprise

  & $using:exe graph $using:SeedType $_ $using:Draw $dst `
      1> ($dst + '.log') `
      2> ($dst + '.err')
} -ThrottleLimit $Throttle
