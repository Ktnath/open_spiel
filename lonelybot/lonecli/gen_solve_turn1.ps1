# gen_solve_turn1.ps1 — PowerShell 7+
param(
  [int]$N = 100,                        # nombre de seeds (0..N-1)
  [string]$SeedType = 'klondike-solver',
  [int]$Draw = 1,                       # turn-1
  [int]$Throttle = [Environment]::ProcessorCount,
  [string]$OutRoot = ''                 # vide => ...\open_spiel\lb_out_solve1
)

$ErrorActionPreference = 'Stop'

# chemins
$repoRoot      = Split-Path $PSScriptRoot -Parent                 # ...\lonelybot
$exe           = Join-Path $repoRoot 'target\release\lonecli.exe'
$openSpielRoot = Split-Path $repoRoot -Parent                     # ...\open_spiel
if ([string]::IsNullOrWhiteSpace($OutRoot)) {
  $OutRoot = Join-Path $openSpielRoot 'lb_out_solve1'
}

# build si nécessaire
if (-not (Test-Path $exe)) {
  Push-Location $repoRoot
  cargo build -p lonecli --release
  Pop-Location
}

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

0..($N-1) | ForEach-Object -Parallel {
  $dst = Join-Path $using:OutRoot ("solve_{0:D5}.txt" -f $_)
  if (Test-Path $dst) { return }
  # On capture TOUTE la sortie solve (petite), 1 fichier par seed
  & $using:exe solve $using:SeedType $_ $using:Draw 1> $dst 2>&1
} -ThrottleLimit $Throttle
