param(
  [int]$N = 200,                              # nombre de parties à générer
  [string[]]$SeedTypes = @('default'),        # types de seed possibles
  [int[]]$DrawSteps = @(1),                   # pioche 1 par défaut
  [string]$PlayDir = ".\lb_out_play_random"   # dossier de sortie des logs "play"
)

Write-Host "Dossier courant: $(Get-Location)"
New-Item -ItemType Directory -Force -Path $PlayDir | Out-Null

# Trouver lonecli.exe
$exeCandidates = @(
  ".\lonelybot\target\release\lonecli.exe",
  ".\lonelybot\target\release\deps\lonecli.exe"
)
$exe = $exeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) {
  $probe = Get-ChildItem -Path ".\lonelybot\target\release" -Filter "lonecli.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($probe) { $exe = $probe.FullName }
}
if (-not $exe) { throw "lonecli.exe introuvable. Compile-le dans .\lonelybot avec: cargo build --release" }

for ($i=1; $i -le $N; $i++) {
  $seed = Get-Random -Maximum 2147483647
  $type = Get-Random -InputObject $SeedTypes        # <— correction
  $draw = Get-Random -InputObject $DrawSteps        # <— correction
  $out  = Join-Path $PlayDir ("play_{0}_{1}_draw{2}.txt" -f $type,$seed,$draw)
  Write-Host ("[{0}/{1}] play {2} {3} {4} -> {5}" -f $i,$N,$type,$seed,$draw,$out)
  & $exe play $type $seed $draw *> $out
}

# Analyse: compte R qui révèlent vs non
$analyzer = ".\scan_R_reveals.py"
if (-not (Test-Path $analyzer)) {
  throw "scan_R_reveals.py introuvable à la racine. Copie-colle le script d’analyse ici."
}
$csvOut = Join-Path $PlayDir ("play_r_stats_{0}.csv" -f $N)
Write-Host "Analyse des logs play dans $PlayDir ..."
python $analyzer --root $PlayDir --workers 8 --save_csv $csvOut
Write-Host "Terminé. Résultats CSV -> $csvOut"
