# test_seed_batch.ps1
$exe = "C:\Users\klondikeresearch\open_spiel\lonelybot\target\release\lonecli.exe"
$dir = "C:\Users\klondikeresearch\open_spiel\lb_out_solve1"
function Clean([string]$t) {
  ($t -split "`r?`n" | ?{
    $_ -and ($_ -notmatch '^Run in ') -and ($_ -notmatch '^Statistic') -and
    ($_ -notmatch '^Total visit:') -and ($_ -notmatch '^Transposition hit:') -and
    ($_ -notmatch '^Miss state:') -and ($_ -notmatch '^Max depth search:')
  }) -join "`n"
}
$files = Get-ChildItem $dir -Filter solve_*.txt | Get-Random -Count 50
$ok=0; $ko=0
foreach($f in $files){
  $m = [int]($f.BaseName -replace '^solve_','')
  $fileBody = Clean (Get-Content -Raw -LiteralPath $f.FullName)
  $runBody  = Clean ((& $exe solve klondike-solver $m 1) | Out-String)
  if($fileBody -eq $runBody){ $ok++ } else { $ko++; "$($f.Name) mismatch" }
}
"OK=$ok  KO=$ko"
