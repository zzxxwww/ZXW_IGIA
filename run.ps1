param([ValidateSet('check','train','evaluate','figures','app')][string]$Action='check')
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$pythonPath=$null
$candidates=@()
if($env:IGIA_PYTHON){$candidates+=$env:IGIA_PYTHON}
$candidates+=(Join-Path $PSScriptRoot '.venv\Scripts\python.exe')
$parentRoot=Split-Path $PSScriptRoot -Parent
$candidates+=(Join-Path $parentRoot '缓存\03_前期核验与说明档案\IGIA验证\2026-12-01_第一步\.venv\Scripts\python.exe')
foreach($candidate in $candidates){if(Test-Path -LiteralPath $candidate -PathType Leaf){$pythonPath=$candidate;break}}
if(-not $pythonPath){
  $found=Get-Command python -ErrorAction SilentlyContinue
  if($found){$pythonPath=$found.Source}
}
if(-not $pythonPath){throw 'Python environment not found. Please see README.md to set up .venv.'}
Push-Location -LiteralPath $PSScriptRoot
try { & $pythonPath -u (Join-Path $PSScriptRoot 'run.py') --action $Action; $resultCode=$LASTEXITCODE }
finally { Pop-Location }
exit $resultCode
