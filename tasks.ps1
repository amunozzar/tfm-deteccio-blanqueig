# Executa una tasca del projecte. Exemples:
#   .\tasks.ps1                (llista les tasques)
#   .\tasks.ps1 bloc0 entorn
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
python -m tfm_aml @args
exit $LASTEXITCODE
