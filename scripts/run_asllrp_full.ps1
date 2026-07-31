# run_asllrp_full.ps1
# Finish the ASLLRP four-condition evaluation locally, on your own terminal.
#
# Usage (from the repo root, D:\gitgit\sign_language_gen):
#   powershell -ExecutionPolicy Bypass -File scripts\run_asllrp_full.ps1
#
# CPU: uncapped by default - Ollama gets every core at normal priority.
# Pass -MaxCores N to throttle it back if the machine runs hot (e.g. -MaxCores 8), and
# -Conditions to pick which runs to do.
#
# Re-runnable: it skips any condition that already has a result folder.
# To force a clean re-run of everything, delete results\asllrp_* first.

param(
    [int]$MaxCores = 0,   # 0 = uncapped (all cores, normal priority)
    [string[]]$Conditions = @("asllrp_baseline", "asllrp_rag", "asllrp_context", "asllrp_context_rag", "asllrp_dict")
)

$ErrorActionPreference = "Stop"

# A run counts as done only if its folder name is EXACTLY <condition>_<timestamp> and it actually
# holds a manifest. Two reasons this is stricter than a wildcard:
#   * "asllrp_dict_context" is a prefix of "asllrp_dict_context_rag", so -Filter "$c`_*" would
#     see the longer run's folder and wrongly skip the shorter condition on a re-run.
#   * aborted runs leave an EMPTY folder behind (results\ has two already); without the manifest
#     check those look complete and the condition is silently never run.
function Test-RunComplete([string]$condition) {
    Get-ChildItem -Path "results" -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match "^$([regex]::Escape($condition))_\d{8}T\d{6}Z$" -and
                       (Test-Path (Join-Path $_.FullName "manifest.json")) } |
        Select-Object -First 1
}
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"

# Affinity mask for the first N cores, e.g. N=8 -> 0x00FF. 0 disables throttling entirely.
$affinity = if ($MaxCores -gt 0) { [IntPtr]([int]([Math]::Pow(2, $MaxCores)) - 1) } else { [IntPtr]::Zero }

function Cap-Ollama {
    if ($MaxCores -le 0) { return }   # uncapped: leave affinity and priority alone
    Get-Process ollama* -ErrorAction SilentlyContinue | ForEach-Object {
        try { $_.ProcessorAffinity = $affinity; $_.PriorityClass = 'BelowNormal' } catch {}
    }
}

# 0. Any dictionary condition needs its dictionary file to exist first. Fail loudly here rather
#    than an hour in: the placebo control is worthless if it silently runs with no glossary.
foreach ($c in $Conditions) {
    if (-not (Test-Path "configs/$c.yaml")) { continue }
    $dict = (Select-String -Path "configs/$c.yaml" -Pattern '^gloss_dictionary:\s*(\S+)' |
             Select-Object -First 1).Matches.Groups[1].Value
    if ($dict -and -not (Test-Path $dict)) {
        throw "condition '$c' needs $dict, which does not exist. Build it first:`n" +
              "  python scripts/build_gloss_dictionary.py --data-dir data/processed/asllrp --signbank data/signbank --placebo"
    }
}

# 1. Make sure Ollama is up
$up = $false
try { Invoke-WebRequest "http://localhost:11434/api/tags" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true } catch {}
if (-not $up) {
    Write-Host "Starting Ollama..."
    Start-Process $ollama serve -WindowStyle Hidden
    Start-Sleep -Seconds 6
}

# 2. If throttling was requested, keep re-applying it (the model worker respawns on load).
$capper = $null
if ($MaxCores -gt 0) {
    Write-Host "Throttling Ollama to $MaxCores core(s), BelowNormal priority."
    $capper = Start-Job -ArgumentList $affinity {
        param($aff)
        while ($true) {
            Get-Process ollama* -ErrorAction SilentlyContinue | ForEach-Object {
                try { $_.ProcessorAffinity = $aff; $_.PriorityClass = 'BelowNormal' } catch {}
            }
            Start-Sleep -Seconds 10
        }
    }
    Cap-Ollama
} else {
    Write-Host "CPU uncapped: Ollama runs on all cores at normal priority."
}

try {
    # 3. Run each condition that isn't already done. --no-nmm = gloss only (NMM isn't scored w/o gold labels).
    foreach ($c in $Conditions) {
        if (-not (Test-Path "configs/$c.yaml")) { throw "no config for condition '$c' (configs/$c.yaml)" }
        if (Test-RunComplete $c) { Write-Host "[skip] $c already has a completed run"; continue }
        Write-Host "`n[run ] $c ..."
        python scripts/run_experiment.py --config "configs/$c.yaml" --no-nmm
        Cap-Ollama
    }

    # 4. Aggregate everything into results\summary.csv
    Write-Host "`n[eval] aggregating -> results\summary.csv"
    python scripts/evaluate.py
    Write-Host "`nDONE. See results\summary.csv"
}
finally {
    if ($capper) {
        Stop-Job $capper -ErrorAction SilentlyContinue
        Remove-Job $capper -Force -ErrorAction SilentlyContinue
    }
}
