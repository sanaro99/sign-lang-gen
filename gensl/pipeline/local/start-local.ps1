# Runs GenSL fully on one Windows PC: Unsloth Studio serves a small Gemma 4 model, then the GenSL service starts.
# Nothing paid is used. Steps and background: gensl/pipeline/local/README.md
#
# Start: powershell -ExecutionPolicy Bypass -File gensl\pipeline\local\start-local.ps1
# Stop:  close the "GenSL service" window, then run the same command with -Stop to stop Unsloth.
#
# Paths default to this checkout. Override any of them, for example:
#   ... start-local.ps1 -Python D:\venvs\gensl\Scripts\python.exe
param(
  [switch]$Stop,
  [string]$Model   = 'unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL',
  [int]$Port       = 8889,                                   # Unsloth Studio's own app uses 8888
  [string]$Unsloth = "$env:USERPROFILE\.unsloth\studio\bin\unsloth.exe",
  [string]$Service = (Join-Path $PSScriptRoot '..\service'),
  [string]$Python  = (Join-Path $PSScriptRoot '..\service\.venv\Scripts\python.exe'),
  # Logs, the Unsloth process id and Unsloth's API key. Kept OUTSIDE the repository on purpose:
  # the key file and Unsloth's log both contain the key. Never commit this folder.
  [string]$Local   = "$env:LOCALAPPDATA\gensl-local"
)

$ErrorActionPreference = 'Stop'
$Service = (Resolve-Path $Service).Path
$KeyFile = "$Local\unsloth-key.txt"
$PidFile = "$Local\unsloth.pid"
$ModelName = ($Model -split ':')[0]
New-Item -ItemType Directory -Force $Local | Out-Null

if ($Stop) {
  if (Test-Path $PidFile) { taskkill /T /F /PID (Get-Content $PidFile) | Out-Null; Remove-Item $PidFile; 'Unsloth stopped.' }
  else { 'No Unsloth process recorded.' }
  return
}

function Test-Model {
  if (-not (Test-Path $KeyFile)) { return $false }
  $k = (Get-Content $KeyFile -Raw).Trim()
  $b = @{ model = $ModelName; messages = @(@{ role = 'user'; content = 'Say OK.' }); max_tokens = 5 } | ConvertTo-Json -Depth 4
  try { Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json' `
          -Body $b -Headers @{Authorization = "Bearer $k"} -TimeoutSec 120 | Out-Null; return $true } catch { return $false }
}

# 1. Unsloth Studio with the model (skipped if it already answers)
if (Test-Model) { "Unsloth already serving the model on port $Port." }
else {
  "Starting Unsloth Studio with $Model on port $Port (the first start downloads about 5 GB)..."
  $out = "$Local\unsloth.out.log"
  # --disable-tools: without it Unsloth adds about 1,700 tokens of tool instructions to every request.
  $p = Start-Process -FilePath $Unsloth -WindowStyle Hidden -PassThru `
         -ArgumentList 'run','--model',$Model,'--api-only','--port',$Port,'--max-seq-length','8192','--disable-tools' `
         -RedirectStandardOutput $out -RedirectStandardError "$Local\unsloth.err.log"
  Set-Content $PidFile $p.Id
  $deadline = (Get-Date).AddMinutes(20)
  while (-not (Select-String -Path $out -Pattern 'Model loaded:' -Quiet -ErrorAction SilentlyContinue)) {
    if ($p.HasExited) { throw "Unsloth exited. See $Local\unsloth.err.log" }
    if ((Get-Date) -gt $deadline) { throw "Model did not load in 20 minutes. See $out" }
    Start-Sleep 3
  }
  # Unsloth prints its API key once at start; keep it in a local file, never on screen.
  $m = Select-String -Path $out -Pattern 'sk-unsloth-[A-Za-z0-9_\-]+' | Select-Object -First 1
  if ($m) { Set-Content -Path $KeyFile -Value $m.Matches[0].Value -NoNewline -Encoding ascii }
  if (-not (Test-Model)) { throw "Unsloth started but the model does not answer. See $out" }
  'Model ready.'
}

# 2. GenSL service on http://127.0.0.1:8788 in its own window (settings: gensl\pipeline\config.json)
$cmd = "`$env:HF_HUB_OFFLINE='1'; `$env:SLG_LLM_API_KEY=(Get-Content '$KeyFile' -Raw).Trim(); " +
       "`$Host.UI.RawUI.WindowTitle='GenSL service'; Set-Location '$Service'; & '$Python' app.py"
Start-Process powershell -ArgumentList '-NoExit','-NoProfile','-Command',$cmd
'GenSL service starting in its own window. Check http://127.0.0.1:8788/health'
