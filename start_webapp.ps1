# Heart Disease Prediction System Web Launcher
Write-Host "=========================================================="
Write-Host "   Starting Heart Disease Risk Prediction System...       "
Write-Host "=========================================================="

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# 1. Start Web Server in background if not already running
$Existing = Get-Process -Name "python", "py" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*server.py*" }
if (-not $Existing) {
    $ServerProc = Start-Process -FilePath "py" -ArgumentList "server.py" -WorkingDirectory $ScriptDir -PassThru
    Write-Host "[1/3] Local web service started (PID: $($ServerProc.Id)) on port 8000"
    Start-Sleep -Seconds 2
} else {
    $ServerProc = $Existing[0]
    Write-Host "[1/3] Web service is already active on port 8000 (PID: $($ServerProc.Id))"
}

# 2. Open Local Webapp in Browser
Write-Host "[2/3] Opening web application in your default browser..."
Start-Process "http://localhost:8000"

# 3. Start Secure Public Tunnel
Write-Host "[3/3] Establishing secure public HTTPS tunnel for your lecturer..."
$TunnelLog = Join-Path $ScriptDir "tunnel_output.log"
if (Test-Path $TunnelLog) { Remove-Item $TunnelLog -Force }

$TunnelProc = Start-Process -FilePath "ssh" -ArgumentList "-o StrictHostKeyChecking=no -R 80:127.0.0.1:8000 nokey@localhost.run" -NoNewWindow -PassThru -RedirectStandardOutput $TunnelLog

# 4. Display URLs
$PublicUrl = ""
for ($i = 0; $i -lt 12; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $TunnelLog) {
        $content = Get-Content $TunnelLog -Raw
        if ($content -match "(https://[a-zA-Z0-9.-]+\.lhr\.life)") {
            $PublicUrl = $matches[1]
            break
        }
    }
}

Write-Host "`n=========================================================="
Write-Host "   WEB APPLICATION IS LIVE                                "
Write-Host "=========================================================="

Write-Host "`nLocal Link (For you on this PC):"
Write-Host "http://localhost:8000`n"

if ($PublicUrl) {
    Write-Host "Public Link to share with your lecturer:"
    Write-Host "$PublicUrl`n"
} else {
    Write-Host "Public tunnel output saved to: $TunnelLog"
}

Write-Host "Press Ctrl+C to stop the application."

try {
    while ($true) {
        Start-Sleep -Seconds 1
        if ($ServerProc.HasExited) { break }
    }
} finally {
    Write-Host "`nShutting down server and tunnel..."
    if ($ServerProc -and -not $ServerProc.HasExited) { Stop-Process -Id $ServerProc.Id -Force }
    if ($TunnelProc -and -not $TunnelProc.HasExited) { Stop-Process -Id $TunnelProc.Id -Force }
}
