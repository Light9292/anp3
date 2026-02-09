# Script di avvio per il server API ANPR locale
#
# PREREQUISITI:
# 1. Installare le dipendenze aggiuntive (solo la prima volta):
#    C:/Users/scugl/Desktop/anpr_system/.conda/python.exe -m pip install fastapi "uvicorn[standard]" python-multipart
#
# 2. Avere un modello YOLO (es: models/yolo_plate.pt)
#
# UTILIZZO:
#   .\run_api.ps1
#   oppure specificare modello YOLO custom:
#   .\run_api.ps1 -YoloModel "C:\path\to\your\model.pt"
#
# Poi testa con Postman:
#   POST http://127.0.0.1:8000/anpr
#   Body -> form-data -> image (tipo File)
#

param(
    [string]$YoloModel = "",
    [string]$ServerHost = "127.0.0.1",
    [int]$Port = 8000
)

$PythonExe = "C:/Users/scugl/Desktop/anpr_system/.conda/python.exe"
$ApiScript = Join-Path $PSScriptRoot "anpr_system\api_server.py"

if (-not (Test-Path $ApiScript)) {
    Write-Host "File non trovato: $ApiScript" -ForegroundColor Red
    exit 1
}

# Costruisci il comando
$Args = @(
    $ApiScript,
    "--host", $ServerHost,
    "--port", $Port
)

if ($YoloModel -ne "") {
    $Args += "--yolo-model"
    $Args += $YoloModel
}

Write-Host "Avvio server API ANPR..." -ForegroundColor Green
Write-Host "   Host: $ServerHost" -ForegroundColor Cyan
Write-Host "   Port: $Port" -ForegroundColor Cyan
if ($YoloModel -ne "") {
    Write-Host "   YOLO: $YoloModel" -ForegroundColor Cyan
}
Write-Host ""
Write-Host "Endpoints disponibili:" -ForegroundColor Yellow
Write-Host "   GET  http://$($ServerHost):$($Port)/health" -ForegroundColor White
Write-Host "   POST http://$($ServerHost):$($Port)/anpr" -ForegroundColor White
Write-Host ""
Write-Host "Test con Postman:" -ForegroundColor Yellow
Write-Host "   1. POST http://$($ServerHost):$($Port)/anpr" -ForegroundColor White
Write-Host "   2. Body -> form-data" -ForegroundColor White
Write-Host "   3. Key: 'image' (tipo File)" -ForegroundColor White
Write-Host "   4. Query params (opzionali):" -ForegroundColor White
Write-Host "      - constrain_italian=true" -ForegroundColor Gray
Write-Host "      - save_debug_crops=false" -ForegroundColor Gray
Write-Host "      - bbox_padding=0.15" -ForegroundColor Gray
Write-Host ""
Write-Host "Premi Ctrl+C per fermare il server" -ForegroundColor Yellow
Write-Host ""

# Avvia server
& $PythonExe @Args
