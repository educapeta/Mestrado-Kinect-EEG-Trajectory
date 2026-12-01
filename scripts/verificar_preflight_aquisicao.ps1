param(
    [int]$Sessao = 1
)

# Preflight da aquisicao 4x4x4x2 (ME 4 + pausa 4 + MI 4 + pausa 2).
# Uso:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verificar_preflight_aquisicao.ps1 -Sessao 1

$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $raiz
$env:PYTHONPATH = "$raiz;$raiz\src\mestradopy;$raiz\src\mestradopy\core;$raiz\src\mestradopy\tools;$raiz\src\mestradopy\eeg"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $raiz ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Venv nao encontrado em $py" }

Write-Host "=== PREFLIGHT AQUISICAO 4x4x4x2 - sessao $Sessao ==="
Write-Host ""

Write-Host "[1/6] higiene da raiz..."
powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $raiz "scripts\verificar_raiz.ps1")
if ($LASTEXITCODE -ne 0) { throw "raiz suja" }

Write-Host "[2/6] consistencia do protocolo..."
& $py -c "import sys; sys.path.insert(0,'src/mestradopy/core'); import eeg_motor_paradigm as p; q=p.validar_planejamento(); print(q); assert q['trial_sec']==14.0; assert q['pausa_me_sec']==4.0; assert q['pausa_pos_mi_sec']==2.0; assert q['classes']==4; print('PROTOCOLO_OK')"
if ($LASTEXITCODE -ne 0) { throw "protocolo inconsistente" }

Write-Host "[3/6] calibracoes aux0/aux1 e Kinect..."
& $py "src\mestradopy\tools\handmvnet_video_record.py" --dry-run
if ($LASTEXITCODE -ne 0) { throw "calibracao/cameras auxiliares falhou" }

Write-Host "[4/6] Kinect RGB (5 s)..."
& $py "src\mestradopy\tools\preview_kinect.py" --sem-janela --duracao-s 5
if ($LASTEXITCODE -ne 0) { throw "Kinect RGB nao entregou frames" }

Write-Host "[5/6] arquivos de calibracao..."
$calibs = @(
    "configs\calibracao\camera_alignment.npz",
    "configs\calibracao\kinect_intrinsics.npz",
    "configs\calibracao\stereo_calibration_aux1.npz",
    "configs\calibracao\aux_handedness_flip.json"
)
foreach ($c in $calibs) {
    if (-not (Test-Path (Join-Path $raiz $c))) { throw "calibracao ausente: $c" }
    Write-Host "  OK $c"
}

Write-Host "[6/6] espaco em disco..."
$drive = Get-PSDrive -Name C
$livreGb = [math]::Round($drive.Free / 1GB, 1)
Write-Host "  C: $livreGb GB livres"
if ($livreGb -lt 5) { throw "menos de 5 GB livres em C:" }

Write-Host ""
Write-Host "PREFLIGHT_AQUISICAO_OK para a sessao $Sessao."
Write-Host "Proximo passo:"
Write-Host "  .\.venv\Scripts\python.exe src\mestradopy\core\eeg_motor_paradigm.py --source gnautilus --sessao $Sessao --participante S01 --aux-cameras 0,1 --gravar-videos --video-fps 10 --pausa-bloco-sec 0"
