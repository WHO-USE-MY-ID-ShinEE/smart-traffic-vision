param(
  [ValidateSet("coco","accident","all")]
  [string]$Task = "all"
)
$ErrorActionPreference = "Continue"
$LogFile = "D:\WORK\codex-dong\scripts\download_watchdog_$Task.log"

function Write-Log($msg) {
  $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
  try { Add-Content -Path $LogFile -Value $line -Encoding utf8 } catch {}
  try { Write-Host $line } catch {}
}

function Get-RemoteLength([string]$url, [string]$token) {
  try {
    $h = @()
    if ($token) { $h = @("-H", "Authorization: Bearer $token") }
    $r = & curl.exe -sIL --max-time 30 @h $url 2>$null
    $vals = @($r | Select-String -Pattern '(?i)content-length:\s*(\d+)' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    if ($vals.Count -gt 0) { return [long]$vals[-1] }
  } catch {}
  return [long]0
}

function Test-ZipEocd([string]$zip) {
  if (-not (Test-Path $zip)) { return $false }
  try {
    $fs = [System.IO.File]::OpenRead($zip)
    try {
      $len = $fs.Length
      if ($len -lt 22) { return $false }
      $win = [Math]::Min([long]65557, $len)
      $fs.Seek(-$win, [System.IO.SeekOrigin]::End) | Out-Null
      $buf = New-Object byte[] $win
      $read = $fs.Read($buf, 0, $win)
      for ($i = $read - 22; $i -ge 0; $i--) {
        if ($buf[$i] -eq 0x50 -and $buf[$i+1] -eq 0x4B -and $buf[$i+2] -eq 0x05 -and $buf[$i+3] -eq 0x06) { return $true }
      }
      return $false
    } finally { $fs.Dispose() }
  } catch { return $false }
}

function Start-Download([string]$name, [string]$url, [string]$zip, [string]$token) {
  New-Item -ItemType Directory -Force -Path (Split-Path $zip) | Out-Null
  $remote = Get-RemoteLength $url $token
  Write-Log "$name 远端大小: $([math]::Round($remote/1MB,1))MB"
  $attempt = 0
  while ($true) {
    $sz = if (Test-Path $zip) { (Get-Item $zip).Length } else { 0 }
    if ($remote -gt 0 -and $sz -ge $remote -and (Test-ZipEocd $zip)) {
      Write-Log "$name 已完成: $([math]::Round($sz/1MB,1))MB"
      break
    }
    $a = @("-L", "-C", "-", "-s", "--show-error", "--speed-limit", "2048", "--speed-time", "20", "--max-time", "3600", "-o", $zip)
    if ($token) { $a += @("-H", "Authorization: Bearer $token") }
    $a += $url
    & curl.exe @a 2>&1 | Out-Null
    $code = $LASTEXITCODE
    $sz2 = if (Test-Path $zip) { (Get-Item $zip).Length } else { 0 }
    $eocd = Test-ZipEocd $zip
    Write-Log "$name attempt=$attempt exit=$code size=$([math]::Round($sz2/1MB,1))MB eocd=$eocd"
    if ($eocd) { Write-Log "$name 下载完成 (EOCD 校验通过)"; break }
    if ($code -eq 33) {
      Write-Log "$name 收到 416 但文件不完整，删除重下"
      Remove-Item $zip -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 30
    $attempt++
  }
}

function Extract-Zip([string]$name, [string]$zip, [string]$to) {
  New-Item -ItemType Directory -Force -Path $to | Out-Null
  $retry = 0
  while ($retry -lt 3) {
    Write-Log "$name 解压中 -> $to (try $retry)"
    & tar.exe -xf $zip -C $to
    if ($LASTEXITCODE -eq 0) {
      Write-Log "$name 解压完成，删除 zip"
      Remove-Item $zip -Force -ErrorAction SilentlyContinue
      return $true
    }
    Start-Sleep -Seconds 60
    $retry++
  }
  Write-Log "$name 解压失败（已重试3次）"
  return $false
}

$allTasks = @(
  @{ Name = "COCO_train2017"; Url = "http://images.cocodataset.org/zips/train2017.zip"; Zip = "$env:TEMP\coco_zips\train2017.zip"; Token = ""; ExtractTo = "D:\WORK\codex-dong\datasets\vehicle_detection\coco" },
  @{ Name = "ACCIDENT"; Url = "https://www.kaggle.com/api/v1/datasets/download/picekl/accident"; Zip = "D:\WORK\codex-dong\datasets\violations\accident\accident.zip"; Token = "KGAT_8a43a402b3dd4704eee84e87404dd375"; ExtractTo = "D:\WORK\codex-dong\datasets\violations\accident" }
)
$tasks = if ($Task -eq "all") { $allTasks } else { @($allTasks | Where-Object { $_.Name -like "$Task*" }) }

foreach ($t in $tasks) {
  Write-Log "===== 开始任务: $($t.Name) ====="
  while ($true) {
    Start-Download $t.Name $t.Url $t.Zip $t.Token
    if (Extract-Zip $t.Name $t.Zip $t.ExtractTo) { break }
    Write-Log "$($t.Name) 解压失败，删除 zip 重新下载"
    Remove-Item $t.Zip -Force -ErrorAction SilentlyContinue
  }
}
Write-Log "===== 看门狗 ($Task) 任务处理结束 ====="


