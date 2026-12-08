# One-shot, launched from HKCU\...\RunOnce at the next sign-in: start Orca, then wake the lab chat.
$log = "$PSScriptRoot\..\runs\resume_after_reboot.log"
function Log($m) { "$(Get-Date -f s) $m" | Add-Content $log }
$cli = '%USERPROFILE%\AppData\Local\Programs\orca\resources\bin\orca.exe'
$session = '<guid>'
Log 'start'
if (-not (Get-Process Orca -ea 0)) { Start-Process '%USERPROFILE%\AppData\Local\Programs\orca\Orca.exe'; Log 'launched Orca' }
for ($i = 0; $i -lt 60; $i++) {
    $s = & $cli status --json 2>$null | Out-String
    if ($s -match '"state"\s*:\s*"ready"') { break }
    Start-Sleep 5
}
Start-Sleep 60  # let Orca restore chats
$msg = 'Automated wake-up after the approved reboot (not a new user message). Resume the RX 6700 XT lab: verify no llama ghosts and idle VRAM, clear zombies.txt, restart the lab runner, dispatch the Antigravity worker for the hot-experts patch fix, then continue the backlog.'
for ($i = 0; $i -lt 5; $i++) {
    $r = & $cli agent send $session $msg --json 2>&1 | Out-String
    Log "send attempt $i : $r"
    if ($r -match '"ok"\s*:\s*true') { break }
    Start-Sleep 30
}
Log 'done'
