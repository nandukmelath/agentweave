@echo off
REM Instant PUBLIC URL for AgentWeave — no account, no signup.
REM 1) First start the app in another window:  run.bat   (serves http://localhost:8017)
REM 2) Then run this. It prints a public https://xxxxx.lhr.life URL you can share.
echo Creating a public tunnel to http://localhost:8017 ...
echo (Keep this window open. The URL appears below as "https://....lhr.life")
ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -R 80:localhost:8017 nokey@localhost.run
pause
