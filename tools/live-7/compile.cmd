@echo off
setlocal
if not defined VSCMD_VER (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.38 || exit /b 1
)
python "%~dp0build.py" %*
exit /b %ERRORLEVEL%
