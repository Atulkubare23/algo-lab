# Source this in Git Bash on this machine to put the WinLibs GCC and CMake on PATH.
W=$(ls -d /c/Users/$USERNAME/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs*/mingw64/bin 2>/dev/null | head -1)
C=$(dirname "$(find /c/Users/$USERNAME/AppData/Local/Microsoft/WinGet/Packages/Kitware.CMake* -name cmake.exe 2>/dev/null | head -1)")
export PATH="$W:$C:$PATH"
