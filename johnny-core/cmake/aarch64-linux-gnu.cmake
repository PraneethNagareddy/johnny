# Cross-compile for the Raspberry Pi 4B (64-bit Raspberry Pi OS / Debian bookworm, aarch64).
#   cmake -B build-pi -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake -DJOHNNY_SYSROOT=/path/to/pi-sysroot
# A native build on the Pi (cmake -B build && cmake --build build -j4) needs no toolchain file.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
if(JOHNNY_SYSROOT)
  set(CMAKE_SYSROOT ${JOHNNY_SYSROOT})
endif()
set(CMAKE_CXX_FLAGS_INIT "-mcpu=cortex-a72")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
