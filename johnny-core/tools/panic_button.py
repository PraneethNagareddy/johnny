#!/usr/bin/env python3
"""PANIC BUTTON (Mac): press SPACE (or Enter) -> every Johnny servo goes limp.

Keeps one SSH session to the Pi open, so a press costs a few ms of network time and no SSH handshake.
On a press it runs tools/torque_off.py on the Pi: SIGINT to johnny-core (it switches torque off on exit),
a broadcast torque-off, SIGKILL after 0.3 s and a second broadcast.

    python3 tools/panic_button.py [pi-admin@praneethpi4.local]
Run it in its own Terminal window and keep that window focused. q quits.
Johnny goes LIMP: whoever is holding him takes his full weight.
"""
import os
import subprocess
import sys
import termios
import threading
import time
import tty

HOST = sys.argv[1] if len(sys.argv) > 1 else "pi-admin@praneethpi4.local"
REMOTE_CMD = "python3 ~/johnny-core/tools/torque_off.py"


def main():
    # One persistent remote shell: each line we send runs at once on the Pi.
    sh = subprocess.Popen(["ssh", "-T", "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=3", HOST, "bash"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in sh.stdout:
            print(f"\r  pi: {line.rstrip()}\r\n", end="", flush=True)
        print("\r\n  !!! SSH session to the Pi CLOSED: the panic button does NOT work. Restart it. !!!\r\n", flush=True)

    threading.Thread(target=pump, daemon=True).start()
    sh.stdin.write("echo panic button connected to $(hostname)\n")
    sh.stdin.flush()

    print(f"PANIC BUTTON armed for {HOST}. SPACE or Enter = TORQUE OFF.  q = quit.\r\n", flush=True)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ch = os.read(fd, 1)
            if ch in (b" ", b"\n", b"\r"):
                if sh.poll() is not None:
                    print("\r\n  !!! not connected: PULL THE BATTERY !!!\r\n", flush=True)
                    continue
                print(f"\r\n  >>> {time.strftime('%H:%M:%S')} PANIC: torque off sent\r\n", end="", flush=True)
                sh.stdin.write(REMOTE_CMD + "\n")
                sh.stdin.flush()
            elif ch in (b"q", b"Q"):
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sh.terminate()


if __name__ == "__main__":
    main()
