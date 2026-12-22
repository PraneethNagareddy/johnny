"""Virtual null-modem cable (like `socat pty pty`) for testing the dock/UART link without hardware.
Prints two device paths: give one to the agent (--uart A) and the other to the studio (serial:B@921600)."""
import os, select, sys, tty

def mk():
    m, s = os.openpty(); tty.setraw(s); return m, os.ttyname(s), s

(ma, a, sa), (mb, b, sb) = mk(), mk()
print(a, b, flush=True)
while True:
    r, _, _ = select.select([ma, mb], [], [])
    for src, dst in ((ma, mb), (mb, ma)):
        if src in r:
            try:
                os.write(dst, os.read(src, 4096))
            except OSError:
                pass
