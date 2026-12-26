"""Send the local a1 ELF to fresh RAM storage on an already logged-in Buildroot console."""
import base64
import hashlib
import pathlib
import re
import sys
import time
import serial

data = (pathlib.Path(__file__).resolve().parents[1] / 'bin' / 'a1').read_bytes()
assert data[:4] == b'\x7fELF' and data[18:20] == b'\xb7\x00'
sha = hashlib.sha256(data).hexdigest()
with serial.Serial(sys.argv[1] if len(sys.argv)>1 else 'COM8', 1500000,
                   timeout=0.1, write_timeout=3) as port:
    def rx(until, seconds=3):
        buf = b''
        end = time.monotonic()+seconds
        while time.monotonic()<end:
            buf += port.read(max(1,port.in_waiting))
            if until in buf:
                return buf
        raise RuntimeError(buf[-240:])
    port.write(b'\r')
    rx(b'root@rk3576-buildroot:')
    port.write(b'mktemp -d /tmp/a1npu.XXXXXX\r')
    result=rx(b'root@rk3576-buildroot:')
    folder = re.search(rb'/tmp/a1npu\.[A-Za-z0-9]{6}',result.replace(b'a1npu.XXXXXX',b'')).group()
    path=folder+b'/a1'
    print('Target',path.decode())
    port.write(b"stty -echo; printf 'READY%s\\n' 76; timeout 15 base64 -d > "+path+
               b"; stty echo; sha256sum "+path+b"\r")
    rx(b'READY76')
    try:
        for line in base64.encodebytes(data).splitlines():
            port.write(line+b'\r')
            time.sleep(.004)
    finally:
        port.write(b'\x04')
    result=rx(b'root@rk3576-buildroot:',18)
    if sha.encode() not in result:
        raise RuntimeError('checksum mismatch '+repr(result[-200:]))
    port.write(b'chmod 700 '+path+b" && printf 'VERIFIED%s\\n' 76\r")
    rx(b'VERIFIED76')
    print('SHA256 OK',sha)
