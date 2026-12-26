"""Send the local a1 ELF to fresh RAM storage on an already logged-in Buildroot console."""
import base64
import hashlib
import pathlib
import re
import sys
import time
import serial

data = (pathlib.Path(__file__).resolve().parents[1] / 'bin' / 'a1').read_bytes()
if data[:4] != b'\x7fELF' or data[18:20] != b'\xb7\x00':
    raise ValueError('bin/a1 must be an AArch64 ELF')
sha = hashlib.sha256(data).hexdigest()
with serial.Serial(sys.argv[1] if len(sys.argv)>1 else 'COM8', 1500000,
                   timeout=0.01, write_timeout=3) as port:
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
    # One acknowledged block at a time, with the console echo off. The board
    # only appends a block if the checksum matches. Never retry a lost ACK,
    # because an acknowledged write might already have completed.
    prompt = b'root@rk3576-buildroot:'
    receiver = (
        b"(cd "+folder+b" && stty -echo || exit 1; "
        b"trap 'stty echo' EXIT; printf 'READY%s\\n' 76; "
        b"while read -r -t 60 h d; do [ \"$h\" = END ] && break; "
        b"printf %s \"$d\" | base64 -d > block 2>/dev/null; "
        b"set -- $(sha256sum block); "
        b"if [ \"$1\" = \"$h\" ]; then cat block >> a1 || exit 1; echo ACK_OK; "
        b"else echo ACK_RETRY; fi; done; sha256sum a1)\r")
    for i in range(0, len(receiver), 48):
        port.write(receiver[i:i+48])
        time.sleep(.004)
    rx(b'READY76\r\n')
    try:
        for i, start in enumerate(range(0, len(data), 144)):
            raw = data[start:start+144]
            digest = hashlib.sha256(raw).hexdigest().encode()
            line = digest+b' '+base64.b64encode(raw)+b'\r'
            for attempt in range(4):
                for j in range(0, len(line), 48):
                    port.write(line[j:j+48])
                    time.sleep(.003)
                response = rx(b'\n', 4)
                if b'ACK_OK' in response:
                    break
                if b'ACK_RETRY' not in response:
                    raise RuntimeError(response[-120:])
            else:
                raise RuntimeError("checksum mismatch at block "+str(i))
    finally:
        port.write(b"END\r")
    result = rx(prompt, 5)
    if sha.encode() not in result:
        raise RuntimeError('checksum mismatch '+repr(result[-200:]))
    port.write(b'chmod 700 '+path+b" && printf 'VERIFIED%s\\n' 76\r")
    rx(b'VERIFIED76')
    print('SHA256 OK',sha)
