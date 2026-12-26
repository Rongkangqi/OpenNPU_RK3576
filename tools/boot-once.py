"""Listen for DshanPi A1 U-Boot 2017.09, then skip rknpu_init for one boot.
Run before resetting the board. This script never sends reset or saveenv.
"""
import argparse
import re
import time
import serial


def receive(port, marker, seconds, limit=32768):
    end = time.monotonic() + seconds
    text = b""
    while time.monotonic() < end:
        text = (text + port.read(max(1, port.in_waiting)))[-limit:]
        if marker in text:
            return text
    raise SystemExit("UART timeout, inspect COM8 before continuing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port", nargs="?", default="COM8")
    args = p.parse_args()
    with serial.Serial(args.port, 1500000, timeout=.01, write_timeout=1) as port:
        port.reset_input_buffer()
        print("Listening for the next U-Boot 2017.09 banner", flush=True)
        receive(port, b"U-Boot 2017.09-", 90)
        end = time.monotonic()+5
        buf = b""
        while time.monotonic() < end:
            port.write(b"\x03")
            time.sleep(.015)
            buf += port.read(max(1, port.in_waiting))
            if b"Starting kernel" in buf:
                raise SystemExit("missed U-Boot prompt")
            if b"=> " in buf:
                break
        else:
            raise SystemExit("no U-Boot prompt")
        time.sleep(.15)
        port.reset_input_buffer()
        port.write(b"\r")
        receive(port, b"=> ", 2)
        port.write(b"printenv bootcmd bootargs\r")
        env = receive(port, b"=> ", 2)
        if b"boot_fit;" not in env or b"bootargs=storagemedia=emmc" not in env:
            raise SystemExit("unexpected boot environment; stopped at console")
        if b"initcall_blacklist=" in env:
            raise SystemExit("existing initcall list; stopped at console")
        port.write(b'setenv bootargs "${bootargs} initcall_blacklist=rknpu_init"\r')
        receive(port, b"=> ", 2)
        port.write(b"printenv bootargs\r")
        line = receive(port, b"=> ", 2)
        if b"initcall_blacklist=rknpu_init" not in line:
            raise SystemExit("boot argument missing; stopped at console")
        port.write(b"run bootcmd\r")
        # The stock console log level omits the initcall trace. Confirm the
        # argument in Linux's own line, then check the actual binding via ADB.
        boot = receive(port, b"Kernel command line:", 30)
        line = boot.split(b"Kernel command line:", 1)[1]
        if b"\n" not in line:
            line += receive(port, b"\n", 3)
        if not re.search(rb"(?:^|\s)initcall_blacklist=rknpu_init(?:\s|$)", line.splitlines()[0]):
            raise SystemExit("Linux did not report the expected argument")
        print("Linux received the argument. Verify dmesg and the NPU driver binding before insmod.")


if __name__ == "__main__":
    main()
