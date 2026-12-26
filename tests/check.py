"""Check the archived board log against the supplied ELF, without a board."""
from pathlib import Path
import hashlib
import re

root = Path(__file__).resolve().parents[1]
s = (root/'tests/serial.txt').read_text(encoding="ascii")
import sys
if len(sys.argv)>1:
    assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()+'  a1' in s, 'ELF differs from archived board run'
    print('ELF checksum matches the board log.')
assert 'SUITE_PASS' in s and 'FAIL' not in s and 'smoke_repeats=100' in s
assert len(re.findall(r'GEMM .* max_abs=0 .* PASS',s)) == 5
assert '100/100 PASS' in s and '4/4 PASS' in s and '256 samples: max_abs=0 PASS' in s
counts = [sum(map(int,row.split()[1:9])) for row in s.splitlines() if '27700000.npu' in row]
assert len(counts)==4 and counts[2]-counts[0]==199 and counts[3]==counts[1]
print('5 GEMM comparisons, CNN, LM, FIR, repeats and IRQ delta verified.')
