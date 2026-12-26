"""Decode FP16 command captures, check them and reproduce docs/words.md. Python 3.9+."""
import argparse
import hashlib
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
targets = dict(CNA=0x201, CORE=0x801, DPU=0x1001, NONE=0, PC=0x101,
               PRE_ENABLE=0x41, ENABLE=0x81)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def table():
    source = (root/'src/encode.h').read_text(encoding='utf8')
    source = source.replace('REG_PC_REGISTER_AMOUNTS','0x14').replace(
        'REG_PC_OPERATION_ENABLE','0x8').replace('R76_MMF16_ENABLE','0xd')
    pattern = r'{ TARGET_(\w+), (0x\w+), (0x\w+) }, // (\d+) (.) (\w+) (.+)'
    items = {}
    for i,(block,reg,v,idx,kind,name,note) in enumerate(re.findall(pattern,source),1):
        require(i==int(idx),f'bad label {idx}')
        items[i]=(block,int(reg,16),int(v,16),kind,name,note)
    require(len(items)==122, 'need 122 annotated words')
    return items

def expected(m,k,n):
    # Independent expressions, indexed by position, to catch offset/ordering mistakes.
    pitch=k*2
    entries=pitch//64
    h=m-1
    oc=n-1
    return {9:pitch*n,10:pitch,11:oc,12:m*entries*65536+k-1,13:h,14:pitch*65536,
            15:h,17:entries*65536,19:65536+entries,32:h,33:k-1,38:pitch//16,
            40:4*((m+3)//4),49:h*65536,50:oc,58:h,59:n//4-1,60:oc,
            61:oc*65536+784,62:h*65536,89:(3-h*(n//4))%2**32}

def read_log(text,items):
    runs=[]
    pattern=r'BEGIN_FP16 m=(\d+) K=(\d+) N=(\d+) first=(\d+) count=118\n(.*?)END_FP16'
    for sm,sk,sn,first,stream in re.findall(pattern,text,re.S):
        m,k,n=map(int,(sm,sk,sn))
        require(0<m and 32<=k<=2048 and k%32==0 and m*k<=131072 and
                64<=n<=2048 and n%16==0,'invalid task geometry')
        values=expected(m,k,n)
        words=stream.strip().splitlines()
        require(len(words)==122,'wrong command count')
        captured={}
        addresses=set()
        for i,line in enumerate(words,1):
            block,reg,v,kind,_,_=items[i]
            require(re.fullmatch(f'{i:03d} [a-f0-9]{{16}}',line),'malformed word '+line)
            raw=int(line[4:],16)
            value=(raw>>16)&0xffffffff
            require(raw>>48==targets[block] and raw&65535==reg,f'word {i} tag/offset')
            require((kind=='形')==(i in values) and (kind=='址')==(i in (36,44,55)),f'label {i}')
            if kind=='址':
                require(value>0 and value%16==0 and value not in addresses,f'bad IOVA {i}')
                addresses.add(value)
            else:
                require(value==values.get(i,v),f'word {i} 0x{reg:04x} got 0x{value:08x}')
            captured[i]=raw
        runs.append(((m,k,n,int(first)),captured))
    require(runs and len(runs)==text.count('BEGIN_FP16')==text.count('END_FP16'),'missing capture')
    return runs

def render(items,words):
    lines=['# FP16 命令字逐条对照','',
      '取自 [DshanPi A1 实测](../tests/lesson02.log) 第一笔 64×64×64。编号从 001 开始，缓冲区字节偏移等于 (编号−1)×8。每个字按目标、值、寄存器拆分。IOVA 只在本次映射存活期间有效，请勿直接重放。','',
      '形 = 形状公式，址 = 动态设备地址，参 = 上游解释或同族字段推断，待 = 位义待证，控 = PC 协议。字段标签不表示逐位硬件验证。参见[第二课](lesson-02.md)。','']
    sections={1:'入口与配置组',5:'CNA 的形状与片上缓存',20:'输入转换与固定字段',
              32:'取数、填充和权重',48:'CORE 乘加',52:'DPU 输出几何',65:'BS、BN 与逐元素级',
              84:'输出转换与写回',95:'旁路的查找表',119:'任务末尾'}
    for i,(block,reg,_,kind,name,note) in items.items():
        if i in sections:
            lines+=['',f'## {i:03d} · '+sections[i],'','|序号|目标|写入值|偏移|标记|名称及说明|',
                    '|---|---|---|---|---|---|']
        w=words[i]
        lines.append(f'|{i:03d}|`{w>>48:04X}` {block}|`{(w>>16)&0xffffffff:08X}`|`{reg:04X}`|{kind}|`{name}` {note}|')
    return '\n'.join(lines)+'\n'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log',type=Path,nargs='?',default=root/'tests/lesson02.log')
    ap.add_argument('--write-doc',action='store_true')
    ap.add_argument('--archive',action='store_true',help='require the exact lesson suite and document')
    ap.add_argument('--elf',type=Path)
    args=ap.parse_args()
    text=args.log.read_text(encoding='utf8')
    if args.elf:
        require(hashlib.sha256(args.elf.read_bytes()).hexdigest()+'  a1' in text,'ELF hash')
    items=table()
    runs=read_log(text,items)
    for shape,words in runs:
        print(shape,'122 words OK. Changes vs first task:',
              [i for i in items if words[i]!=runs[0][1][i]])
    doc=root/'docs/words.md'
    md=render(items,runs[0][1])
    if args.write_doc:
        require(runs[0][0]==(64,64,64,0),'expected a smoke task')
        doc.write_bytes(md.encode())
    if args.archive:
        require([s for s,_ in runs]==[(64,64,64,0)]*2+[(1,768,768,0),(13,64,64,0),
               (170,768,80,0),(3,768,80,170)],'unexpected sequence')
        require(doc.read_text(encoding='utf8')==md,'stale doc')
        require(text.count('max_abs=0 first=')==5 and text.count('tasks=1 irq=')==6 and
                'SUITE_PASS' in text and 'FAIL' not in text,'incomplete test log')
        irq=[sum(map(int,row.split()[1:9])) for row in text.splitlines() if '27700000.npu' in row]
        require(len(irq)==4 and irq[2]-irq[0]==99 and irq[3]==irq[1],'IRQ count')
        print('Archive, 732 words, 99 IRQs and docs OK')

if __name__=='__main__':
    main()
