"""Build a local HTML comparison of RK3576 detections over unmodified public test photos."""
# SPDX-License-Identifier: MIT
from pathlib import Path
from base64 import b64encode
from hashlib import sha256
import argparse
import json

tests = Path(__file__).resolve().parents[1]/"tests"
sources = {
    'bus': 'c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63',
    'zidane': '16d73869e3267a7d4ed00de8e860833bd1657c1b252e94c0c348277adc7b6edb',
}
template = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RK3576 · 人物检测对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111923;color:#f6f9fc;font:16px/1.6 system-ui}
main{max-width:1100px;margin:auto;padding:22px}h1{font-size:clamp(21px,4vw,34px);margin:8px 0}
header,p{color:#bbcad6}header{font:bold 13px monospace;letter-spacing:2px}nav{display:flex;gap:8px;flex-wrap:wrap}
button{border-radius:7px;background:#213143;color:#eee;border:1px solid #455468;padding:9px 17px;cursor:pointer}
button[aria-pressed=true]{background:#70f0d1;color:#101923;border-color:#70f0d1}
section{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:24px;margin:20px 0}
figure{margin:0;position:relative;align-self:start}img{width:100%;display:block}
.box{position:absolute;border:3px solid var(--c)}b{position:absolute;top:0;left:0;color:#081720;
background:var(--c);font:700 clamp(10px,1.5vw,14px) monospace;white-space:nowrap;padding:3px}
aside div{display:flex;justify-content:space-between;border-bottom:1px solid #374457;padding:7px}
a{color:#70f0d1}small{color:#bbcad6}@media(max-width:730px){section{grid-template-columns:1fr}}
</style>
<main><header>DSHANPI A1 / RK3576 · YOLOv3-TINY</header>
<h1>人物检测 · 两种精度的真机结果</h1>
<p>切换精度可对照检测框的位置和置信度。两组都使用 416 × 416 输入，置信度阈值 0.25。</p>
<nav><button onclick="draw(0)">FP16 双核</button><button onclick="draw(1)">INT8 单核</button>
<button onclick="draw(2)">查看原图</button></nav>
<div id="panels"></div><small>框来自板端 BOX 输出。分数表示模型置信度。检测框数量可能少于画面中的实际人数。</small>
</main><script>
const samples=DATA;
function draw(q){
document.querySelectorAll('button').forEach((e,i)=>e.setAttribute('aria-pressed',i===q));
let panels=document.querySelector('#panels');panels.innerHTML='';
for(const [key,sample] of Object.entries(samples)){
const boxes=sample.results[q]||[];
let panel=document.createElement('section');
let label=key==='bus'?'公交车街景':'双人照片';
panel.innerHTML='<figure><img alt="'+label+'" src="data:image/jpeg;base64,'+sample.image+'"></figure><aside><h2>'+label+'</h2></aside>';
let figure=panel.querySelector('figure'),aside=panel.querySelector('aside');
for(let [id,score,x,y,x2,y2] of boxes){
let name=id===0?'人':'公交车', color=id===0?'#70f0d1':'#ffc866',value=(score*100).toFixed(2)+'%';
let box=document.createElement('span');box.className='box';
box.style.cssText='--c:'+color+';left:'+x*100+'%;top:'+y*100+'%;width:'+(x2-x)*100+'%;height:'+(y2-y)*100+'%';
box.innerHTML='<b>'+name+' '+value+'</b>';figure.append(box);
aside.innerHTML+='<div><span style="color:'+color+'">'+name+'</span>'+value+'</div>';
}
aside.innerHTML+='<p><a href="https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/'+key+'.jpg">Ultralytics · '+key+'.jpg</a></p>';
panels.append(panel);
}}
draw(0);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = {}
    for name, digest in sources.items():
        raw = (args.directory/(name+'.jpg')).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("expected the exact reference photo "+name)
        results = []
        for mode in (0, 1):
            log = (tests/f"{name}-{mode}.log").read_text()
            results.append([list(map(float, line.split()[1:])) for line in log.splitlines()
                            if line.startswith("BOX ")])
        data[name] = {"image": b64encode(raw).decode("ascii"), "results": results}
    args.output.write_text(template.replace("DATA", json.dumps(data, allow_nan=False)), encoding="utf-8")


if __name__ == "__main__":
    main()
