"""Rebuild two tiny, synthetic teaching models. CPU PyTorch 2.0.1. No downloads."""
from pathlib import Path
import torch as t
from torch import nn
from torch.nn import functional as F

t.set_num_threads(1)
t.manual_seed(3576)
out = ['// Generated from synthetic data by tools/train.py. MIT.']
def export(name, tensor):
    values = tensor.detach().reshape(-1).tolist()
    out.append('static const float '+name+'[] = {')
    for i in range(0,len(values),8):
        out.append('  '+','.join(f'{x:.9e}f' for x in values[i:i+8])+',')
    out.append('};')

# Seven segments: top, upper right, lower right, bottom, lower left, upper left, middle.
masks = [63,6,91,79,102,109,125,7,127,111]
glyphs = t.zeros(10,1,8,8)
for d,mask in enumerate(masks):
    for i in range(1,7):
        points = [(0,i),(i,6),(i,6),(7,i),(i,1),(i,1),(3,i)]
        for b,(y,x) in enumerate(points):
            if (b in (1,5) and i>3) or (b in (2,4) and i<=3): continue
            if mask & (1<<b): glyphs[d,0,y,x]=1

cnn=nn.Sequential(nn.Conv2d(1,4,3),nn.ReLU(),nn.Flatten(),nn.Linear(144,10))
opt=t.optim.Adam(cnn.parameters(),lr=.025)
for step in range(180):
    labels=t.randint(10,(96,))
    x=glyphs[labels]+.14*t.randn(96,1,8,8)
    loss=F.cross_entropy(cnn(x),labels)
    opt.zero_grad()
    loss.backward()
    opt.step()
print('CNN train batch loss',loss.item())
export('conv_w',cnn[0].weight.reshape(4,9).T)
export('conv_b',cnn[0].bias)
export('head_w',cnn[3].weight.reshape(10,4,36).permute(2,1,0))
export('head_b',cnn[3].bias)

# A one-head causal language model. Learn four short sequences from scratch.
sentences=['npu computes a matrix product .','cpu checks the result .',
           'camera sees a bright digit .','filter removes the noise .']
vocab=list(dict.fromkeys(' '.join(sentences).split()))
data=t.tensor([[vocab.index(w) for w in s.split()]+[-1]*(6-len(s.split())) for s in sentences])
V=len(vocab)
t.manual_seed(42)
emb=nn.Embedding(V,16)
pos=nn.Embedding(5,16)
qkv=nn.Linear(16,48,bias=False)
head=nn.Linear(16,V,bias=False)
opt=t.optim.Adam(nn.ModuleList([emb,pos,qkv,head]).parameters(),lr=.005)
for step in range(500):
    x=emb(data[:,:5])+pos(t.arange(5))
    q,k,v=qkv(x).chunk(3,dim=2)
    score=(q@k.transpose(1,2))*.25
    weights=score.masked_fill(t.ones(5,5).triu(1).bool(),-t.inf).softmax(-1)
    loss=F.cross_entropy(head(x+weights@v).flatten(0,1),data[:,1:].reshape(-1),ignore_index=-1)
    opt.zero_grad()
    loss.backward()
    opt.step()
assert loss.item()<.01
print('LM train loss',loss.item())
out.append('#define VOCAB '+str(V))
out.append('static const char *words[VOCAB]={'+','.join('"'+w+'"' for w in vocab)+'};')
out.append('static const int targets[4][6]={'+','.join('{'+','.join(map(str,row))+'}' for row in data.tolist())+'};')
export('emb',emb.weight)
export('pos',pos.weight)
export('qkv',qkv.weight.T)
export('lm_head',head.weight.T)
Path(__file__).resolve().parents[1].joinpath('src/models.h').write_text('\n'.join(out)+'\n',encoding='ascii')
