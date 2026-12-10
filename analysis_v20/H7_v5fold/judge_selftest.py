import numpy as np, pandas as pd, subprocess, sys
tr=pd.read_csv('data/name-that-llm/train.csv'); v4=np.load('analysis_v4/oof_v4.npz',allow_pickle=True)
AL=['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
y=tr.model.map({l:i for i,l in enumerate(AL)}).values; N=len(y); rng=np.random.default_rng(1)
P=np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P); b0=tr.prompt_id.map({p:i%5 for i,p in enumerate(P)}).values
rp=dict(zip(P, rng.integers(0,5,len(P)))); rnd=tr.prompt_id.map(rp).values
def make(S, name, q=4, gap=True):
    lp=np.zeros((5,N,18),np.float32)
    for k in range(5):
        c=np.where(S==((k+2)%5), rng.uniform(0.2,0.7,N), rng.uniform(0.75,0.99,N)) if gap else rng.uniform(0.3,0.9,N)
        z=np.log((1-c)/17)[:,None].repeat(18,1); z[np.arange(N),y]=np.log(c); lp[k]=z
    quarter=np.random.RandomState(0).permutation(N)%4
    done=np.zeros((5,4),bool); done[:,:q]=True
    for k in range(5): lp[k][quarter>=q]=np.nan
    f=f'/tmp/claude-1001/s/364828592974/scratchpad/jt_{name}.npz'
    np.savez(f, ids=tr.id.values.astype(str), y=y, prompt_id=tr.prompt_id.values.astype(str), lp=lp, quarter=quarter, done=done)
    o=subprocess.run([sys.executable,'analysis_v20/H7_v5fold/judge.py',f,f'/tmp/claude-1001/s/364828592974/scratchpad/jt_out_{name}'],capture_output=True,text=True)
    print(name, '→', [l for l in o.stdout.splitlines() if 'H7 판정' in l], o.stderr[-300:])
    import os; f2=f'/tmp/claude-1001/s/364828592974/scratchpad/jt_out_{name}/q8v5_oof_official.npz'
    if os.path.exists(f2):
        z=np.load(f2,allow_pickle=True); h=~np.isnan(z['logits']).any(1); print('   oof y==v4', (z['y']==v4['y']).all(), 'argmax acc', (z['logits'][h].argmax(1)==z['y'][h]).mean().round(3))
make(v4['fold'],'official'); make(b0,'b0'); make(rnd,'rnd'); make(v4['fold'],'none',gap=False); make(v4['fold'],'q1',q=1); make(v4['fold'],'q2',q=2)
