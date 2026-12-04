import sys, numpy as np
sys.path.insert(0, "tools/eval"); import ntl_eval as E
S=sys.argv[1]; B=E.Base(); y=B.y
P={k:np.load(f"{S}/p_{k}.npz",allow_pickle=True)["sk"] for k in ["b2savg","b2ctl","8bx","c4x","8b42x","x"]}
P["V11"]=np.load(f"{S}/p_x.npz",allow_pickle=True)["sk_base"]
for b,a in [("8bx","V11"),("c4x","V11"),("8b42x","V11"),("8bx","x"),("8bx","c4x"),("8bx","8b42x"),("b2savg","b2ctl"),("b2savg","8bx")]:
    d,lo,hi,p=B.delta(P[b],P[a]); nf=sum(E.wba(y[t],P[b][t])>E.wba(y[t],P[a][t]) for _,t in B.folds)
    fix=int(((P[a]!=y)&(P[b]==y)).sum()); brk=int(((P[a]==y)&(P[b]!=y)).sum())
    print(f"{b:7s} - {a:6s}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f} fold {nf}/5 fix {fix}/brk {brk}")
