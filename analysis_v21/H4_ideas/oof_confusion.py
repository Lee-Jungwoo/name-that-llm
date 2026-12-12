"""v21-H4: A 근사 OOF(v20-H7 L24 세 칸 B0 정직 OOF) 혼동 행렬 · 짝별 오류 · 칸 빠짐(MEMBER FAILED 대리) 민감도.

    nice -n 10 .venv/bin/python analysis_v21/H4_ideas/oof_confusion.py > analysis_v21/H4_ideas/logs/oof_confusion.log

load_base는 analysis_v20/H20_sibclm/judge_h20.py 것을 그대로 부름(같은 정렬 · 같은 B0 분할 assert).
A 무게: 노트북 셀 27 MODELS의 w(q14v5 3.0, q8v5 2.0, ll8v5 1.0)로 log-softmax 가중 합. 근사 OOF에는 V1(GLM 우도) · native · GSQ · CLM · 결정 층이 없다.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

K = len(LABELS)
fam_of = lambda l: next((p for p in ('gpt', 'gemini', 'claude', 'glm') if l.startswith(p)), l)
FAM = np.array([fam_of(l) for l in LABELS])
WA = {'q14v5': 3.0, 'q8v5': 2.0, 'll8v5': 1.0}


def readers():
    tr = J.pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
    out = {}
    for n in J.READERS:
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == tr.id.astype(str).values).all()
        out[n] = J.lsm(d['logits'].astype(np.float64))
    return out


def boot_sd(y, a, b, groups, n=1000, seed=0):
    rs = np.random.RandomState(seed); G = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in G}; ds = []
    for _ in range(n):
        rows = np.concatenate([idx[g] for g in rs.choice(G, len(G))]); ds.append(wba(y[rows], b[rows]) - wba(y[rows], a[rows]))
    return float(np.std(ds)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def main():
    tr, base_eq, y, fold = J.load_base()
    R = readers(); groups = tr.prompt_id.values
    combos = {'eq(load_base)': base_eq, 'A_w(3/2/1)': J.lsm(sum(WA[n] * R[n] for n in R))}
    for k, v in combos.items(): print(f'BA {k}: {wba(y, v.argmax(1)):.4f}')
    L = combos['A_w(3/2/1)']; pred = L.argmax(1)
    C = np.zeros((K, K), int); np.add.at(C, (y, pred), 1)
    err = int((pred != y).sum()); within = int(((pred != y) & (FAM[pred] == FAM[y])).sum())
    print(f'\nerrors {err}/{len(y)}, within-family {within} ({within / err:.1%}), cross-family {err - within}')
    print('\nper-class recall (A_w):')
    for i, l in enumerate(LABELS): print(f'  {l:24s} n={C[i].sum():4d} recall={C[i, i] / C[i].sum():.3f}  top errors: ' +
                                         ', '.join(f'{LABELS[j]}({C[i, j]})' for j in np.argsort(-C[i])[:4] if j != i and C[i, j] > 0))
    off = [(C[i, j], LABELS[i], LABELS[j], 'within' if FAM[i] == FAM[j] else 'CROSS') for i in range(K) for j in range(K) if i != j and C[i, j] > 0]
    print('\ntop 20 confusions (true -> pred, count):')
    for c, a, b, t in sorted(off, reverse=True)[:20]: print(f'  {a:24s} -> {b:24s} {c:3d} {t}')
    # 짝(양방향) 합
    pair = {}
    for c, a, b, t in off:
        k2 = tuple(sorted((a, b))); pair[k2] = pair.get(k2, 0) + c
    print('\ntop 12 unordered pairs (both directions):')
    for k2, c in sorted(pair.items(), key=lambda kv: -kv[1])[:12]: print(f'  {k2[0]:24s} <> {k2[1]:24s} {c:3d} {"within" if fam_of(k2[0]) == fam_of(k2[1]) else "CROSS"}')
    # 가족별 BA 손실 몫: 그 클래스 recall 손실 합 / K
    print('\nBA loss share by true family (sum of (1-recall)/K):')
    rec = np.diag(C) / C.sum(1)
    for f in sorted(set(FAM)): m = FAM == f; print(f'  {f:12s} classes={m.sum():2d} loss={((1 - rec[m]).sum() / K):.4f}')
    # 칸 빠짐(MEMBER FAILED 대리): A 무게에서 한 칸을 뺀 합
    print('\nmember-drop proxy (A_w minus one reader; paired vs A_w):')
    res = {}
    for n in R:
        Ld = J.lsm(sum(WA[m] * R[m] for m in R if m != n)); pd_ = Ld.argmax(1)
        f = float((pd_ != pred).mean()); d = wba(y, pd_) - wba(y, pred); sd, lo, hi = boot_sd(y, pred, pd_, groups)
        res[n] = dict(dBA=round(d, 4), f=round(f, 4), sd_mde=round((f / 1600) ** 0.5, 4), boot_sd=round(sd, 4), ci=[round(lo, 4), round(hi, 4)])
        print(f'  drop {n:6s} (w {WA[n]}): BA {wba(y, pd_):.4f}  dBA {d:+.4f}  f {f:.3f}  SD(mde) {(f / 1600) ** 0.5:.4f}  boot95 [{lo:+.4f},{hi:+.4f}]')
    for n in R:
        print(f'  only {n:6s}: BA {wba(y, R[n].argmax(1)):.4f}')
    json.dump(dict(ba=wba(y, pred), errors=err, within=within, member_drop=res), open(ROOT / 'analysis_v21/H4_ideas/oof_confusion.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
