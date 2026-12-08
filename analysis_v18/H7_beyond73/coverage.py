"""v18-H7 (다): GLM 우도 커버리지 셈 (design.md 4.3, 결과 전 고정 식).

1) R(c): GLM 질량(p(glm-5.3) + p(glm-5.3-flash)) 순 상위 c 안에 든 진짜 GLM 두 라벨 행의 비율.
   대리 확률 = 우리 v18 판독기 앙상블(H9 0.4 + H11 0.6, 로그 확률 가중합, 게이트·X 앞) OOF.
   보조: GLM + Fable 질량 순(공개 kaushik 노트북이 쓴 순서), 그리고 "틀린 진짜 GLM 행" 기준 R_err(c).
   추가 이득 셈 = 0.010 × (R(c) − R(0.40)) / R(0.40)  (램프 +0.003은 비례로 늘리지 않음).
2) V1 시간 셈: 공개 V22 v1_stage.py 식 그대로
   rows_i = min(len_chars × tok_per_char × 1.05, 160) + 30,  필요 시간 = 1.1 × (638.4 + 1325.7 + (0.01172 + 0.019489) × Σ rows)
   (ll_model.json: max_text_tokens 160, tok_per_char 0.19384, prefix_rows 30; V1_COST는 V22 셀 27)
   test 글 길이 분포는 train 2,699행으로 대신함(추정). 실측 비교: estopadilla train 2,699행 160토큰 Flash 4,724 s + GLM-5.3 6,828 s(토론 757199).
쓰는 법: .venv/bin/python -I analysis_v18/H7_beyond73/coverage.py > logs/coverage.log
"""
import numpy as np
import pandas as pd

H9 = 'out/v15/H9/ntl_lora_v15h9_oof.npz'
H11 = 'out/v15/H11/oof.npz'
TRAIN = 'data/name-that-llm/train.csv'
GLM = ('glm-5.3', 'glm-5.3-flash')
COV = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]

# V22 상수
FIX_F, FIX_G, ROW_F, ROW_G = 638.4, 1325.7, 0.01172, 0.019489
TPC, MAXT, PREF = 0.19383936500423704, 160, 30
SAFE, RESERVE = 1.1, 180.0


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def recall_curve(mass, is_pos, covs):
    order = np.argsort(-mass, kind='stable')
    n = len(mass)
    out = []
    for c in covs:
        k = int(round(c * n))
        out.append(is_pos[order[:k]].sum() / max(1, is_pos.sum()))
    return np.array(out)


def main():
    a, b = np.load(H9), np.load(H11)
    assert (a['ids'] == b['ids']).all() and (a['y'] == b['y']).all() and list(a['labels']) == list(b['labels'])
    labels = [str(x) for x in a['labels']]
    y = a['y']
    gi = [labels.index(g) for g in GLM]
    fi = labels.index('claude-fable-5')
    print('### v18-H7 (다) GLM 커버리지 셈')
    print('행', len(y), '| 진짜 GLM 두 라벨 행', int(np.isin(y, gi).sum()))
    for name, lp in [('v18 판독기(H9 0.4 + H11 0.6)', 0.4 * lsm(a['oof']) + 0.6 * lsm(b['oof'])), ('H11 단독', lsm(b['oof']))]:
        p = np.exp(lsm(lp))
        pred = p.argmax(1)
        pos = np.isin(y, gi)
        wrong_pos = pos & (pred != y)
        m_glm = p[:, gi].sum(1)
        m_glmf = m_glm + p[:, fi]
        print(f'\n== {name}: 1순위 BA(평균 재현율) {np.mean([np.mean(pred[y == k] == k) for k in range(18)]):.4f}, GLM 두 라벨 재현율 {np.mean(pred[pos] == y[pos]):.4f}, 틀린 진짜 GLM 행 {int(wrong_pos.sum())}')
        r = recall_curve(m_glm, pos, COV)
        rf = recall_curve(m_glmf, pos, COV)
        re_ = recall_curve(m_glm, wrong_pos, COV)
        r40 = r[COV.index(0.40)]
        print('  c     R(c) GLM질량순   R(c) GLM+Fable순   R_err(c) 틀린 GLM 행   추가 이득 0.010×(R(c)−R(0.4))/R(0.4)')
        for c, x, xf, xe in zip(COV, r, rf, re_):
            print(f'  {c:4.2f}   {x:.4f}            {xf:.4f}             {xe:.4f}                {0.010 * (x - r40) / r40:+.4f}')
    tr = pd.read_csv(TRAIN)
    rows = np.minimum(tr.text.fillna('').str.len().to_numpy() * TPC * 1.05, MAXT) + PREF
    per_text = (ROW_F + ROW_G) * rows.mean()
    print(f'\n== V1 시간 (V22 식): 글당 rows 평균 {rows.mean():.1f} (중앙 {np.median(rows):.0f}, 160 상한에 걸린 글 {np.mean(rows >= MAXT + PREF - 1e-9):.2%}), 글당 {per_text:.2f} s, 고정 {FIX_F + FIX_G:.0f} s, 안전계수 1.1')
    meas = (4724 + 6828) / 2699
    print(f'   실측 비교(estopadilla train 2,699행, 고정 포함): 글당 {meas:.2f} s')
    print('   N(test)  c     선택 글   V1 필요 시간(h, V22 식 ×1.1)   실측 비율(h)')
    for n in (4000, 6000):
        for c in (0.20, 0.40, 0.50, 0.60):
            k = int(c * n)
            need = SAFE * (FIX_F + FIX_G + per_text * k) / 3600
            print(f'   {n:5d}   {c:4.2f}   {k:5d}   {need:6.2f}                         {meas * k / 3600:5.2f}')
    print('\n   남는 시간 → 더 넣을 수 있는 글 수 (V22 식, 고정비 없이 글당 1.1 × %.2f s)' % per_text)
    for h in (0.25, 0.5, 1.0, 1.3):
        k = int(h * 3600 / (SAFE * per_text))
        print(f'   {h:4.2f} h → {k:5d} 글 = N 4,000의 {k / 4000:.1%}, N 6,000의 {k / 6000:.1%}')
    print('### coverage 끝')


if __name__ == '__main__':
    main()
