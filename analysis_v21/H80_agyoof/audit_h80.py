"""v21-H80 결과 뒤 정직성 감사(R55: 코드 일치 탐침 · H62 1.1 'centered · k>1 줄은 주 줄에서 뺌' 규칙 적용만; 성능 문턱 안 바꿈).
읽은 코드(실행 안 함): richardyliu src/ensemble.py run_master_ensemble 2B · 3절, train_single_v4.py. er_deb: fold_0 wpca 머리 class 평균 m vs 전행 평균.
    .venv/bin/python -I analysis_v21/H80_agyoof/audit_h80.py
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
m = json.load(open(HERE / 'measure_h80.json'))
AUDIT = {
    'rl_mf_joint_probe': ('GATE-FAIL(centered k>1)', 'ensemble.py 2B: load_multilayer_centered_matrix(npz, fold_cids) — 은닉을 val fold 안 군집(build_fold_clean_val_clusters, 크기 ≤ 18 형제 군집) 평균으로 중심화 후 probe. H62 1.1 규칙(centered · k>1 → 주 줄 아님), H19/H14 묶음 의존꼴'),
    'rl_mf_crel_lgb': ('GATE-FAIL(centered k>1 + val early stop)', 'ensemble.py 3절: build_cross_family_logprob_features(fold_cids) 군집 상대 z + center_by_cluster(stylo, fold_cids) 열 포함, 그리고 LGBM early_stopping eval_set = 같은 val fold'),
    'rl_v5_mean4': ('PASS → 진단만(라이선스 없음 · 가중치 비공개)', 'train_single_v4.py: Stage-1 best 체크포인트를 공식 train fold0 BA로 고름(394 ~ 397행) → fold0 약한 낙관; Stage-2는 --save-last-epoch(카드) — 중심화 없음(k=1) 확인. LICENSE 없음 · yongleliu 가중치 403'),
    'er_deb_gauss': ('PASS(split unconfirmed) 유지', 'fold_0 wpca_d128 class 평균 m vs 전 2,699행 평균 max 차 0.192(m 크기 0.60) → 전행 적합 아님(val 뺀 적합과 맞음, 저자 분할 미공개라 확정 못 함)'),
}
out = {}
for k, v in m['verdicts'].items():
    out[k] = dict(measure=v, final=AUDIT[k][0] if k in AUDIT else v, why=AUDIT.get(k, (None, None))[1])
json.dump(out, open(HERE / 'audit_h80.json', 'w'), indent=1, ensure_ascii=False)
fin = [k for k, v in out.items() if v['final'].startswith('PASS')]
print('final PASS:', fin)
print('clean-license PASS:', [k for k in fin if not k.startswith('rl_')])
