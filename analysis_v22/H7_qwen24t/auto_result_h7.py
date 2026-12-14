"""v22-H7: writes result.md from the judge output (logs/judge_h7.json) and the kernel summary, without Claude (S1 R95″ gap plan).
Thresholds are the design ones (ff81248); this script only copies numbers.

    .venv/bin/python -I analysis_v22/H7_qwen24t/auto_result_h7.py --dir out/v22/H7/kernel_out_w/h7 --kernel <slug> --state <state> [--gpu-min N]
"""
import argparse, json, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEFT_KIMI_CELL, KIMI_L69 = 2242, 2180          # v21-H84 ledger @S10 6.70h; v22-H6 Kimi L69 gate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--kernel', required=True)
    ap.add_argument('--state', required=True); ap.add_argument('--gpu-min', default='?'); ap.add_argument('--pushes', default='1')
    a = ap.parse_args(); d = Path(a.dir)
    now = time.strftime('%Y-%m-%d %H:%M KST')
    summ = json.loads((d / 'summary.json').read_text()) if (d / 'summary.json').exists() else {}
    jp = HERE / 'logs/judge_h7.json'; J = json.loads(jp.read_text()) if (a.state == 'judged' and jp.exists()) else None
    L = [f'# v22-H7 result: Qwen3.8-2.4T Q2 L00-20 조기 종료 probe — 속도 · 신호 P0(E1)', '',
         f'- {now}. **자동 작성**: 서버 nohup 감시 `analysis_v22/H7_qwen24t/watch_h7.sh`가 썼습니다. S1 R95″ 공백 대비 방식이고, Claude 판독 없이 판정 스크립트 숫자를 옮긴 것입니다.',
         f'- T1 v22-H7(task_1a4ead4806b2, dispatch ctx_9984b70c588b).',
         '- 커밋:',
         '  - design **`ff81248`**(결과 전).',
         '  - 빌드 · R80 `8d72488`.',
         '  - 판정 스크립트 · selftest `5bf0786`(결과 전).',
         f'- 커널 `{a.kernel}`(R45 새 슬러그 1번, 같은 셀 바이트). push {a.pushes}번, 상태 `{a.state}`. GPU 약 {a.gpu_min}분(커널 벽시계 기준). 제출 0.', '']
    if J is None:
        L += ['## 판정 제안', f'**판정 입력 없음**(상태 `{a.state}`). 커널 요약은 아래와 같습니다.', '', '```', json.dumps(summ, ensure_ascii=False, indent=1, default=str)[:4000], '```', '',
              '판정 입력(v22-H7): 없음 — ' + a.state + ' | design ff81248', '']
    else:
        t = J['timing']; r = J['resources']; deep = 'L20' if 'L20' in J['auc'] else sorted(J['auc'])[-1]; fu = J['fusion_' + deep]
        L += ['## 판정 제안', f"**{J['verdict']}** (결과 전 규칙: ① {J['c1']} · ② {J['c2']} · ③ {J['c3']}).", '',
              '| | 무엇 | 실측 | 문턱 | 결과 |', '|---|---|---|---|---|',
              f"| ① | T_4053 / 4,053(2장 식, r {t['r']}) | **{t['T_4053']} s = {t['s_row_4053']} s/행**{' (층 외삽)' if t['extrapolated_layers'] else ''}; 날 값 T_pass {t['T_pass']} s / {J['rows']}행 = {t['s_row_raw']} | ≤ 0.15 PASS · > 0.296 FAIL | **{J['c1']}** |",
              f"| ①′ | 기기 수 · T4×2 환산(design 8장, 1-T4일 때만, 참고) | 기기 {t.get('ndev')} · {t.get('T4x2_conv_s_row')} s/행 | 참고 | — |",
              f"| ② | 시도(k, rc, OOM) · RAM · VRAM | {r['attempts']} · RAM {r['ram_peak_gib']} GiB · VRAM {r['vram_peak_gib']} GiB | OOM 0 ∧ < 26 GiB | **{J['c2']}** |",
              f"| ③ | 정직 {deep} probe qwen3.8-max 대 나머지 AUC({J['rows']}행, qwen {J['qwen_rows']}) | **{J['auc'][deep]}** {J['auc_ci_' + deep]} | ≥ 0.88 PASS · < 0.78 FAIL | **{J['c3']}** |", '',
              '## 참고(판정 밖)',
              f"- (a) 층별 정직 AUC: {J['auc']}(층을 고른 값이라 판정에 쓰지 않음). v22-H5 Kimi L69 정직 probe는 0.862였습니다.",
              f"- (c) 대리 B(BA {fu['ba0']}) + w × 정직 18-class {deep} probe: 정확도 {fu['acc0']} → {fu['acc1']}, **Δ {fu['d']:+.4f} {fu['ci']}**, 고침 {fu['fixes']} · 망침 {fu['breaks']}, qwen 행 Δ {fu['d_qwen']:+.4f}, BA {fu['ba0']} → {fu['ba1']}, fold w {fu['ws']}.",
              f"- (e) 시간: 읽기 합 {t['sum_read']} s · 대기 합 {t['sum_wait']} s · 층 벽시계 합 {t['sum_wall']} s · 기기별 어텐션 {t['attn']} s · MoE {t['moe']} s.",
              f"  - 읽기 {r['read_gbps']} GB/s, 전송 {r['h2d_gb']} GB, 고정 메모리 {r['pinned']}, fp32 재계산 {r['fp32_redo']}.", '',
              '## 시간 장부(design 5장 식에 실측을 넣음)',
              '| 판 | Kimi L69 | Qwen L20 | Kimi 셀 남음(2,242 s에서) |', '|---|---|---|---|',
              f'| Avkirkimi69(H6) | {KIMI_L69} s | — | {LEFT_KIMI_CELL - KIMI_L69} s |',
              f"| Avkirq24 | — | {t['T_4053']} s | {round(LEFT_KIMI_CELL - t['T_4053'], 1)} s |",
              f"| 둘 다 | {KIMI_L69} s | {t['T_4053']} s | {round(LEFT_KIMI_CELL - KIMI_L69 - t['T_4053'], 1)} s |", '',
              '- 결과 전 기본값(design 5장): PASS여도 Avkir 위 판은 Kimi L69 **또는** Qwen L20 하나입니다. H6 Kimi L69가 먼저입니다. 판 빌드 · 제출은 하지 않았습니다(S1 판단).', '',
              '## 판정 입력', J['line'], '']
    L += ['## 삭제함', '- 체크포인트 · 캐시는 만들지 않았습니다. 커널 출력(`out/v22/H7/`, gitignore)의 풀링 npz는 판정 입력이라 남깁니다.',
          '- 서버 scratchpad(C1 · C2 임시 저장소, 메타 내려받기)는 Claude 세션이 정리합니다(자동 작성 시점에는 남아 있을 수 있음).', '']
    (HERE / 'result.md').write_text('\n'.join(L))
    print('result.md written', a.state, J['verdict'] if J else '')


if __name__ == '__main__':
    main()
