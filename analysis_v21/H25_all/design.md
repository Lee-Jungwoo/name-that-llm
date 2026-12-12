# v21-H25 design: Av734all — 묶음 후보 셋(H18 gauss OOF prm · H19 무리 안 head · H14 E2)을 합친 대리 (결과 전 커밋)

**R75 확인 줄**:
- H18 gauss OOF prm: q8v5 gauss 무게 0.44. OOF prm은 train 판단 약 4 %를 바꿉니다(T4 in-sample prm과 argmax 일치 0.959). 커밋 런에서 `TRPRE env check … match: q8v5 True`.
- H19 rcc: W 0.25. P2에서 A 무리 답 행 중 바뀐 비율이 GPT 8.1 % · Claude 3.4 % · Gemini 2.3 % · GLM 13.7 %였고, 셀 B 가짜 실행에서 400행 중 25행이 바뀌었습니다. 커밋 런에서 `H19 selftest ok`.
- H14 E2: 스위치 켬. 대리 m3에서 고침 28 / 망침 17(450 × 5행)이었고, 커밋 런에서 `E2 selftest ok {'groups': 1, 'rows': 2, 'changed': 1}`.
- 셋 다 무게가 0이 아니고 결정을 바꿉니다.

- 2026-12-13 04:3x KST. T1 v21-H25(task_6cd2a3af57ed, dispatch ctx_a1a047d5028d). 근거: S8 29회 `out/orchestration/reflection_20261213-0420.md` 3.1, R74.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대리 기준은 B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, 2,699행)입니다.
- 외부 가중치: 새것 없음. 이미 쓰는 판만 씁니다: adisak `name-that-llm-generated-passages-18-models`(CC BY 4.0) 유래 H19 head 수치, `dhruvtibarewal/nlm-l24-adapters-v5`(MIT), Qwen3-8B-Base.

## 1. 가설 · 바꾸는 요소
- 가설: 단독으로는 잡음 띠 안인 세 단계를 A 순서(gauss 머리 → 무리 안 head → 최종 할당)로 함께 걸면, 대리 Δ가 가장 큰 단독보다 2 SD 넘게 큽니다.
- 바꾸는 요소: 세 단계 묶음 하나. W와 문턱은 단독 값 그대로 둡니다(사후 선택 없음).
  - gauss: W_G 0.073, cfg는 셀 24, T 3.
  - rcc: W 0.25, MAXCH 0.25.
  - E2: capped_agglo thr 0.15, cap 18.

## 2. 대리 틀 (`proxy_all.py`)
- 표본: 반복 r = 0..19. 반복마다 프롬프트 150개 전부에서 3행씩 뽑습니다(`RandomState(500 + r)`). 그래서 한 판이 450행이고, test m ≈ 3의 꼴입니다(H9 e2_real과 같은 크기).
- 묶음 G: 판 450행의 TF-IDF(A infer.py 설정) capped_agglo thr 0.15, cap 18입니다. E2와 rcc의 상대 특징(rel)이 이 묶음을 씁니다. 배포 Gte와 같은 길입니다.
  - 참고 줄: 참 프롬프트 묶음으로도 따로 잽니다.
- 단계(A 순서):
  1. **gauss**(H18): `L + 0.073·S_gauss`. in-sample fit이 기준이고 OOF fit이 후보입니다. 행의 B0 fold k 어댑터 특징과 fold 밖 fit을 씁니다(H16 gauss_oof 꼴).
  2. **rcc**(H19): `h19core.decide`(배포 판, `out/v21/H19/ds`)입니다.
     - rt head는 행의 B0 fold 밖 행으로 맞춥니다(check_h19 P1 꼴, m3_groups rel).
     - adisak 확률은 h19_ref.npz(배포 head)에서 가져옵니다.
     - 무리마다 바뀐 비율 > 0.25면 그 판 전체에서 그 무리를 건너뜁니다.
  3. **E2**(H14): 배포 `e2_assign(pred, log_softmax(점수), G)`. 점수는 단계 1 뒤의 점수입니다(A에서 P_final이 rcc 전인 것과 같음).
- 평가: 450 × 20 = 9,000행을 합칩니다. Δ = wBA(후보) − wBA(기준)입니다(`judge_h20.paired` 꼴, wba).
  - 구간은 **프롬프트 군집 bootstrap**으로 잽니다(20번 반복의 같은 프롬프트 행을 함께 뽑음, 2,000번).
  - **2 SD = max(paired two_sd, 2 × bootstrap Δ 표준편차)**: 반복 표본이 겹쳐 생기는 SD 과소를 막습니다.
- 잴 것: 합친(gauss+rcc+E2), rcc+E2, rcc 단독, E2 단독, gauss 단독(특징이 있을 때), 무리별 바뀜 비율, 반복별 Δ ≥ 0 비율.

## 3. gauss 특징 문제와 경계 규칙 (결과 전)
- q8v5 fold 어댑터 전체 행 특징은 지금 어디에도 없습니다. H16 run_pc3, H18 run_pc18 · run_pc18s가 모두 끝나고 지웠습니다(각 result 삭제함 줄).
  - 다시 세려면 PC GPU 약 17분이 듭니다. 이것은 이 카드의 승인(Kaggle GPU ≤ 0.1h) 밖입니다.
- 그래서 **1단계는 gauss 없이** 잽니다: 기준 = A 근사 L, 후보 = E2(rcc(L)). 이것을 Δ2라 합니다.
- **gauss 몫의 상한**은 H16 카드 3 · H18 안정성의 쌓기 Δ 95 % 구간 윗끝 **+0.0060**으로 둡니다(H16 [+0.0009, +0.0060], H18S m3 [+0.0007, +0.0059]).
  - 이 값은 겹침을 무시한 더하기 근사입니다(추정). gauss가 바꾸는 행은 8 + 1 = 9개(25판)로 매우 적습니다.

## 4. 판정 (결과 전 고정)
- 단독 값(원 측정): gauss +0.0032(H16 · H18S m3), rcc +0.0115(H19 P1), E2 +0.0050(H9 m3 현실 판). 원 최댓값은 **+0.0115**입니다.
- 문턱 T = max(+0.0115, 이 틀에서 다시 잰 rcc 단독 Δ, 이 틀에서 다시 잰 E2 단독 Δ, gauss 단독 +0.0032) + 2 SD(합친 줄)입니다.
- **PASS**: 세 단계 합친 Δ ≥ T ∧ 구간 아래 끝 > 0.
- **gauss 없이 정하는 경우**:
  - (a) **FAIL(경계)**: Δ2 + 0.0060 < T(Δ2 줄의 2 SD로 셈)이면, gauss를 넣어도 문턱에 못 닿으므로 FAIL로 끝냅니다. GPU는 쓰지 않습니다.
  - (b) **PASS 가능**: Δ2 + 0.0060 ≥ T이면 세 단계를 직접 재야 합니다. S1에게 결정 요청을 보냅니다. 내용은 PC GPU 17분 특징(run_pc25.sh, H18S feats와 같은 코드) + 이 틀의 gauss 점수 저장입니다.
    - 답이 없을 때 기본값은 "GPU 안 씀 → 미결(내지 않음)"입니다.
    - Δ2 하나로 PASS를 매기지 않습니다.
- FAIL이면 내지 않습니다. 단독 LB 넷(H14 · H15 · H18 · H19)이 다 나온 뒤 S1이 함께 닫을지 정합니다.
- **PASS 뒤 LB 문턱**(S1 제출, 12-13 UTC 둘째 칸): **≥ 0.736 채택 · > 0.734면 v22 · ≤ 0.732 닫음** · 그 사이(0.733 ~ 0.734)는 묶음입니다.

## 5. PASS 뒤 빌드 (조건부)
- Av734oof(H18 커널 `ntl-v21-h18-oofprm-av734`: TRPRE · oofprm 데이터셋) 위에 두 가지를 더합니다.
  - H19 c(`ntl-v21-h19-av734rcc`)의 infer.py Gte 저장 줄, 셀 A, 셀 B, resid-ds.
  - H14 e2b(`ntl-v21-h14-av734e2b`)의 infer.py e2_assign 줄, E2 셀. E2 셀은 rcc 셀 B 바로 뒤에 둡니다.
- 점검:
  - 가짜 test에서 세 단계가 차례로 돎(TRPRE env 줄, H19 selftest ok, E2 selftest ok).
  - pool assert 245,586.
  - 바뀐 셀 = 세 판의 차이의 합.
  - ipynb `metadata.kaggle`은 trimmed 꼴(accelerator · isInternetEnabled · language · sourceType · isGpuEnabled만).
  - expq FAST_COMMIT, timeout 1.0. 새 슬러그는 S1에게 요청합니다.

## 6. 자원
- 서버 CPU ≤ 1h(`nice -n 10`, 2스레드 이하). 대리는 약 10분(추정)입니다.
- GPU: 경계 FAIL이면 0입니다. PASS면 Kaggle FAST_COMMIT 약 0.1h입니다.
- 제출 0.
