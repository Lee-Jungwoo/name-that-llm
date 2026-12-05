# 실험 v15-E1 설계: 강한 판독기 앙상블 모드(`ntl_eval.py --readers`)와 4B + 8B(H3m) 판

- 세션: T1 "실험 v15-E1" (dispatch ctx_fdba368d3b51), 상위 S1 "가설 제안"(ctx_e33261833b1a). GPU 없음, 제출 없음.
- 외부 가중치: 해당 없음(이미 있는 우리 OOF 로짓만 씀: 4B v9 LoRA = `analysis_v10/oof_v10.npz:lora_logits`, 8B H3m = `out/v15/H3/...`).
- 근거: 사용자 결정 U1~U4(12-06 05시, `out/orchestration/user_decisions.md`), S8 보고서 `out/orchestration/reflection_20261206.md` 3.3·4.2 S6.

## 1. 가설 한 줄
LoRA 자리를 **단독 0.60 이상 판독기 여럿(4B v9, 8B H3m, 뒤에 14B H8 등)의 가중 평균**으로 바꾸면 V11(= v15 OOF) 대비 SK가 오른다.
이 실험의 몫은 (가) 그 구성을 재는 도구를 만들고 (나) 지금 있는 판독기(4B + H3m 두 시드)로 값을 내고 (다) H3s (b) 더하기 판의 w를 정하는 것이다.

## 2. 바꾸는 것과 안 바꾸는 것
**바꾸는 것(새 모드만)**: `tools/eval/ntl_eval.py`에 `--readers name=npz[:키],name=npz[:키],...`(하나 이상) 추가.
- **공간**: 기존 LoRA 자리 `L["lora"]`는 `lsm(raw, T)`(분기별 OOF NLL 최소 온도 T로 나눈 **log 확률**)이다(코드 `main()`의 `L = {k: lsm(v, T[k])}`).
  판독기 i도 같은 식으로 자기 온도 T_i를 OOF 전체에서 골라 `L_i = lsm(raw_i, T_i)`를 만든다.
  섞은 값 `M = lsm(Σ_i w_i · L_i)`(log 확률의 가중 평균 = 확률의 가중 기하 평균, 다시 정규화)가 LoRA 자리를 **교체**한다. 몫 0.6, deb 0.2, ng 0.2는 그대로.
  정규화는 행마다 상수를 빼는 것이라 블렌드·게이트 뒤 혼합·Sinkhorn·G2·X 슬롯의 1순위에는 영향이 없고, 회사 게이트 LR의 입력에만 영향이 있다.
- **게이트 입력** `--readers-gate`: `mix`(기본: 게이트 특화 LR 입력의 lora 자리에도 M, 진짜 교체) / `first`(첫 판독기의 L_1, `--mode add --gate-feat base`와 같은 식. 첫 판독기를 4B v9로 두면 기존 더하기와 같은 계산).
- **가중 후보**: 0.1 단위 격자(합 1, 0 포함) 전부 + 같은 가중(1/k). 판독기 둘이면 11 + 0개(0.5가 격자에 있음), 셋이면 66 + 1개.
  - **nested**: 바깥 fold k마다 나머지 4 fold 행의 SK BA가 가장 높은 가중을 골라 fold k의 예측에 씀(기존 `--w` nested와 같은 코드 경로, 같으면 목록 앞쪽 = 첫 판독기 몫이 큰 쪽). 판정 입력은 이 값.
  - **같은 가중 고정(1/k)**: 따로 Δ·구간·고침·망침·작은 묶음 경로를 함께 적음.
  - 첫 판독기를 4B v9로 두면 격자의 (1, 0, …)이 기준(v15)과 같은 구성이라 기존 nested의 "몫 0 포함"과 같다.
- `--readers-w a/b/c`: 가중 하나만 고정해서 잼(커널 구성 확인용).
- `--xslot`과 같이 쓴다: 가중 후보마다 그 구성의 게이트 뒤 G로 X 슬롯 재분배(T_{p,k} nested)를 다시 계산(기존 `--cand ... --xslot`과 같은 식).
- 출력: 판독기별 단독 BA·온도·fold별 BA·판독기끼리 1순위 다름, 가중 후보마다 한 줄(SK, Δ, 고침·망침), nested 블록(고른 가중의 fold별 값), 작은 묶음 경로(nested, 같은 가중 둘 다), "판정 입력" 블록(기존 틀 그대로 + 같은 가중 줄 하나 더).

**안 바꾸는 것**: `--readers`를 주지 않은 모든 실행의 출력(소요 초 표시 빼고 한 글자도), `--selftest` 값, 기준 재현 점검, bootstrap 난수, 게이트·Sinkhorn·작은 묶음 경로 식.

## 3. selftest 기준 (결과보다 먼저 적음)
- **S0 기존 출력 불변**: 고치기 전에 받은 로그 4개(`logs/pre/`: 재현 점검만, `--selftest`, `--cand H3m --mode add --w 0.1,0.2,0.3`, `--cand H3m --mode replace --xslot clean3 --no-path`)와 고친 뒤 같은 명령의 로그가 `[N초]` 표시를 빼고 같음(diff 0줄).
- **S1 판독기 하나**: `--readers v9=analysis_v10/oof_v10.npz:lora_logits` → SK Δ +0.0000, 고침 0 / 망침 0, 작은 묶음 경로 Δ +0.0000. (`--readers-gate mix`와 `first` 둘 다)
- **S2 더하기와 같은 값**: `--readers v9,H3m(s42) --readers-gate first --readers-w 0.5/0.5`의 SK 예측이 `--cand H3m --mode add --w 0.3 --take lora`의 SK 예측과 2,699행 모두 같음(몫 대응 w_add = 0.6 · w′_H3m), SK 0.6487, Δ +0.0041, 고침 49 / 망침 38(`analysis_v15/H3m_server/add.log` 값).
  추가로 격자 nested(`--readers-gate first`)가 `--mode add --w 0.06,0.12,…,0.6`의 nested와 같은 Δ·고른 몫을 냄.
- 셋 중 하나라도 틀리면 도구를 고치고, 계산(4장)은 돌리지 않는다.

## 4. 계산 (지금 있는 OOF, 서버 CPU)
판독기 경로: 4B v9 `analysis_v10/oof_v10.npz:lora_logits`, H3m s42 `out/v15/H3/oof.npz:oof`, H3m s1042 `out/v15/H3/s1042/oof.npz:oof`,
H3m 두 시드 평균 `out/v15/H3/s1042/oof_mean2.npz:oof`(= 두 시드 로짓 평균, 차이 0.0 확인. 스펙에 적힌 `out/v15/H3/p_mean2.npz`는 `--save` 출력(SK 예측)이라 로짓이 없음).
clean3 X 표: `out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet`(R12 result.md 2장).

| 판 | 판독기 | X 슬롯 |
|---|---|---|
| (i) | 4B + H3m s42 | 없음 |
| (ii) | 4B + H3m 두 시드 평균 | 없음 |
| (iii) | 4B + H3m s42 + H3m s1042 (셋) | 없음 |
| (iv-i·ii·iii) | 위 셋 | clean3 |

- 기본은 `--readers-gate mix`. (b) 더하기 판의 w를 정하려고 (i)·(ii)와 그 X 판은 `--readers-gate first`로도 잰다.
- 실행: `run_e1.sh`(expq cpu, 1코어). 14B(H8)·8B 2 epoch(H9)·8B L27A(H7) OOF가 오면 `run_e1.sh` 위쪽 판독기 자리 변수에 경로를 넣고 같은 한 줄로 다시 돈다.

## 5. 판정 틀 (spec_v15.md, 미리 적음)
각 판의 "판정 입력"(nested) 값으로:
- **채택 후보**: SK Δ ≥ +0.007이고 95% 구간 아래 끝 > 0.
- **묶음 후보**: 0 < SK Δ < +0.007(잡음 안) 또는 구간이 0을 포함.
- **기각**: SK Δ ≤ 0.
- 작은 묶음 경로 Δ > 0은 제출의 필요 조건으로만 본다.
- U2(주 분기 강화 후보는 문턱과 별개로 하루 3회 제출, LB 한 번으로 기각 안 함)에 따라 제출 여부는 S1이 정한다. 이 세션은 제출하지 않는다.
- **H3s (b) 더하기 판의 w(미리 정한 규칙)**: (b)는 `--mode add --take lora --gate-feat base`와 같은 식이므로 `--readers-gate first`의 4B + H3m 판에서 고른다.
  두 시드 평균 판(ii)을 쓴다(커널이 두 시드 fold 평균을 쓰므로). (b)에 X가 없으면 (ii) first, X가 있으면 (iv-ii) first.
  w_add = 0.6 · w′_H3m, w′_H3m = **OOF 전체 SK가 가장 높은 격자 값(같으면 작은 값)**(B3k 규칙과 같음). nested가 fold마다 고른 값과 nested Δ를 함께 알린다.
  nested Δ ≤ 0이면 기본값 "w = 0(더하기 판 안 냄)"으로 결정 요청.

## 6. 시간 추정
- 구성 하나(게이트 LR 4계열 × 5 fold)는 약 10~25초(추정, 기존 add 3몫 + 경로 104초에서). X 슬롯을 얹으면 구성마다 X.fit이 더해짐.
- 판독기 둘: 11구성 ≈ 3~5분 + 경로 2번 ≈ 3분. 셋: 67구성 ≈ 15~30분 + 경로 2번. X 판은 1.5~2배(추정).
- 전체 약 1.5~2.5시간 CPU 1코어(추정), 메모리 1GB 아래. expq cpu로 낸다.

## 7. 산출물
- 코드: `tools/eval/ntl_eval.py`(새 모드), `tools/eval/README.md`(쓰는 법 줄), `analysis_v15/E1_reader_ensemble/{run_e1.sh, selftest_e1.sh}`.
- 로그: `analysis_v15/E1_reader_ensemble/logs/`. SK 예측 저장 `out/v15/E1/sk_*.npz`.
- 결과: `result.md`, `EXPERIMENTS.md` "실험 15-E1".
