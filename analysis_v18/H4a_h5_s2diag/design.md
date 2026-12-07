# 실험 18-H4 (가): v16-H5 Stage 2 진단 — 설계 (결과 전 커밋)

S2 "실험 설계 v16-H5 (WSL)"가 씀, 2026-12-08 04시. 위임: W팀장 msg_4a795fe0d145, 원문 `out/orchestration/wsl/inbox/H4v18_pc_plan.md` "(가)" 절.
결과(GPU)는 아직 없습니다. 이 파일의 숫자 기준은 결과를 본 뒤 바꾸지 않습니다.

## 1. 가설
v16-H5(Llama-3.1-8B 앞 24층 nf4)는 Stage-1만 fold 0이 0.5907로 H11(14B, 0.5741)보다 높았는데 Stage 2 fold 0은 0.6167로 H11(0.6352)보다 낮다.
nf4로 학습한 판독기에는 H5의 Stage 2 설정(lr 5e-5, 2 epoch)이 약할 수 있다. Stage 2만 더 세게 하면(lr 1e-4 또는 3 epoch) fold 0이 0.630 이상으로 오른다.

**실행 조건**: v16-H5 5 fold 단독 OOF BA(2,699행) < 0.6276일 때만. ≥ 0.6276이면 (가)는 건너뜀(이 설계·코드는 남김).

## 2. 두 판 (fold 0만, seed 42, H5 Stage 1 끝 가중치에서 시작)
| 판 | Stage 2 lr (LoRA / 머리 x5) | epoch | 스텝 (fold 0, 2,159행, 배치 8 x 1) | warmup (스텝 // 20) |
|---|---|---|---|---|
| H5 (참고, 이미 함) | 5e-5 / 2.5e-4 | 2 | 540 | 27 |
| **lr1e4** | 1e-4 / 5e-4 | 2 | 540 | 27 |
| **ep3** | 5e-5 / 2.5e-4 | 3 | 810 | 40 |

나머지는 H5 그대로: 앞 24층 nf4, attention LoRA r16·α32·dropout 0.05 q·k·v·o, echo, 깊이 [2,4,6,8,12,16,20,24], 배치 8 x 누적 1(H5 probe.json P3), gradient checkpointing, bf16 autocast, cosine, 라벨 균형 가중치·라벨 스무딩 H5와 같은 코드, Stage 2 배치 순서 seed 42, 예측 배치 16, test = fold 모델 평균.
머리 lr 배수(x5)는 H5 코드 그대로 둡니다("나머지 H5와 같음").

## 3. 입력 (읽기만, md5 대조 — 다르면 학습 전에 멈춤)
| 파일 | md5 |
|---|---|
| `out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt` (H5 Stage 1 끝 가중치, 12-08 03:24) | c19459183e7643f9608e0246315fcdf9 |
| `out/v16/H5/run_main/probe.json` (배치 설정 P3) | ff9673479ce0f1ce21e158755bbd3c8a |
| 백본 `/home/linux/jw/models/Llama-3.1-8B` rev d04e592b (H5와 같음, sha256 H46과 같음 확인됨) | — |
| fold = `analysis_v4/oof_v4.npz` fold (H5와 같음) | — |

Open Pool(Stage 1 데이터)은 읽지 않습니다. 외부 가중치: "meta-llama/Llama-3.1-8B base 공식 원본(rev d04e592b) + 우리 v16-H5 Stage 1만".

## 4. 코드 (H5 원본은 고치지 않음, 복사)
- `train_h4a.py` = `analysis_v16/H5_llama8b_l24/train_h5.py`(md5 b5c8b67dae4c427bec819f38227dbbb1) 복사 + 바꾼 줄에 "H4a:".
  `--variant lr1e4|ep3`, tag `v18h4a_<판>`, 작업 `out/v18/H4a/<판>/run`, 산출 `out/v18/H4a/<판>/h4a_gpu.json`.
  기본 fold [0]. fold 0~4를 다 돌렸을 때만 `out/v18/H4a/<판>/oof.npz`(H3m oof.npz와 같은 키)를 만들고 fold 1~4 BA를 따로 찍음.
- `run_h4a_gpu.sh fold0` = lr1e4 fold 0 → ep3 fold 0 (한 nohup). `run_h4a_gpu.sh rest <판>` = 그 판 fold 0~4(fold 0은 저장된 조각을 다시 씀 → fold 1~4만 학습).
  로그 `out/v18/H4a/h4a_gpu.log`. 끝 표시 판마다 "== H4a GPU DONE ==" / "== H4a FAIL ==", 단계 "== H4a STEP fold0 끝 ==" / "== H4a STEP rest 끝 ==".
- `smoke_cpu.py` (6장).

## 5. 순서·문턱 (결과 전 고정)
1. H5 GPU 끝 → H5 5 fold 단독 OOF를 W팀장에게 먼저 status. **≥ 0.6276이면 (가) 건너뜀**(W팀장에 알림, H5 worker_done 흐름).
2. **< 0.6276이면 W팀장 답 없이 바로** S3가 `run_h4a_gpu.sh fold0`(nohup). 시작할 때 S2가 W팀장에게 status 한 줄. H5 평가(CPU)는 그동안 S3가 이어 함.
3. fold 0 두 판 BA로 고르기:
   - 둘 중 하나만 fold 0 ≥ **0.630** → 그 판. 둘 다 ≥ 0.630 → fold 0이 높은 판(같으면 lr1e4, 더 짧음).
   - 둘 다 < 0.630 → **H5 닫음**(fold 1~4 안 돌림). 결과는 outbox에 적음.
4. 고른 판 fold 1~4 전에 GPU 시간 점검: (fold0 단계 실측 GPU 분) + 4 x (고른 판 fold 0 실측 분: 학습 + epoch BA·최종 예측) + 5분(모델 읽기) ≤ **300분(5시간 승인)**이면 `run_h4a_gpu.sh rest <판>`.
   넘으면 S2가 W팀장에게 `결정 요청: H4a <판> fold 1~4 (합 추정 x.xh > 5h)`, 기본값 **"멈춤: fold 1~4 안 돌림, fold 0 결과만 보고"**.
   (추정: H5 fold 0 실측 3.87초/스텝·학습 36.2분·예측 1.35분에서 lr1e4 fold 약 39분, ep3 fold 약 57분 → fold0 단계 약 1.75h, rest lr1e4 약 2.6h(합 약 4.4h), rest ep3 약 3.9h(합 약 5.6h > 5h, 결정 요청). 추정임.)
5. 판정: **fold 0은 판 고르기에 썼으므로 fold 1~4만**(H11 같은 fold와 짝 차이), S1이 서버에서 셈. PC는 fold 1~4 BA와 5 fold OOF(“fold 0 고르기에 씀” 표기)를 줌.
6. 멈춤: 비정상 손실(NaN/inf) 마이크로 배치·T4·T8 실패는 코드가 "== H4a FAIL =="로 멈춤. 곡선 멈춤 규칙 없음(Stage 1 없음).

## 6. CPU smoke (작은 무작위 Llama, 하위 실행 RSS 약 2GB, 6GiB 이하, 스레드 4)
S0 작은 H5(원본 train_h5.py) → E0 H5 설정 주면 fold 0 로짓 = 작은 H5 fold 0 조각(Stage 1 가중치를 제대로 읽음) →
E1·E2 `run_h4a_gpu.sh fold0`(lr·epoch·스텝·warmup 기록, 풀·탐침·Stage 1 없음, md5 True, 조각만·oof.npz 없음) →
E3 `rest lr1e4`(fold 0 조각 다시 씀, fold 1~4 학습, oof.npz = H3m 키·모양·메타, fold 1~4 BA 줄) → E4 md5 다르면 학습 전에 FAIL →
E5 실제 H5 파일·원본 스크립트 md5 그대로, 실제 out/v18/H4a/<판> 안 만듦. 로그 `logs/smoke_cpu.log`, 끝 "### H4a SMOKE 통과".

## 7. 산출물·보고·삭제
- outbox `out/orchestration/wsl/outbox/H4v18_diag_<YYYYMMDD-HHMM>.md` (S2가 씀): 두 판 fold 0 BA(H5 fold 0 0.6167·H11 0.6352와 나란히), 고른 판(또는 "H5 닫음"),
  fold 1~4 BA와 5 fold OOF(fold 0 고르기에 씀 표기), 경로·md5(fold 로짓 조각 npz, 어댑터 pt, oof.npz, h4a_gpu.json, 로그), GPU 분. 쓴 뒤 W팀장에게 status 한 줄.
- worker_done: 기본값 H5 판정용 먼저, (가) 끝나고 두 번째.
- 삭제(결과 뒤, 승인 없이, 이 가설이 만든 것만): `out/v18/H4a/smoke/`. 어댑터·조각·oof·로그는 남김.
  H5 `ntl_lora_v16h5_stage1.pt` 남김, `ntl_lora_v16h5_stage1_ckpt.pt`는 v18-H3 결정 전까지 남김(W팀장 지시).

## 덧붙임 (12-08 05시대, 결과 전): GPU 한도 6시간
W팀장 msg_abc48482cd6a: ep3 판이 골라지면 합 약 5.6h(추정)라 (가) GPU 한도를 **5h → 6h(360분)**로 올림. 5장 4의 점검식은 그대로, 기준만 300분 → **360분**.
넘을 것 같을 때만 결정 요청(기본값 멈춤). 판·문턱·나머지는 바뀌지 않음.
