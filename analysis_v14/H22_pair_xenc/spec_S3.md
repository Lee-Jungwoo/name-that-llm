# S3 "v14 실험 H22" 스펙: 같은 프롬프트 두 지문 쌍 교차 인코더 (DeBERTa, 쌍 질량 보존 재분배) — CPU 준비 → P0 Colab → CPU 평가

너는 S3 "v14 실험 H22"이다. 상위는 S2 "실험 설계 v14-H22"(dispatch **ctx_db9face1d413**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H22_pair_xenc/`, 노트북 `name_that_llm_v14_H22.ipynb`, 실험 기록 이름 "실험 14-H22".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H22_pair_xenc/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(5.2절)과 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - `analysis_v14/H9_pair_expert/`: 같은 Stage 1b 가중치·같은 짝 파일·같은 재분배로 Colab P0를 끝낸 바로 앞 실험이다. `make_v14_H9.py`(노트북 생성기), `colab/`(Colab 도구 일체), `smoke_cpu.py`, `p0_eval.py`, `h9_eval.py`, `sim_h9.py`, `run_h9.sh`, `result.md`(실행 기록·시간·T 점검), `spec_S3.md`. **가장 가까운 틀이다.**
   - `analysis_v14/H10_pair_ngram/`: `h10lib.py`(`top2`·`pair_T`·`redistribute`), `h10_eval.py`, `sim_h10.py`, `run_h10.sh` — 평가·시뮬레이션은 이것을 복사해 군 만드는 부분만 바꾼다.
   - `analysis_v14/H19_pair_wide/`: D4P를 nested T로 만든 C4(R4 기대값 출처).
   - **S2 기준 계산**: `analysis_v14/H22_pair_xenc/s2_ref.py`(적용 가능 행 X, 시나리오 표본 생성, 필요한 순서쌍, 학습 짝 규칙), 로그 `logs/s2_ref.log`, 산출 `out/v14/H22/s2/needed_pairs.parquet`, `s2_scen_counts.csv`. 짝 규칙(설계 3.2절)과 X·z 규칙(4.2절)은 이 코드 그대로 옮긴다.
   - 원본 노트북: `name_that_llm_v11_H4.ipynb`(데이터 셀, DeBERTa 셀 21: `DebertaClassifier`, `build_deberta`, `deb_tokenize`, `deb_collate`, `load_deb`, `deb_predict`).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`(`fast_clusters`, `_lsm`), `analysis_v11/H6_gamma_nc/gamma_cell.py`(G2, exec만).
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`(transformers 5.24.1, torch 2.15.0+cpu). 저장소 `.venv`에는 transformers가 없다. 작은 무작위 DeBERTa: `out/v11/H4/smoke/tiny_base/`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- 쌍 4개(gem, glm, fg53, fgfl = D4P 4쌍). **교차 인코더 하나**(DeBERTa 본체 + 쌍마다 머리 한 줄): 입력 `[CLS] X [SEP] Y [SEP]`(max_length 640, longest_first), 구간별 평균 h_X, h_Y, s_p = w_p · dropout(h_X − h_Y), w_p 초기값 = Stage 1b 18칸 머리 a행 − b행.
- 시작 `out/v11/H4/ntl_deb_v11h4_stage1.pt`(읽기만, md5 `7e8c71a25a23d3d0ec04957bab563d6c`). 학습 = 풀 짝 22,670개(설계 3.2절 표, 검증 crc32 % 20 == 0 제외), 1 epoch, seed 42, 짝마다 순서 하나(동전). **train 지문은 학습에 쓰지 않는다.**
- 추론 = `needed_pairs.parquet` 13,398 순서쌍 ∪ 진짜 짝 598개 × 두 순서, 학습 전(S1H-X)·후 s.
- z_i = 같은 묶음 짝 상대들의 c(i, j) = (s(i, j) − s(j, i))/2 평균. 재분배는 X_p 슬롯만, 0.5·d + 0.5·z/T(nested T, 격자 0.05~8). **시뮬레이션은 표본마다 z를 다시 계산한다.**

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **`make_v14_H22.py`** → `name_that_llm_v14_H22.ipynb`(저장소 루트). H9 `make_v14_H9.py`를 복사해 고친다. `name_that_llm_v11_H4.ipynb`(읽기만, md5 확인)의 데이터 셀·DeBERTa 셀을 가져오고 LoRA·n-gram·DeBERTa 학습은 끈다. 설계 3·4.1·5.1절대로:
   - 짝 데이터: 설계 3.2절 규칙(`s2_ref.py` 4장 코드 그대로)으로 쌍별 짝 표를 만들고 수가 표와 같은지(T4) 출력. 검증 짝 분리.
   - 모델: 백본 + 구간별 평균 풀링 + 4줄 머리(T2·T3·T5 출력). 학습 루프(설계 3.1절 표), 시간 멈춤(3.3절: 처음 50스텝(앞 5스텝 제외) s/스텝 > 7.5, `NTL_STOP_AT` = VM 시작 + 3.8시간), 곡선 10점(검증 짝 쌍별 정확도·손실, 두 순서 대칭화).
   - 추론: 4.1절 순서쌍 목록(T7)과 검증 짝에 학습 전·후 s. 산출(설계 5.1절): `out/v14/H22/p0/xenc_scores.parquet`, `val_scores.parquet`, `curve.csv`, `times.json`, `p0.log`, 가중치 `out/v14/H22/weights/xenc_seed42.pt`(fp16). seed는 환경 변수(예 `NTL_H22_SEED`, 기본 42)로 받는다(H22s = 142, 산출 이름에 seed를 넣는다).
   - 끝 표시 `== H22 TRAIN DONE ==`, 실패 표시 `== H22 FAIL ==`. 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
2. 실행 사본 `out/v14/H22/run/`과 Colab 도구 `analysis_v14/H22_pair_xenc/colab/`(H9 것을 복사해 이름·저장 위치 `out/v14/H22/`·세션 이름(예 `ntl-v14h22`)만 바꾼다). VM에 올릴 것: Stage 1b 가중치, `ntl_deb_base/`, 짝 파일 4개 + 3자 짝 파일 + 풀의 glm-5.3 low 텍스트 목록(또는 미리 만든 짝 표 parquet), `needed_pairs.parquet`, train·OOF 입력. 받아 올 것: `out/v14/H22/p0/`, 가중치, 로그.
3. **`smoke_cpu.py`**(`out/v11/H4/smoke/venv/bin/python`, `tiny_base`): 짝 200개로 몇 스텝 학습, 순서쌍 100개 추론 → 구간 마스크(T5), 머리 초기값(T3), 대칭화 c(i, j) = −c(j, i)(R6), 산출 형식, 끝 표시. 가볍게(nice, 2스레드) 서버에서 직접 돌려도 된다(H9 선례). 무거우면 expq.
4. **평가 코드** (`analysis_v14/H22_pair_xenc/`): `h22lib.py`(짝 점수 표 읽기, c 대칭화, 표본별 X·z 계산, 슬롯별 T 재분배, nested T), `p0_eval.py`(설계 5.2절 P0-1·P0-2와 함께 보고할 값, m18·m6·m3 시뮬레이션), `h22_eval.py`(5.3절 SK·C1·C4·C6, 참고 군), `sim_h22.py`(G2 test 경로, 표본마다 z 재계산), `run_h22.sh`. **selftest**(s 자리 = v9 4B 로짓으로 만든 가짜 s(i, j) = d_i − d_j)로 R1 ~ R6(설계 5.5절)을 먼저 통과시킨다(expq `cpu`). 판정 숫자는 `out/v14/H22/h22_eval[_selftest].json`에도 쓴다.

### 2단계: P0 (Colab, S1 승인 — T4 최대 4시간)
- 1단계 smoke와 selftest가 통과하면 **S4(`ctx_ea59e09f0ee3`)에 Colab 요청**을 보낸다(PROTOCOL 'S4 실행 요청 형식', 본문에 네 dispatch id). 같은 줄을 `out/orchestration/requests.md`에 적는다. Colab GPU 자리는 계정당 하나다. H12가 VM을 쓰고 있으면 S4 큐에서 기다린다(`pgv4-*`는 건드리지 않는다).
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' S4 절: 15분 안에 `out/orchestration/queue.md`, running이면 로그, done이면 산출 파일 시각·끝 표시·Traceback 없음). 5GB 넘는 산출은 없다(가중치 약 0.87GB).
- 받아 온 뒤 `p0_eval.py`를 expq `cpu`로 돌린다(또는 1분 안이면 nice·2스레드로 직접). **결과를 S2에 `send --type status`로 보고하고 기다린다.** 보고에는 P0-1·P0-2 숫자, 함께 보고할 값(설계 5.2절 목록), 실측 s/스텝·시간을 넣는다.

### 3단계: 평가 (S2가 "진행"이라고 알린 뒤에만, CPU, expq)
- `run_h22.sh`(h22_eval.py → sim_h22.py)를 expq `cpu`로. 로그 `analysis_v14/H22_pair_xenc/logs/`.
- `result.md`에 설계 7장 C1 ~ C4, C6 숫자와 6장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다). 결과를 S2에 `send --type status`로 보고하고 기다린다.

### 4단계: H22s (S2가 GPU 승인을 알린 뒤에만)
- 같은 노트북을 seed 142로 S4에 요청 → `h22_eval.py`·`sim_h22.py`를 H22s 군을 넣어 다시 돌린다(C5).

### 5단계: 마무리와 보고
- `result.md` 끝에 삭제 후보와 크기(12-03 디스크 규칙: 가중치, 실행 사본, smoke 산출)를 적는다. 직접 지우지 않는다.
- 커밋: 자기 파일만(`analysis_v14/H22_pair_xenc/` 아래 네가 만든 파일, `name_that_llm_v14_H22.ipynb`). S2 파일(`design.md`, `spec_S3.md`, `s2_ref.py`, `s2_tok.py`, `logs/s2_*.log`)은 고치지 않는다. `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0, C1 ~ C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 8장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다(짧은 확인용 계산만).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(`out/v11/H4/` 가중치, 짝 파일, `out/v14/H9/`, 다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
