# S3 "v14 실험 H37" 스펙: 다른 프롬프트 같은 모델 양성 SupCon 보조 손실 — DeBERTa Stage 2 (CPU 준비 → P0 Colab → CPU 평가)

너는 S3 "v14 실험 H37"이다. 상위는 S2 "실험 설계 v14-H37"(dispatch **ctx_bc85752ec9e9**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H37_xp_supcon/`, 노트북 `name_that_llm_v14_H37.ipynb`, 실험 기록 이름 "실험 14-H37".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H37_xp_supcon/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(5.2절)과 판정(7장)은 S2가 한다.
4. **S2 기준 계산**: `analysis_v14/H37_xp_supcon/s2_ref.py`, 로그 `logs/s2_ref.log`. PK 샘플러 `pk_batches`와 표현 진단 `diag`는 **이 코드 그대로** 옮긴다(노트북 안에도 같은 코드). 배치 수(273 / 272)와 Stage 1b 진단 값(R5)이 이 로그와 같아야 한다.
5. **참고 (import·복사만, 고치지 않음)**:
   - `analysis_v14/H32_sent_aug/h32_gpu.py`, `analysis_v14/H30_tta/h30_gpu.py`: `name_that_llm_v11_H4.ipynb` 셀을 exec해 Stage 2 fold 0을 다시 학습하는 틀(셀 읽기, 풀 끄기, amp 고정, fold = oof_v4, `deb_train_stage` 호출, 시드 규칙). **가장 가까운 학습 틀이다.**
   - `analysis_v14/H9_pair_expert/`: 같은 Stage 1b 가중치로 **Colab P0**를 S4 경유로 끝낸 실험. `make_v14_H9.py`(노트북 생성기), `colab/`(Colab 도구 일체), `result.md`(실행 기록·시간), `spec_S3.md`. Colab 도구는 이것(또는 `analysis_v14/H22_pair_xenc/colab/`)을 복사해 이름·저장 위치(`out/v14/H37/`)·세션 이름(예 `ntl-v14h37`)만 바꾼다.
   - `analysis_v14/H30_tta/h30_p0_eval.py`: P0 평가(하이브리드 fold 0 교체 SK, bootstrap, 고침/망침, selftest) 틀.
   - `analysis_v14/H14_pair_supcon/p0_eval.py`·`make_v14_H14.py`: 목표 4쌍 쌍 안 정확도·쌍 AUC, `h14_cos_gap` 식.
   - `analysis_v12/H5_pair_rank/h5_eval.py`, `sim_h5.py`: DeBERTa 자리를 바꾸는 5 fold 평가·G2 test 경로 시뮬레이션 틀(시나리오 17개, 슬롯마다 `src` 있음).
   - 원본 노트북: `name_that_llm_v11_H4.ipynb`(데이터 셀, DeBERTa 셀 21: `DebertaClassifier`, `build_deberta`, `deb_tokenize`, `deb_collate`, `deb_train_stage`, `deb_predict`, `load_deb`).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`, `analysis_v11/H6_gamma_nc/gamma_cell.py`(G2, exec만), `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`(BOOT).
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`. 저장소 `.venv`에는 transformers가 없다. 작은 무작위 DeBERTa: `out/v11/H4/smoke/tiny_base/`.
6. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2. V11 fold 0 DeBERTa 단독 BA 0.6019, fold 0 SK 0.6296.

## 핵심 (설계 요약)
- 군 5개(설계 2장): **C0_42 → H37_42 → C0_1042 → H37_1042 → R_42** 순서(앞이 우선). C0·H37 = PK 샘플러(4 라벨 × 4 프롬프트, 한 배치 프롬프트 16개 모두 다름) 16 × 누적 1. H37만 L = CE + 0.3 · SupCon(τ 0.1, 투영 머리 1024→1024→ReLU→128 위, 다른 프롬프트 같은 라벨만 양성, 같은 프롬프트 쌍은 분자·분모에서 마스크). R_42 = 노트북 `deb_train_stage` 그대로(V11 설정 재학습).
- 투영 머리는 C0·H37 모두 학습 시드 정하기 전에 `torch.manual_seed(37)`로 만들고, 옵티마이저 헤드 그룹(lr × 20)에 넣는다(H37만; C0는 안 씀). clip은 투영 포함 전체.
- 같은 시드 = 배치 seed `CFG["seed"] + seed_offset + epoch`(42는 offset 0, 1042는 offset 1000) + 학습 직전 torch/np 시드.
- 학습 뒤 fold 0 540행 로짓, 풀링 z(dropout 전), H37은 투영 u도 저장. 시작 전에 Stage 1b z도.

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **GPU 코드**: `h37_gpu.py`(노트북 셀 exec, H32 `h32_gpu.py` 틀) 또는 생성기 `make_v14_H37.py` → `name_that_llm_v14_H37.ipynb` 중 Colab 도구에 맞는 쪽. 설계 3·4장대로:
   - `h37_train_stage` = 노트북 `deb_train_stage` 복사본. 바뀌는 곳만: ① 배치 = `pk_batches`(두 epoch 미리 만들고 n_steps = 배치 수 합), 누적 1, ② 순전파에서 z를 받아(분류 머리는 `model.head(model.drop(z))` 그대로) H37이면 L_sup 더하기, ③ 투영 머리를 헤드 그룹에, ④ 스텝 로그에 CE·L_sup·앵커 수·같은 프롬프트 쌍 수·배치 라벨 수. 그 밖(warmup·cosine·GradScaler·clip·검증 곡선 10점·건너뜀/overflow 집계)은 한 글자도 바꾸지 않는다. 원본과의 줄 단위 diff를 로그 끝에 출력한다.
   - 산출(설계 4장 표): `out/v14/H37/p0/h37_fold0.npz`, `h37_train.json`, `deb_curve_v14h37.csv`, `h37_gpu.log`. 시간 멈춤 VM 시작 + 2.75시간(끝난 군까지 저장). 끝 표시 `== H37 TRAIN DONE ==`, 실패 표시 `== H37 FAIL ==`. 최대 GPU 메모리를 군마다 기록한다. **OOM이면 멈추고 S2에 알린다**(설계 3.2절).
2. **`smoke_cpu.py`**(`out/v11/H4/smoke/venv/bin/python`, `tiny_base`, 가볍게 nice·2스레드; 무거우면 expq):
   - T1 `pk_batches`를 실제 fold 0 학습 행에 돌려 `logs/s2_ref.log` 2장(배치 수·크기·같은 프롬프트 쌍 0)과 같음.
   - T2 SupCon 구현 = numpy 기준 구현(무작위 u, 일부러 같은 프롬프트 쌍과 양성 없는 앵커를 넣은 배치) 상대 차이 < 1e-6, 같은 프롬프트 쌍이 분자·분모에서 빠짐.
   - T3 H37에서 본체·투영 머리에 기울기가 흐르고, C0에서는 투영 머리 기울기 None.
   - T4 같은 설정 C0를 두 번 돌리면 로짓 같음(CPU 결정성).
   - **T5 λ = 0인 H37 코드 = C0**: 로짓 최대 절대 차이 0(투영 머리 순전파가 난수를 안 씀).
   - T6 산출 형식·끝 표시.
3. **평가 코드** (`analysis_v14/H37_xp_supcon/`):
   - `p0_eval.py`(H30 `h30_p0_eval.py` 틀): 설계 5.1절 지표 전부(단독 BA, 하이브리드 fold 0 SK와 Δ·bootstrap, 고침/망침 vs C0_s·vs V11, 표현 진단 표(`s2_ref.diag` 그대로, Stage 1b·R_42·C0_s·H37_s 원/평균 뺌, H37 u), 목표 4쌍, C0_s − R_42, R_42 − V11) + 5.2절 P0-1 ~ P0-3 입력 줄 + 5.3절 R1·R2·R3·R4·R5·R6. 판정 숫자는 `out/v14/H37/p0_eval[_selftest].json`에도 쓴다.
   - `sim_h37.py`(`sim_h5.py` 복사, 군 만드는 부분만): P0 모드 = 하이브리드(fold 0만 교체) H_C0_s·H_H37_s·V11로 G2 test 경로 17개 시나리오, ① 표본 전체 BA Δ̄(P 6개)·P7 최솟값, ② `fold[src] == 0` 슬롯만의 BA Δ̄(P 6개). 본 단계 모드 = 5 fold OOF 군(설계 6장).
   - `h37_eval.py`(`h5_eval.py` 복사): 본 단계 SK·C1·C5·C6, 8쌍 표, recall, 고침/망침. `run_h37.sh`.
   - **selftest**(H37 로짓 = C0 로짓, 모든 군 = V11)로 R4·R6(본 단계 R1'·R3'·R6')을 먼저 통과시킨다(expq `cpu`).

### 2단계: P0 (Colab T4, S1 승인 ≤ 3시간)
- 1단계 smoke와 selftest가 통과하면 **S4(`ctx_ea59e09f0ee3`)에 Colab 요청**을 보낸다(PROTOCOL 'S4 실행 요청 형식', 본문 '요청자' 줄에 네 dispatch id). 같은 줄을 `out/orchestration/requests.md`에 적는다. Colab GPU 자리는 계정당 하나다. **H22가 런타임을 놓은 뒤에** 쓴다(S1 결정). 다른 세션이 쓰고 있으면 S4 큐에서 기다린다(`pgv4-*`는 건드리지 않는다). 3시간 넘게 자리가 안 나면 S2에 `send --type status`로 알린다.
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' S4 절: 15분 안에 `out/orchestration/queue.md`, running이면 로그, done이면 산출 파일 시각·끝 표시·Traceback 없음). VM에 올릴 것: Stage 1b 가중치(0.87GB, md5 `7e8c71a25a23d3d0ec04957bab563d6c`), `ntl_deb_base/`, train 데이터, `analysis_v4/oof_v4.npz`, 코드. 받아 올 것: `out/v14/H37/p0/` 전부.
- 받아 온 뒤 `p0_eval.py`와 `sim_h37.py --p0`을 expq `cpu`로 돌린다(1분 안이면 nice·2스레드로 직접 돌려도 된다). **결과를 S2에 `send --type status`로 보고하고 기다린다.** 보고에는 P0-1 ~ P0-3 입력 줄, R1 ~ R6, 표현 진단 표, G2 경로 근사, 군마다 시간·최대 메모리를 넣는다.

### 3단계: 본 단계 (S2가 "S1 승인, 진행"이라고 알린 뒤에만)
- 설계 6장: C0_42, H37_42, C0_1042, H37_1042 fold 1~4를 S4에 Colab 요청(군 순서대로, 필요하면 VM 두 개) → OOF 4개 조립(fold 0 = P0 로짓, R5') → `run_h37.sh`(h37_eval.py → sim_h37.py)를 expq `cpu`로.
- `result.md`에 설계 7장 C1 ~ C6 숫자와 6.1절 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다). 결과를 S2에 `send --type status`로 보고하고 기다린다.

### 4단계: 마무리와 보고
- `result.md` 끝에 삭제 후보와 크기(12-03 디스크 규칙: VM 실행 사본, smoke 산출, 큰 특징 파일)를 적는다. 직접 지우지 않는다. 5GB 넘는 산출을 받기 전에는 `df`로 남은 공간을 확인한다(설계 때 25GB).
- 커밋: 자기 파일만(`analysis_v14/H37_xp_supcon/` 아래 네가 만든 파일, `name_that_llm_v14_H37.ipynb`). S2 파일(`design.md`, `spec_S3.md`, `s2_ref.py`, `logs/s2_ref.log`)은 고치지 않는다. `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0, 그리고 했으면 C1 ~ C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)". P0가 거짓으로 끝나 S2가 "끝"이라고 하면 그때 worker_done을 보낸다.
- 8장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다(짧은 확인용 계산만). 서버는 4코어·23GB를 다른 가설과 나눠 쓴다.
- 폴링 스크립트로 Orca 메일을 확인하지 않는다(Orca가 깨운다). 큐 반영 확인은 파일·프로세스를 본다(PROTOCOL).
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 대회 규칙: train 지문은 학습용 Colab VM에만 올린다. 지문 원문을 로그·문서에 옮기지 않는다.
- GPU 사용 범위·대회 제출은 S1이 정한다. 직접 제출하지 않는다.
- 막히면 S2에 `send --type escalation`, 질문은 `ask`.
