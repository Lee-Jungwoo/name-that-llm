# S3 "v12 실험 H2" 스펙: GPT 전용 DeBERTa 5-way 헤드 + 조건부 라우팅

너는 S3 "v12 실험 H2"이다. 상위는 S2 "실험 설계 v12-H2"(dispatch **ctx_372a425983cb**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(아래).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. **설계: `analysis_v12/H2_gpt_head/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정 기준(6장)은 S2가 판정한다.
4. 참고 코드: `analysis_v11/H4_deb_stage1_ep2/` (`design.md`, `make_v11_H4.py`, `h4_eval.py`, `colab/`, `smoke_cpu.py`, `spec_S3.md`), `analysis_v11/H11_aug_stage2/` (`make_v11_H11.py`, `colab/`). 이 파일들은 **import·복사만** 하고 고치지 않는다.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬 `h4_eval.log` H4 줄) / 0.6427(커널), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- BASE = v11 블렌드(n-gram v8 + LoRA v9 + DeBERTa H4 `out/v11/H4/ntl_deb_v11h4_oof.npz`, 0.6/0.2/0.2) + 회사 게이트.

## 할 일

### 1단계: CPU 준비 (GPU 요청 전에 끝냄)
1. `analysis_v12/H2_gpt_head/colab/`: H4(`analysis_v11/H4_deb_stage1_ep2/colab/`)와 H11의 Colab 도구를 복사해 H2용으로 고친다. 세션 이름 `ntl-v12h2`, 서버 저장 위치 `out/v12/H2/`(S43 `s43/`, C1 `c1/`), 시작 가중치 업로드는 `out/v11/H4/ntl_deb_v11h4_stage1.pt`(md5 `7e8c71a25a23d3d0ec04957bab563d6c`, 읽기만)를 VM의 `/content/data/deb-init/`에 올림. 실행 순서는 설계 3.4절(H2 → S43 → 시간이 남으면 C1).
2. `analysis_v12/H2_gpt_head/make_v12_H2.py`: `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5를 기록하고 확인) → **`name_that_llm_v12_H2.ipynb`** (학습 노트북, 저장소 루트). 설계 3.2·3.3절을 넣는다:
   - CFG 새 키(예): `deb_gpt_head=True`, `deb_file_tag="v12h2"`, `deb_stage1_init="ntl_deb_v11h4_stage1.pt"`, `deb_g1_lr=1e-5`, `deb_g1_warmup=0.05`, `deb_g1_epochs=1`, `deb_g2_seed=42`, `deb_g1_skip=False`(C1용), `deb_skip_full`.
   - G1: GPT 5라벨 풀 행(train prompt id 겹침 제외, 75,447행 기대) + 라벨 균형 가중치, 18-way 헤드의 GPT 5행을 잘라 붙인 5-way 헤드, **0스텝 점검**(설계 3.2절: 18-way 로짓 GPT 5열 vs 5-way 로짓, 최대 절대 차이 ≤ 0.05, 다르면 멈춤).
   - G2: fold k 밖 GPT 행으로 학습, **fold k의 모든 행**을 5-way로 예측. 전체 학습 모델 `ntl_deb_v12h2_full.pt` + test 5-way 로짓 `ntl_deb_v12h2_test.npy`.
   - 산출물 키·이름은 설계 3.3절 표 그대로. 저장 가중치 cfg에 `deb_gpt_head`, `deb_stage1_init`, G1 설정이 남게 한다.
   - n-gram, LoRA, 블렌드, 게이트 셀은 건드리지 않는다. 머리말·4-2장에 v12-H2 변경을 짧게 적는다(존댓말).
   - S43 = 설정 덮어쓰기 `{"deb_g2_seed": 43, "deb_file_tag": "v12h2s43", "deb_skip_full": true}` + G1 결과(`ntl_deb_v12h2_g1.pt`)를 불러 G1 건너뜀. C1 = `{"deb_g1_skip": true, "deb_file_tag": "v12h2c1", "deb_skip_full": true}`.
3. CPU 점검(`smoke_cpu.py`처럼): 작은 DeBERTa 또는 가짜 모델로 G1 몇 스텝 → G2 fold 하나가 돌고, 산출물 키·모양([2,699 × 5])이 맞는지. 1GB 넘거나 오래 걸리면 expq로 낸다.
4. `analysis_v12/H2_gpt_head/h2_eval.py`: `h4_eval.py`를 복사해 고친다(설계 4·5장). BASE 재현 점검(M0 0.5972, M1 0.6342, M2 0.6420, 게이트 + Sinkhorn 0.6446, ± 0.0005)과 **selftest**(헤드 = H4 DeBERTa OOF의 GPT 5열, β = 0이면 Δ 정확히 0)를 expq `cpu`로 돌려 `logs/h2_eval_selftest.log`에 남긴다. 판정 입력 줄(Δ, 구간, P, fold 부호 수, 다른 회사 recall 평균 변화, S43 Δ)을 따로 출력한다.
5. 1단계가 끝나면 S2에게 `send --to dispatch:ctx_372a425983cb --type status`로 짧게 알린다(selftest 로그 끝, 실행 사본 경로).

### 2단계: Colab 실행 (S2가 "GPU 승인"을 보낸 뒤에만)
- **S2에게서 "GPU 승인" 메시지를 받기 전에는 S4에 요청하지 않는다.** (GPU 사용은 S1이 정하고 S2가 전달한다.)
- 승인 뒤: **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch` 요청하고, 본문은 `out/v12/H2/req/s4_request.md`에 둔다. **`out/orchestration/requests.md`에 한 줄 적는다**(시각, 요청자 이름·dispatch id, 제목, 실행물 경로).
- PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다(15분 안에 queue.md 줄 확인, 없으면 재전송 + requests.md "재전송" 줄, running이면 세션 이름·로그 확인, done이면 산출물 시각·완료 문자열·Traceback 없음 직접 확인). 기다릴 때는 백그라운드 명령을 쓰고, orca 메일 폴링은 하지 않는다.
- 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 3시간 넘게 자리가 안 나면 S2에게 알린다(Kaggle 커널로 넘길지 S2가 정함).
- 예상: GPU 약 2.3시간(G1 약 1.6시간 + G2 약 15분 + S43 약 12분 + C1 약 12분), VRAM은 H4와 같은 수준(T4 16GB 안). `NTL_STOP_AT` = VM 시작 + 7.3시간.

### 3단계: 평가
- 산출물이 서버에 오면 `h2_eval.py`를 expq `cpu`(가벼움, 약 2GB·1코어·수 분)로 돌려 `analysis_v12/H2_gpt_head/logs/h2_eval.log`에 남긴다. Colab 로그·곡선은 `logs/`에 복사한다.
- 설계 7장의 진단을 모두 출력한다.

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + requests.md 기록.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v12/H2_gpt_head/` 아래(설계·spec는 S2 것이니 고치지 않음), `name_that_llm_v12_H2.ipynb`, 산출물 `out/v12/H2/`.
- `out/v11/`, `out/v10/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다.

## 보고 (S2에게)
- 질문은 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게, 판정 입력 표(Δ(H2), 구간, P, fold 부호, 다른 회사 recall 평균 변화, Δ(S43), 참고 줄), 핵심 진단(헤드 5-way 정확도, 게이트 오답·헤드 정답 수), 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
- 채택되면 S2가 2단계(후보 노트북·커널)를 따로 보낸다. 그 전에는 하지 않는다.
