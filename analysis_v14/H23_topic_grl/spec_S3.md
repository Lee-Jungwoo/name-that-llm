# S3 "v14 실험 H23" 스펙

너는 S3 "v14 실험 H23"다. 상위는 S2 "실험 설계 v14-H23"(dispatch ctx_9bca75e96d7a)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
3. **설계 `analysis_v14/H23_topic_grl/design.md`** (이 실험의 전부. 고정값·판정 기준·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, 고치지 않음):
   - v11 DeBERTa H4: `analysis_v11/H4_deb_stage1_ep2/` (`design.md`, `make_v11_H4.py`, `h4_eval.py`, `kernel/`, `colab/make_deb_run.py`), 노트북 `name_that_llm_v11_H4.ipynb`(셀 18 `make_batches`, 셀 21 `DebertaClassifier`·`deb_train_stage`·`deb_stage1_pool`).
   - 같은 꼴의 앞 실험(Stage 1b 바꾸기 + V11/C0h5/H/Hr 평가): `analysis_v12/H9_clean_pool_s1b/` (`h9_eval.py` → **복사해 `h23_eval.py`**, `sim_h9.py` → **복사해 `sim_h23.py`**, `make_v12_H9.py`, `result.md`).
   - H4 Stage 1b 임베딩·로짓(P0a·P0b 비교용, 읽기만): `out/v14/H8/emb/` (`train_emb.npy`, `train_logits.npy`, `train_ids.npy`, `pool_emb.npy`, `pool_logits.npy`, `pool_meta.npz`), 만든 코드 `analysis_v14/H8_deb_knn/`.
   - Kaggle GPU 커널 틀: `analysis_v14/H14_pair_supcon/kernel_p0/`, `analysis_v11/H4_deb_stage1_ep2/kernel/`.
   - D4P(C4) 계산: `analysis_v14/H19_pair_wide/h19lib.py` (import만).
   - `analysis_corpus/common.py`(LABELS, load_train), `analysis_v12/H1_blend_w/h1lib.py`는 import만.

## 할 일 (단계마다 S2 확인 지점이 있다)
파일은 모두 `analysis_v14/H23_topic_grl/` 아래, 산출물은 `out/v14/H23/`. 학습 노트북은 `name_that_llm_v14_H23_train.ipynb`(H4 노트북에서 `make_v14_H23.py`로 만듦). 후보 노트북 `name_that_llm_v14_H23.ipynb`는 채택 뒤 S2가 지시할 때만.

### 1단계 — P0a (CPU)
1. `topic_build.py` (torch venv `out/v11/H4/smoke/venv/bin/python`): 설계 2장 — H4 Stage 1b 풀 230,950행 재현(행 수 다르면 멈춤), 묶음 41,994개, MiniLM 임베딩(묶음당 ≤ 8행 + train 2,699행), KMeans 64·8, A0 점검, 풀 탐침 표본 `probe_ids.npy`(20,000행, `default_rng(0)`), R4. 산출물 `out/v14/H23/topic/`. 모델 다운로드가 안 되면 S2에 escalation.
2. `p0a_eval.py` (torch venv 또는 .venv): 설계 3장 A1·A2·A3·참고 탐침·R7. 로그 `logs/p0a_eval.log` 끝에 `P0a 참` 또는 `P0a 거짓`과 P0a-1·P0a-2 숫자.
3. expq cpu로 낸다(군집: est_mem_gb 5, est_cores 4, timeout_h 3 / P0a: est_mem_gb 4, est_cores 2, timeout_h 1). 큐 반영을 PROTOCOL대로 직접 확인한다.
4. **P0a 결과를 S2에 `send --type status`로 보내고(P0a-1 탐침 정확도·우연 수준·비율, P0a-2 BA, A0-b, A3 요약), S2의 답을 기다린다.** P0a 거짓이면 S2가 기각하고 너는 result.md를 쓴 뒤 worker_done.
5. P0a가 도는 동안 2단계 코드(학습 노트북·DDP·커널·smoke·평가 스크립트)를 미리 만들어도 된다. GPU 커널은 S2가 P0a 참을 알린 뒤에만 낸다.

### 2단계 — P0b (Kaggle GPU, S1 승인 ≤ 4시간, smoke 포함)
6. `make_v14_H23.py`: H4 노트북에서 학습 노트북을 만든다(설계 4.1의 GRL 주제 헤드, λ 일정, 주제 손실·기록, 주제 헤드 뺀 Stage 1b 저장, 검증 6점, `deb_file_tag="v14h23"`). 바꾼 셀은 H4와 줄 단위 diff를 출력한다.
7. **DDP(T4 2대)**: 노트북 셀을 모듈로 쓰는 학습 스크립트를 `torchrun --nproc_per_node 2`로 돌린다(설계 4.1 DDP 절). H4와 같은 16행 묶음 순서(seed 43)를 두 rank에 8행씩 나눈다. `smoke_cpu.py`로 CPU에서 작은 DeBERTa(예 `microsoft/deberta-v3-xsmall`, HF 캐시에 있음)로 (a) 학습 경로가 돌고, (b) DDP 2 rank(gloo) 한 스텝 기울기 = 한 프로세스 누적 2 기울기(상대 차이 < 1e-4), (c) λ 일정, (d) 저장한 Stage 1b를 H4 Stage 2 코드가 읽는지 확인한다.
8. Kaggle 비공개 입력 데이터셋(예 `blkbeansoymilk/ntl-v14h23-in`: `ntl_deb_v10_stage1.pt` 0.87GB, `pool_topic.parquet`, `probe_ids.npy`)을 만든다. 업로드는 expq cpu 작업으로 낸다. 커널 폴더 `kernel_p0b/`(`"is_private": true`, `machine_shape` NvidiaTeslaT4, 인터넷 없음).
9. smoke 커널(≤ 20분: 0스텝 점검 + 200스텝 시간·메모리) → **예상 합계(smoke 포함)가 4시간을 넘으면 본 커널을 내지 말고 S2에 escalation.** 스텝을 줄여 맞추지 않는다.
10. 본 P0b 커널: Stage 1b + GRL → Stage 2 fold 0 → 추출(설계 5.1). expq `kaggle_kernel`, timeout_h 8, `download_dir` `out/v14/H23/p0b/`(빈 폴더). 받기 전에 `df -h .` 확인. 끝나면 산출물·로그·R5를 직접 확인한다.
11. `p0b_eval.py`: 설계 5.2 B1~B4, R6. 로그 `logs/p0b_eval.log` 끝에 `P0b 참` 또는 `P0b 거짓`과 P0b-1~3 숫자.
12. **P0b 결과를 S2에 `send --type status`로 보내고 기다린다.** S2가 S1에 본 학습 GPU를 묻는다. 거짓이면 S2가 기각하고 너는 result.md를 쓴 뒤 worker_done.

### 3단계 — 본 평가 (S2가 진행을 알린 뒤에만)
13. 본 학습 커널 `kernel_main/`: P0b의 H23 Stage 1b 가중치에서 Stage 2 fold 1~4 + 전체 모델, 그리고 H23r fold 0~4(설계 6.1). 결과 `ntl_deb_v14h23_oof.npz`(fold 0은 P0b 것), `ntl_deb_v14h23r_oof.npz`, `ntl_deb_v14h23_full.pt`.
14. `h23_eval.py`(h9_eval 복사, 군 V11 / C0h5 / H23 / H23r, R1·R2, selftest, D4P 판, 주제 탐침), `sim_h23.py`(sim_h9 복사, R3), `run_h23.sh`(set -e, 단계 인자, 끝 표시 줄). selftest(H23 = H23r = V11 OOF → Δ 정확히 0)를 먼저 한다. 7장 C1~C5 입력을 `out/v14/H23/h23_eval.json`에.

### 공통
15. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
16. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: P0a → P0b → **G2 test 경로(C2·C3)** → SK(C1·C4·C5) → 참고 표(B4 탐침, D4P 판, 8쌍, 라벨별 recall, 학습 곡선, 주제 헤드 정확도, GPU 시간). 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일(체크포인트, Stage 1b 가중치, 임베딩 캐시 등)과 크기를 적는다(직접 지우지 않음).
17. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다.
18. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0a·P0b 숫자, (본 평가까지 했으면) G2 Δ̄·P7 최솟값, SK Δ(H23 − V11, H23 − C0h5, H23r − V11) [구간] P fold 수, 탐침 변화, result.md 경로.

## 실행 큐 규칙
- CPU 작업, Kaggle 커널, 1GB 넘는 작업(업로드·다운로드 포함)은 **expq**로 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`(형식 `tools/exp_queue/README.md`). `requester_dispatch`에 네 dispatch id. submit이 낸 작업 id를 적어 두고, 1분 안에 `out/orchestration/cpu_queue.md`에 줄이 있는지, running이면 `ps`와 로그 크기, done이면 산출물 시각·끝 표시·Traceback 없음을 직접 확인한다. 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다. 짧은 점검(수 초~1분, < 1GB, 1코어)은 직접 돌려도 된다.
- 이 실험의 GPU는 **Kaggle**이다(S1 결정). Colab을 써야 하게 되면 S2에 먼저 묻는다. Colab 규칙은 S4 `ctx_ea59e09f0ee3`에 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`(본문에 네 dispatch id) + `out/orchestration/requests.md`에 한 줄 기록이다. `pgv4-*` Colab 세션은 절대 건드리지 않는다.
- Kaggle GPU 대기가 몇 시간 걸릴 수 있으니 expq `timeout_h`를 넉넉히(8) 잡는다. Kaggle 대회 제출은 하지 않는다.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask). `out/v10/`, `out/v11/`, `out/v12/`, `out/v14/H8/`은 읽기만 한다.
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 고정값(K 64, λ 0.1과 일정, 헤드 구조, 학습 설정)과 기준을 바꾸지 않는다.
- 5GB가 넘는 산출물을 받기 전에 `df -h .`로 남은 공간을 확인한다.
