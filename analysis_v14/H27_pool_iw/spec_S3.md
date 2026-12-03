# S3 "v14 실험 H27" 스펙

너는 S3 "v14 실험 H27"다. 상위는 S2 "실험 설계 v14-H27"(dispatch ctx_9caf3fcf2e4e)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
3. **설계 `analysis_v14/H27_pool_iw/design.md`** (이 실험의 전부. 고정값·판정 기준·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, 고치지 않음):
   - 문체 27개: `analysis_intra_org/features.py`(`FEATURES`, `feats`), 변환은 `analysis_v12/H7_trio_stylo/h7lib.py`의 `stylo_from_features`(log1p(clip(x, 0))).
   - 풀 행·묶음: `out/v14/H23/topic/pool_topic.parquet`(id, bundle, c64, c8; 230,950행), 만든 코드 `analysis_v14/H23_topic_grl/topic_build.py`(H4 Stage 1b 풀 재현 규칙). MiniLM(R-a 기록용): `out/v14/H23/topic/pool_emb_minilm_rows.npy`, `pool_emb_minilm_rowidx.npy`, `train_emb_minilm.npy`. 모두 읽기만.
   - 바로 앞 같은 꼴 실험(Stage 1b 교체, P0a → Kaggle DDP P0b → 본 평가): **`analysis_v14/H23_topic_grl/`** (`h23_train.py` DDP·모드, `make_v14_H23.py`, `smoke_cpu.py`, `kernel_smoke/`, `make_kernel_H23.py`, `p0b_eval.py`, `h23_eval.py`, `sim_h23.py`, `run_h23.sh`). GRL·주제 헤드는 빼고 행 가중치만 넣는다.
   - v11 DeBERTa H4: `analysis_v11/H4_deb_stage1_ep2/`, 노트북 `name_that_llm_v11_H4.ipynb`(가중 손실 경로 `(per_row * weights[batch]).mean()` 이미 있음).
   - 평가: `analysis_v12/H9_clean_pool_s1b/` (`h9_eval.py`, `sim_h9.py`), `analysis_v12/H1_blend_w/h1lib.py`, `analysis_corpus/common.py`는 import만.

## 할 일 (단계마다 S2 확인 지점이 있다)
파일은 모두 `analysis_v14/H27_pool_iw/` 아래, 산출물은 `out/v14/H27/`. 학습 노트북은 `name_that_llm_v14_H27_train.ipynb`(H4 노트북에서 `make_v14_H27.py`로 만듦). 후보 노트북 `name_that_llm_v14_H27.ipynb`는 채택 뒤 S2가 지시할 때만.

### 1단계 — P0a (CPU, ≤ 1시간)
1. `p0a_iw.py`: 설계 2·3장 그대로.
   - 풀 230,950행(R4: `pool_topic.parquet`와 id 순서 같음, 라벨별 행 수 = H4), train 2,699행 문체 27개 계산(4프로세스, 캐시 `out/v14/H27/stylo27_{pool,train}.npy`).
   - D 교차적합(3.1, R7), A1·A2, 3.3 가중치 규칙(α 고르기), A3 ESS, A4 대리 효과(cross-fit, bootstrap), R-a~R-e 기록.
   - 저장: `out/v14/H27/pool_weights.parquet`, `out/v14/H27/p0a.json`(A1~A4, α, ESS, 가중치 통계·md5).
   - 로그 `logs/p0a_iw.log` 끝에 `P0a 참` 또는 `P0a 거짓`과 P0a-1~3 숫자, 그리고 끝 표시 줄.
2. expq cpu로 낸다(est_mem_gb 5, est_cores 4, timeout_h 2). 큐 반영을 PROTOCOL대로 직접 확인한다. 실행 전 작은 표본(예 풀 2,000행)으로 직접 동작 점검만 해도 된다(< 1분, 1코어).
3. **P0a 결과를 S2에 `send --type status`로 보내고(A1 AUC, A2 최소/중앙/최대, α와 라벨별 최소·전체 ESS/N, A4 Δ_proxy [구간] P fold, R-a·R-c 요약 한두 줄), S2의 답을 기다린다.** P0a 거짓이면 S2가 기각하고 너는 result.md를 쓴 뒤 worker_done.
4. P0a가 도는 동안 2단계 코드(학습 노트북·DDP 스크립트·smoke·커널·평가 스크립트)를 미리 만들어도 된다. **GPU 커널과 Kaggle 데이터셋 업로드는 S2가 진행을 알린 뒤에만** 낸다.

### 2단계 — P0b (Kaggle GPU, S1 승인 뒤, ≤ 4시간 smoke 포함)
5. `make_v14_H27.py`: H4 노트북에서 학습 노트북을 만든다(설계 4.1: Stage 1b 행 가중치 = 라벨 균형 × w(`pool_weights.parquet`를 `id`로 붙임, 빠진 행 0), 검증 6점, `deb_file_tag="v14h27"`). 바꾼 셀은 H4와 줄 단위 diff를 출력한다.
6. `h27_train.py`(h23_train 복사, GRL·주제 헤드·추출 모드 제거). `smoke_cpu.py`로 설계 6.3 S-a~S-d를 확인한다(특히 **S-b: w ≡ 1이면 H4 코드와 손실·기울기 최대 차이 0**).
7. Kaggle 비공개 입력 데이터셋(예 `blkbeansoymilk/ntl-v14h27-in`: `ntl_deb_v10_stage1.pt`, `pool_weights.parquet`) 업로드는 expq cpu 작업으로 낸다. 커널 폴더 `kernel_smoke/`, `kernel_p0b/`(`"is_private": true`, T4 2대, 인터넷 없음).
8. smoke 커널(≤ 20분: 0스텝 점검 + 200스텝 시간·메모리) → **예상 합계(smoke 포함)가 4시간을 넘으면 본 커널을 내지 말고 S2에 escalation.** 스텝을 줄여 맞추지 않는다.
9. 본 P0b 커널: Stage 1b(가중) → Stage 2 fold 0(설계 5.1). expq `kaggle_kernel`, timeout_h 8, `download_dir` `out/v14/H27/p0b/`(빈 폴더). 받기 전에 `df -h .`. 끝나면 산출물·로그·R5를 직접 확인한다.
10. `p0b_eval.py`(H23 p0b_eval 복사, B4 탐침 제거): 설계 5.2 B1~B3, C0h5 하이브리드 참고, R6. 로그 `logs/p0b_eval.log` 끝에 `P0b 참` 또는 `P0b 거짓`과 P0b-1·2 숫자.
11. **P0b 결과를 S2에 `send --type status`로 보내고 기다린다.** 거짓이면 S2가 기각하고 너는 result.md를 쓴 뒤 worker_done.

### 3단계 — 본 평가 (S2가 진행을 알린 뒤에만)
12. 본 학습 커널 `kernel_main/`: P0b의 H27 Stage 1b 가중치에서 Stage 2 fold 1~4 + 전체 모델, 그리고 H27r fold 0~4(설계 6.1). 결과 `ntl_deb_v14h27_oof.npz`(fold 0은 P0b 것), `ntl_deb_v14h27r_oof.npz`, `ntl_deb_v14h27_full.pt`.
13. `h27_eval.py`(h9_eval 복사, 군 V11 / C0h5 / H27 / H27r, R1·R2, selftest), `sim_h27.py`(sim_h9 복사, R3), `run_h27.sh`(set -e, 단계 인자, 끝 표시 줄). selftest(H27 = H27r = V11 OOF → Δ 정확히 0)를 먼저 한다. 7장 C1~C5 입력을 `out/v14/H27/h27_eval.json`에.

### 공통
14. R·S 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
15. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: P0a → P0b → **G2 test 경로(C2·C3)** → SK(C1·C4·C5) → 참고 표(R-a~R-e, 8쌍, 라벨별 recall, 학습 곡선, GPU 시간). 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일(체크포인트, Stage 1b 가중치, 문체 캐시 등)과 크기를 적는다(직접 지우지 않음).
16. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다.
17. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0a·P0b 숫자, (본 평가까지 했으면) G2 Δ̄·P7 최솟값, SK Δ(H27 − V11, H27 − C0h5, H27r − V11) [구간] P fold 수, result.md 경로.

## 실행 큐 규칙
- CPU 작업, Kaggle 커널, 1GB 넘는 작업(업로드·다운로드 포함)은 **expq**로 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`(형식 `tools/exp_queue/README.md`). `requester_dispatch`에 네 dispatch id. submit이 낸 작업 id를 적어 두고, 1분 안에 `out/orchestration/cpu_queue.md`에 줄이 있는지, running이면 `ps`와 로그 크기, done이면 산출물 시각·끝 표시·Traceback 없음을 직접 확인한다. 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다. 짧은 점검(수 초~1분, < 1GB, 1코어)은 직접 돌려도 된다.
- 이 실험의 GPU는 **Kaggle**이다(설계). Colab을 써야 하게 되면 S2에 먼저 묻는다. Colab은 S4 `ctx_ea59e09f0ee3`에 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`(본문에 네 dispatch id) + `out/orchestration/requests.md`에 한 줄 기록이다. `pgv4-*` Colab 세션은 절대 건드리지 않는다.
- Kaggle GPU 대기가 몇 시간 걸릴 수 있으니 expq `timeout_h`를 넉넉히(8) 잡는다. Kaggle 대회 제출은 하지 않는다.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask). `out/v10/`, `out/v11/`, `out/v12/`, `out/v14/H8/`, `out/v14/H23/`은 읽기만 한다.
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 고정값(피처, D 설정, 가중치 규칙·α 후보·자르기 10, 대리 모델 설정, 학습 설정)과 기준을 바꾸지 않는다.
- 5GB가 넘는 산출물을 받기 전에 `df -h .`로 남은 공간을 확인한다.
