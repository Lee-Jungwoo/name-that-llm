# S3 "v14 실험 H16": 어려운 쌍 라벨별 미세조정 소형 LM(Qwen3-1.7B-Base LoRA) 우도비 쌍 재분배 (Kaggle GPU)

너는 S3 "v14 실험 H16"이다. 상위는 S2 "실험 설계 v14-H16"이다(이 스펙을 보낸 쪽, 보고는 `--to`를 생략한 send / ask / worker_done으로 간다).
저장소: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). ORCA = `/home/ubuntu/.orca/cli/bin/orca`.

## 먼저 읽을 것 (순서대로, 처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙'.
2. `out/orchestration/spec_v14.md` — v14 규칙(기준 v11, 주 지표 SK + G2 test 경로).
3. **설계: `analysis_v14/H16_lm_ratio/design.md`** — 이것이 네 일의 전부다. 3장·5.3절·7장의 숫자와 규칙은 바꾸지 않는다. 설계와 다르게 해야 하면 먼저 S2에 ask.
4. 참고 구현(복사만, 고치지 않음):
   - 재분배·평가·G2: `analysis_v14/H19_pair_wide/` (`h19lib.py`, `h19_eval.py`, `sim_h19.py`, `run_h19.sh`), `analysis_v14/H10_pair_ngram/` (`p0_eval.py`).
   - S2 기준 계산(보정 식 `nested_cal`): `analysis_v14/H16_lm_ratio/s2_ref.py`, `logs/s2_ref.log`.
   - 묶음 F 데이터 규칙: `analysis_v14/H13_fg3_expert/build_e1.py`, `logs/build_e1.log` (H13은 WSL에서 돌아 out 파일은 이 서버에 없다. 규칙을 복사해 `out/v14/H16/data/`에 다시 만든다).
   - Kaggle GPU 커널 생성·데이터셋 올리기: `analysis_v14/H12_lora_s1b_clean/` (`make_v14_H12.py`, `kernel_H12/kernel-metadata.json`, `run_h12.sh`의 kds 단계), `analysis_v14/H9_pair_expert/make_v14_H9.py`, LoRA 구현은 `name_that_llm_v12_H6.ipynb` 셀 18(H13 `train_h13.py`가 복사한 것과 같은 `LoRALinear`).
   - 블렌드·게이트: `analysis_v12/H1_blend_w/h1lib.py` (import만).

## 할 일 (design.md 5.1절 단계)
1. **data** (expq cpu): `build_data.py` — 묶음 F 행(39,761, 라벨 × 출처 표가 H13 `build_e1.log`와 같음), 묶음 G·F의 seed 0·1 학습 행(G 7,148 × 2, F 11,022 × 3), (id, 라벨, fold) 표, R7 점검. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-v14h16-data`로 올린다(PROTOCOL: 새 파일이므로 승인 불필요, `"isPrivate": true` 확인).
2. **smoke** (expq cpu): `smoke_cpu.py` — 무작위 초기화 작은 Qwen3(2층, hidden 64, 실제 토크나이저)로 노트북 학습·점수 경로 전부(E1 → E2 fold → 점수 npz, 이어 하기 포함), 그리고 평가 selftest(R1 ~ R6, LM 점수 자리에 v9 4B 로짓으로 만든 가짜 점수). 토크나이저는 H12 `smoke_cpu.py`처럼 로컬 캐시 `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct`(Qwen 계열 BPE)를 쓴다. 인터넷으로 모델을 받지 않는다.
3. **P0** (expq `kaggle_kernel`, GPU): `kernel_p0/` (묶음 G seed 0). 받은 뒤 expq cpu로 `p0_eval.py` → `out/v14/H16/p0.json`, 로그 끝 줄 `P0 통과` 또는 `P0 거짓`.
   - **P0 거짓이면 멈추고** 본 커널은 돌리지 않는다. result.md를 쓰고 커밋한 뒤 worker_done으로 보고한다(판정은 S2가 한다).
   - P0 통과면 S2 답을 기다리지 않고 본 1로 간다(S2에 status 한 줄).
4. **본 1** (Kaggle GPU): `kernel_m1/` (묶음 F seed 0 + E2 전체 5라벨) → `h16_eval.py`(H16·C4·H16e1·C4b, H16s 없이). **중간 멈춤: Δ_SK(H16 − V11) ≤ 0이면 본 2 없이 멈추고 보고**(design 5.1절).
5. **본 2** (Kaggle GPU): `kernel_m2/` (seed 1, 5라벨) → `h16_eval.py` 전체 + `sim_h16.py`(G2 test 경로).
6. `result.md`에 로그 숫자를 그대로 옮긴다(판정은 쓰지 않는다. design 5.3절 함께 보고·8장 항목, 재현 점검 표, 실행 기록 표: 작업 id·시작/끝·시간·메모리·Kaggle 커널 버전·GPU 종류와 수). 디스크 삭제 후보(어댑터, 커널 출력 등)와 크기도 적는다(삭제는 하지 않음).
7. 자기 파일만 커밋·푸시한다(`analysis_v14/H16_lm_ratio/` 아래 S3가 만든 파일. `out/`은 커밋 안 함). PROTOCOL 저장소 규칙: `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`. 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## 실행 큐 규칙 (반드시)
- **CPU 작업·Kaggle 커널·1GB 넘는 작업은 모두 expq**에 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (형식 `tools/exp_queue/README.md`). 요청 JSON은 `out/v14/H16/req/`에 둔다.
  - 필수: `title`, `requester_name` = "v14 실험 H16", **`requester_dispatch` = 네 dispatch id**, `kind`.
  - cpu: `cmd`, `log`, `est_mem_gb`, `est_cores`, `outputs`, `done_marker`, `fail_marker`, `timeout_h`. 스크립트는 `set -e`와 끝 표시 줄.
  - kaggle_kernel: `kernel_dir`, `download_dir`(없거나 빈 폴더: `out/v14/H16/k_p0/` 등), `outputs`, `done_marker`, **`timeout_h` 넉넉히(P0 8, 본 커널 12)**. 메타데이터 `"is_private": true`, `"enable_gpu": true`, `"enable_internet": false`, `model_sources`에 `qwen-lm/qwen-3/Transformers/1.7b-base/1`, `competition_sources`에 `name-that-llm`, `dataset_sources`에 `blkbeansoymilk/ntl-v14h16-data`.
- PROTOCOL 'S3의 큐 반영 확인' 절대로 직접 확인한다: submit 종료 코드와 작업 id, 1분 안 `out/orchestration/cpu_queue.md` 줄(요청자 id·명령·종류), running이면 ps·로그 증가(Kaggle은 커널 이름·버전), done이면 산출물 시각·끝 표시·Traceback 없음. 기다릴 때는 백그라운드 명령(`until grep -q '<작업 id>.*done\|<작업 id>.*failed' out/orchestration/cpu_queue.md; do sleep 60; done`)을 쓰고, orca 메일 폴링은 하지 않는다.
- **Colab·WSL은 쓰지 않는다**(S1 결정: H16은 Kaggle GPU. Colab은 H12, WSL은 H13). Colab이 필요해지면 S2에 ask (S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록 규칙은 S2 승인 뒤에만).
- Kaggle 주간 GPU 한도에 걸리거나 커널이 큐에서 몇 시간 넘게 시작하지 않으면 S2에 escalation.
- expq 데몬이 멈춘 것 같으면 직접 다시 띄우지 말고 S2에 escalation(확인한 표 줄·ps 출력·로그 끝 첨부).

## 규칙
- PROTOCOL.md를 따른다. 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 파일은 import·복사만 하고 고치지 않는다.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask). 자기가 만든 임시 파일은 지워도 된다.
- 대회 제출, 후보용 커널 push는 하지 않는다(design 9장은 채택일 때 S2가 따로 지시).
- 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다. 보고는 한국어.
- 5GB 넘는 산출물을 받기 전에 `df -h /home`으로 남은 공간을 본다(지금 약 28GB 남음). 어댑터는 라벨·seed당 약 70MB.
- 막히면 `send --type escalation`, 질문은 `ask`. 재현 점검(R1 ~ R8)이 어긋나면 멈추고 S2에 알린다.
- 끝나면 `worker_done`(--outcome succeeded; 기각 방향 결과여도 실험이 끝났으면 succeeded, 학습·평가를 마치지 못하면 failed). 본문: 무엇을 했나 / 핵심 숫자(P0-1·P0-2, C1 ~ C6 입력값) / result.md 경로·커밋.
