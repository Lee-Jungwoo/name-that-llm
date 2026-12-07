# S3 "v18 실험 H4 (WSL)" 스펙: v18-H4 (나) — Qwen3-14B-Base 앞 27층 nf4 판독기, Stage 1 풀만 다른 데이터(풀 D 137,473행) + 5 fold (이 PC GPU)

너는 S3 "v18 실험 H4 (WSL)"이다. 상위는 S2 "실험 설계 v18-H4 (WSL)"(너를 띄운 세션, dispatch ctx_05ea10a59723)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

**GPU 시작 조건: S2가 전하는 "v18-H4 시작" 메시지를 받기 전에는 GPU를 쓰지 않는다.** 지금 GPU는 v16-H5(PID 925600, 끝 12-08 06:45 무렵)가 쓰고, 그 뒤 (가) 진단 또는 v18-H3이 먼저 쓸 수 있다(W팀장 결정). 메시지를 기다리는 동안 orca 메일을 폴링하지 않는다. 1단계를 마치고 턴을 끝내면 Orca가 메시지로 깨운다.

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). 너는 하위를 띄우지 않는다. `orca skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2, accelerate 1.16.0, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1). 새 패키지가 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치하고 버전을 design.md 끝 "실행 기록"에 적는다(S2에 알림).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU(spec_W_lead.md 자원 규칙): i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, **GPU 학습 중에는 6GiB 넘는 CPU 작업 금지**, 스레드 20개 이하(`OMP_NUM_THREADS` 등).
- `out/`·`data/`는 git 제외. 산출물은 `out/v18/H4/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다. 서버 파일이 더 필요하면 S2에 결정 요청(경로 적기).
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다. 대회 지문 원문을 로그에 찍지 않는다.
- **사용자 결정**(`out/orchestration/user_decisions.md`를 먼저 본다): 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 모두 불허. 유료 자원 없음. 게이트 우회 없음. 공개 **텍스트** 데이터셋은 허용. 백본은 `Qwen/Qwen3-14B-Base` 공식 원본(rev `0b0bd373…`, `/home/linux/jw/models/Qwen3-14B-Base`, S2가 sha256 8개 대조함)만.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다. AskUserQuestion도 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위(48시간)를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때(이것 말고는 진행 보고를 보내지 않는다):
  1. **GPU를 띄우고 탐침·시간 추정이 로그에 찍혔을 때** `send --type status --subject "H4v18 시작: ..."` — 시작 시각, 구조(L27 또는 25층 분기), 탐침 표(후보별 최대 GiB·s/스텝), 고른 후보, 예상 합계(탐침 그대로와 × r 1.166), stage1_frac과 규칙 (a)/(b), Stage 1 시간 예산, T1~T7 결과, git 커밋. (S2가 W팀장에게 status를 보내고 W팀장이 started 파일을 쓴다.) `H4v18 BUDGET <frac>` 줄이 찍혔으면 제목에 적는다.
  2. **Stage 1 곡선 4번째 점(50%)과 5번째 점(62.5%)이 찍혔을 때** 각각 `send --type status --subject "H4v18 곡선 50%"`/`"H4v18 곡선 62.5%"` — 그때까지 곡선 점(스텝, 검증 손실, BA, 학습 EMA 구간 평균, H11 같은 점 값), 멈춤 규칙 결과, 경과 학습 분, 남은 예상 시간(48시간 안인지). 학습은 그대로 둔다. (S2가 `H4v18_curve_*`를 쓴다.)
  3. 멈춤(`== H4v18 DIVERGE STOP ==`, `== H4v18 CURVE STOP ==`, 48시간 규칙 (c), 시간 예산 도달, FAIL)이나 결정이 필요할 때: status "결정 요청"(기본값 포함) 또는 escalation. 멈춤이면 GPU를 더 쓰지 않는다(기본값 "멈춘 채로 둠").
  4. Stage 2 fold 0이 끝났을 때: status "H4v18 fold 0" — fold 0 BA와 문턱 0.6252(기록만, 판단은 S1). 학습은 계속.
  5. 판정 입력 재료가 다 나왔을 때 `worker_done`.
- 기다릴 때는 `run_in_background` 백그라운드 명령을 쓴다(orca 메일 폴링 금지). 예: `until [ "$(wc -l < out/v18/H4/run_main/ntl_lora_v18h4_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 4 ] || grep -q "== H4v18 FAIL ==\|== H4v18 DIVERGE STOP ==\|== H4v18 CURVE STOP ==\|Traceback" out/v18/H4/h4v18_gpu_main.log; do sleep 600; done`. 끝: `until grep -q "== H4v18 MAIN GPU DONE ==\|== H4v18 FAIL ==\|== H4v18 DIVERGE STOP ==\|== H4v18 CURVE STOP ==\|Traceback" out/v18/H4/h4v18_gpu_main.log; do sleep 600; done`. 25층 분기면 작업 폴더가 `out/v18/H4/run_main_l25`다. 학습은 하루 반쯤 걸린다(추정 37시간).

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v18/H4_14b_data/design.md`** — 전부. 특히 3장(풀 D), 4장(바뀌는 것 표, 25층 분기), 5장(순서), 6장(48시간 규칙), 7장(멈춤), 8장(산출물), 9장(판정 재료), 11장(지우기). 숫자 기준은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. 위임: `out/orchestration/wsl/inbox/H4v18_pc_plan.md`의 (나).
3. 앞 결과: `analysis_v15/H11_14b_lr1e4_50/design.md`·`result.md`(H11 곡선·fold별 BA), `analysis_v15/H6_14b_pc/design.md`(이 PC 14B nf4 탐침·실측), `analysis_v16/H5_llama8b_l24/design.md`(이 PC 풀 전체·5 fold 판; 코드 바탕).
4. `out/orchestration/PROTOCOL.md`(저장소·보고·승인 규칙. expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·삭제 규칙), `out/orchestration/spec_W_lead.md`(자원 규칙).
5. 코드(S2가 만들고 CPU smoke 통과, **고치지 않는다**; 고쳐야 하면 S2에 결정 요청): `analysis_v18/H4_14b_data/train_h4v18.py`, `run_h4v18_gpu.sh`, `smoke_cpu_h4v18.py`, smoke 로그 `logs/smoke_cpu.log`(끝 `### H4v18 SMOKE 통과`).
6. 평가: **공용 도구 `tools/eval/ntl_eval.py`만**(`tools/eval/README.md`). 이 PC는 게이트 뒤 재현이 서버와 달라 **`--allow-mismatch`**.

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- 백본 `/home/linux/jw/models/Qwen3-14B-Base/`. 다른 백본(Qwen3 4B·8B, Llama-3.1-8B, OLMo-2)은 건드리지 않는다.
- 풀 D `out/v18/H4/h4v18_stage1_pool.parquet`(md5 `a489cd3999c571696dd9f0e0e7344757`, 137,473행, 묶음 md5 `16128deebd481d00200e990b8861ff0d`; 코드 T3가 대조), `data/name-that-llm/train.csv`·`test.csv`, `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`.
- **건드리지 않음**: v16-H5 프로세스·`out/v16/H5/`·`analysis_v16/`, v18-H3, v17-H2, (가) `analysis_v18/H4a_h5_s2diag/`·`out/v18/H4a/`, `out/v15/*`(읽기만), `out/orchestration/wsl/inbox_hold/`(H7 다시 시작 안 함), `data/` 아래 파일.

## 할 일

### 1단계 (CPU, 지금) — 확인만
1. design.md·spec을 읽고, smoke 로그 끝이 `### H4v18 SMOKE 통과`이고 design 커밋(S2가 알려 줌)이 origin/main에 있는지 본다.
2. `out/v18/H4/run_main/`이 없거나 비었는지, 풀 D 파일 md5가 위 값인지 본다(`md5sum`, 가벼움).
3. 턴을 끝내고 S2의 "v18-H4 시작" 메시지를 기다린다(폴링하지 않음).

### 2단계 (GPU 본 학습, "v18-H4 시작" 메시지 뒤, 승인 48시간 안)
- GPU가 비었는지(`/usr/lib/wsl/lib/nvidia-smi`, 다른 학습 프로세스 없음) 본다. 다른 GPU 작업이 돌고 있으면 시작하지 않고 S2에 결정 요청(기본값 "끝날 때까지 기다림").
- 시작: 저장소 루트에서 `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4_14b_data/run_h4v18_gpu.sh > /dev/null 2>&1 &`.
- 처음 수십 분 안에 로그 `out/v18/H4/h4v18_gpu_main.log`에서 T1(fold·ids·y), T2(Qwen3Model, 남긴 층 27, Linear4bit 189, LoRA 108, 학습 파라미터 14,974,994, 남는 키 144), T3(풀 D 137,473행, 묶음 md5 같음, train·test 0), T5, T6, T7, 탐침 선택, 예상 합계, frac, Stage 1 시간 예산을 확인한다. 어긋나면 멈추고 S2에 알린다. 맞으면 연락 1.
- `== H4v18 LAYER25 ==`가 찍히면 스크립트가 같은 실행 안에서 25층(`run_main_l25`, T2 LoRA 100·학습 파라미터 13,926,418·남는 키 166)으로 다시 시작한다. 그대로 두고 연락 1에 "25층(분기)"를 적는다.
- `H4v18 BUDGET <frac>`가 찍히면(48시간 규칙 (b)) 그대로 계속하고 연락 1 제목에 적는다(S2가 `H4v18_need_*`를 씀).
- 끊기면(WSL 재시작 등) 같은 명령으로 이어 한다. 이어 한 시각과 끊긴 시간을 로그·result.md에 남긴다. 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- 50%·62.5% 곡선 점에서 연락 2. Stage 2 fold 0 끝에 연락 4. 멈춤이면 연락 3.

### 3단계 (평가·기록)
- 끝 표시, Traceback 없음, `out/v18/H4/oof.npz`(키 `oof` (2699, 18) fp32, `test` (3, 18), `y`, `fold`, `ids`, `test_ids`, `labels`; H3m `out/v15/H3/oof.npz`와 키·dtype·`ids`·`y`·`fold`·`labels`가 같음)의 시각·모양·NaN 0을 직접 확인한다.
- 단독 OOF BA(2,699행)·fold별 BA·Stage-1만 fold 0 BA·곡선 8점을 **H11**(단독 OOF 0.6376, fold별 0.6352/0.6407/0.6370/0.6416/0.6333, Stage-1만 0.5741, 곡선 BA 0.3593/0.3352/0.4833/0.5019/0.5407/0.5593/0.5796/0.5741), H3m(0.6164), H5(`analysis_v16/H5_llama8b_l24/result.md`의 단독 OOF)와 나란히.
- 참고 평가(GPU 학습이 끝난 뒤, 1코어): `PY=/home/linux/jw/venv-ntl/bin/python; OMP_NUM_THREADS=1 $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H4v18=out/v18/H4/oof.npz:oof --mode replace --slot lora > analysis_v18/H4_14b_data/logs/h4v18_eval_replace.log 2>&1`. SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문. H11 같은 자리(교체 +0.0163, 고침 181 / 망침 137, f 0.1178)와 나란히.
- 단독 1순위가 H3m s42(`out/v15/H3/oof.npz`)·H5(`out/v16/H5/oof.npz`, 읽기만)와 다른 비율(짧은 계산, 기록만). H11 OOF는 이 PC에 없다(S1이 셈).
- **단독 OOF가 낮아도 기각 제안을 하지 않는다**(판정은 서버 S1의 앙상블).
- `analysis_v18/H4_14b_data/logs/`에 `h4v18_gpu_main.log` 복사본.
- `analysis_v18/H4_14b_data/result.md`: 핵심 숫자 표, 곡선 8점(대 H11), 멈춤 규칙 결과, T1~T8, 탐침 표, 시간(GPU 사용 분: 탐침, Stage 1, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리, 산출물 목록·크기·md5(design 8장: oof.npz, fold 어댑터 5개, stage1.pt, 곡선 jsonl, 로그, `ntl_lora_v18h4_stage1_rows.npz`, 풀 D parquet), `budget_ladder.md` 한 줄(design 9장 틀), 외부 가중치 줄 "Qwen/Qwen3-14B-Base 공식 원본(rev 0b0bd373)만", 데이터 줄(design 3.2절 출처·라이선스), "삭제함" 줄.
- **삭제(판정 입력 재료가 나온 뒤, 승인 없이, 이 가설이 만든 것만)**: `out/v18/H4/run_main/ntl_lora_v18h4_stage1_ckpt.pt`(25층이면 `run_main_l25/` 같은 파일), `out/v18/H4/smoke/`. 읽는 작업이 없는지(`fuser`/`ps`) 먼저 본다. 경로·크기를 result.md "삭제함" 줄에. **멈춤·미결이면 체크포인트를 남긴다.** 최종 가중치·OOF·로짓·로그·곡선·풀 D, 백본, `out/v15/*`, 다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md`의 "실험 18-H4" 절(S2가 설계 단계로 만들어 둠)에 결과를 채운다(존댓말, 짧은 문장, 표). `budget_ladder.md`는 고치지 않는다(S1 몫).
- 로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시. 결과 커밋은 design 커밋 뒤다.
- S2에 `worker_done`(--outcome succeeded; 멈춤이면 그 사실을 첫 줄에). 본문: 단독 OOF(대 H11 0.6376·H3m 0.6164·H5) → fold 0 대 0.6252 → 곡선 → 참고 Δ 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ) → "판정 입력" 줄 원문 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → budget_ladder 한 줄.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)·하위 워커는 쓰지 않는다.
