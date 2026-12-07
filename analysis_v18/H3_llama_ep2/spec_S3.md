# S3 "v18 실험 H3 (WSL)" 스펙: v18-H3 — Llama-3.1-8B 앞 24층 판독기(v16-H5) 둘째 epoch (이 PC GPU, 조건부)

너는 S3 "v18 실험 H3 (WSL)"이다. 상위는 S2 "실험 설계 v18-H3 (WSL)"(너를 띄운 세션, task task_0fb0610ae253)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로). S2 위는 W팀장(이 PC Orca 코디네이터), 그 위는 서버 S1.

**GPU를 바로 쓰지 않는다.** (1) v16-H5 프로세스(PID 925600)가 끝나고 (2) S2가 전하는 W팀장의 **"v18-H3 시작"** 메시지가 와야 시작한다. "취소"가 오거나 메시지가 없으면 GPU를 쓰지 않는다(기본값: 시작 안 함).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다(너는 하위를 띄우지 않는다). `orca skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1; H46이 쓴 peft·bitsandbytes 등 설치됨). 더 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치하고 버전을 design.md에 적는다.
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU(spec_W_lead.md 자원 규칙): i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하.
- `out/`·`data/`는 git 제외. 산출물은 `out/v18/H3/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다. 서버 파일이 더 필요하면 S2에게 결정 요청(경로 적기)으로 알린다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다. 대회 지문 원문을 로그에 찍지 않는다.
- **사용자 결정**: 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 모두 불허. 유료 자원 안 씀. 동의 필요한(gated) 다운로드 우회 안 함. 백본은 `meta-llama/Llama-3.1-8B` base 공식 원본(rev `d04e592b…`, `/home/linux/jw/models/Llama-3.1-8B`)과 우리 v16-H5 Stage 1 가중치만. `out/orchestration/user_decisions.md`를 먼저 본다.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위(35시간)를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때(이것 말고는 진행 보고를 보내지 않는다):
  1. **H5 PID가 끝났을 때** `send --type status --subject "v18-H3: H5 끝, 시작 메시지 대기"` — H5 로그 끝 줄(`== H5 MAIN GPU DONE ==` 여부), `out/v16/H5/oof.npz` 시각, H5 Stage 1 100% 점(검증 손실·BA), `ntl_lora_v16h5_stage1.pt` md5. 그다음 S2의 "v18-H3 시작"/"취소"를 기다린다(턴을 끝냄).
  2. **GPU를 띄우고 시간 규칙·시작 점검·T1~T7이 로그에 찍혔을 때** `send --type status --subject "v18-H3 시작: ..."` — 시작 시각, git 커밋, `V18H3 BUDGET` 줄(규칙, 예상, Stage 1 예산), 시작 점검 줄(손실·BA vs H5 100% 점), 배치 해시 줄, T1~T7, 시작 가중치 md5.
  3. **곡선 4번째 점(50%)이 찍혔을 때** `send --type status --subject "v18-H3 곡선 50%"` — 점 1~4(스텝, 검증 손실, BA, H5 같은 점, 학습 구간 평균, 멈춤 규칙·기록 줄), R1′ 기록 값, 경과 학습 분, 남은 예상 시간. 학습은 그대로 둔다.
  4. 멈춤(`== V18H3 DIVERGE STOP ==`, `== V18H3 STAGE1 END STOP ==`, 시간 규칙 (b)·(c), 시간 예산 도달, FAIL)이나 결정이 필요할 때: status "결정 요청"(기본값 포함) 또는 escalation.
  5. 판정 입력 재료가 다 나왔을 때 `worker_done`.
- 기다릴 때는 백그라운드 명령을 쓴다(orca 메일 폴링 금지).
  - H5 끝: `while kill -0 925600 2>/dev/null; do sleep 300; done; echo H5_PID_GONE` (**pgrep -f 쓰지 말 것**).
  - 50% 점: `until [ "$(wc -l < out/v18/H3/run_main/ntl_lora_v18h3_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 4 ] || grep -q "== V18H3 FAIL ==\|== V18H3 DIVERGE STOP ==\|== V18H3 STAGE1 END STOP ==\|Traceback" out/v18/H3/v18h3_gpu_main.log; do sleep 600; done`
  - 끝: `until grep -q "== V18H3 MAIN GPU DONE ==\|== V18H3 FAIL ==\|== V18H3 DIVERGE STOP ==\|== V18H3 STAGE1 END STOP ==\|Traceback" out/v18/H3/v18h3_gpu_main.log; do sleep 600; done`. 학습은 34시간쯤 걸린다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v18/H3_llama_ep2/design.md`** — 전부. 2장(바뀌는 것 표), 4장(시간 규칙 35시간), 5장(멈춤·실패 기준), 6장(판정 재료), 8장(순서·산출물·지우기), 9장(smoke 결과). 숫자 기준은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. 위임: `out/orchestration/wsl/inbox/H3v18_llama_ep2.md`.
3. 바탕: `analysis_v16/H5_llama8b_l24/design.md`(H5, 특히 3·5·6·9·10장), `analysis_v17/H1_14b_ep2/design.md`(둘째 epoch 레시피).
4. `out/orchestration/PROTOCOL.md`(expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·삭제 규칙), `out/orchestration/common_v15_S2.md`, `out/orchestration/spec_W_lead.md`(자원 규칙).
5. 코드(이미 커밋됨, smoke 통과): `analysis_v18/H3_llama_ep2/train_v18h3.py`·`run_v18h3_gpu.sh`·`smoke_cpu.py`. 고칠 일이 생기면 S2에 결정 요청 먼저.
6. 평가: **공용 도구 `tools/eval/ntl_eval.py`만**(`tools/eval/README.md`). 이 PC는 게이트 뒤 재현이 서버와 조금 달라 **`--allow-mismatch`**.

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- `out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt`(시작 가중치, H5 Stage 1 끝에 생김), `out/v16/H5/run_main/probe.json`(md5 `ff9673479ce0f1ce21e158755bbd3c8a`), `out/v16/H5/run_main/ntl_lora_v16h5_stage1_val.jsonl`(H5 곡선), `out/v16/H5/oof.npz`(H5 단독). **`out/v16/H5/`·`analysis_v16/H5_llama8b_l24/` 전체 읽기만.** H5 프로세스에 신호를 보내지 않는다.
- 백본 `/home/linux/jw/models/Llama-3.1-8B/`. Qwen3 셋·OLMo-2 백본은 건드리지 않는다.
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b…`), `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`, `out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz`(T3 대조).
- 하지 않을 것: v17-H2(OLMo) 워커·파일 건드리지 않음. `out/orchestration/wsl/inbox_hold/`(H6·H7) 건드리지 않음. 다른 가설 파일·`out/v15/*`·`out/v16/*`·`out/v17/*` 지우지 않음.

## 할 일

### 1단계 — 기다림 (GPU 안 씀)
1. 백그라운드로 `while kill -0 925600 2>/dev/null; do sleep 300; done; echo H5_PID_GONE`를 띄우고 턴을 끝낸다.
2. 깨면 연락 1을 보내고 턴을 끝낸다. S2가 "v18-H3 시작"을 보내면 2단계, "취소"면 GPU를 쓰지 않고 `worker_done`(--outcome succeeded, 본문 "취소: <사유>, GPU 0분")으로 끝낸다.
   - H5가 `== H5 MAIN GPU DONE ==` 없이 끝났으면(FAIL·발산) 연락 1에 그 사실을 적고, 기본값은 "시작 안 함"이다.

### 2단계 — GPU 본 학습 (승인 35시간 안)
- 시작 전 확인: `/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader`가 비었는지, `out/v18/H3/run_main/`이 없거나 비었는지(smoke는 `out/v18/H3/smoke/`), `out/v16/H5/run_main/ntl_lora_v16h5_stage1.pt`가 있고 H5 곡선에 100% 점(스텝 28,869)이 있는지, 저장소가 design·코드 커밋 이후인지(`git pull --ff-only --rebase=false`).
- 시작(저장소 루트): `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H3_llama_ep2/run_v18h3_gpu.sh > /dev/null 2>&1 &`
- 처음 수십 분 안에 로그 `out/v18/H3/v18h3_gpu_main.log`에서 T1·T2·T3(230,950행, 행 대조 True, 묶음 md5 58d29eed…)·T5, `V18H3 BUDGET (a)`(예상 약 33.8h, Stage 1 예산 약 31.66h), `V18H3 시작 가중치 … -> True`(H5 100% 점과 ±0.02), `V18H3 배치 순서 해시 … 다름 True`, T6·T7을 본다. 어긋나면 멈추고(`kill`은 네가 띄운 v18-H3 프로세스에만) S2에 알린다. 맞으면 연락 2.
  - `V18H3 BUDGET (b)`이면 그대로 계속하고(코드가 frac 0.75로 함) S2에 "결정 요청: 시간 규칙 (b)" (기본값 "Stage 1 앞 75%에서 멈추고 Stage 2").
- 끊기면(WSL 재시작 등) 같은 명령으로 이어 한다. 이어 한 시각과 끊긴 시간을 result.md에 남긴다. 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- 50% 점에서 연락 3. 멈춤이면 연락 4(발산 기본값 "멈춘 채로 둠, GPU 더 안 씀, 판정 입력 없음('발산')"; Stage 1 끝 실패면 기본값 "Stage 2 안 함, 기각 제안"; 예산 도달이면 "멈춘 채로 둠, 미결").
- 시작 가중치 md5와 H5 Stage 2 실측(H5 로그의 fold별 분)을 design.md 끝 "실행 기록" 절에 덧붙인다(실행 정보, 커밋 가능).

### 3단계 — 평가·기록
- 끝 표시, Traceback 없음, `out/v18/H3/oof.npz`(키 `oof` (2699, 18) fp32, `test` (3, 18), `y`, `fold`, `ids`, `test_ids`, `labels`; H5 `out/v16/H5/oof.npz`와 키·dtype·`ids`·`y`·`fold`·`labels`가 같음)의 시각·모양·NaN 0을 직접 확인한다.
- 단독 OOF BA(2,699행)·fold별 BA·Stage-1만 fold 0 BA·Stage 1 끝 검증 손실·곡선 8점을 **H5**(단독 OOF, fold별, 곡선 같은 점, 100% 점)와 **H3m 0.6164**와 나란히. 1순위가 H5와 다른 비율(로그 줄).
- 참고 평가(GPU 학습이 끝난 뒤, 1코어): `PY=/home/linux/jw/venv-ntl/bin/python; OMP_NUM_THREADS=1 $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand V18H3=out/v18/H3/oof.npz:oof --mode replace --slot lora > analysis_v18/H3_llama_ep2/logs/v18h3_eval_replace.log 2>&1`, 같은 명령을 `--cand H5=out/v16/H5/oof.npz:oof`로 → `logs/h5_eval_replace_ref.log`(H5 S2 로그가 있으면 그것을 인용해도 됨). SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문을 둘 나란히.
- 제안(design 6장): Stage 1 끝 실패·발산이면 기각 제안; 아니면 단독 ≥ H5 단독이면 "커널에서 H5 대신 넣을 후보", 미만이면 "커널에 넣지 않음". 앙상블 판정은 서버 S1.
- `analysis_v18/H3_llama_ep2/logs/`에 `v18h3_gpu_main.log` 복사본.
- `analysis_v18/H3_llama_ep2/result.md`: 핵심 숫자 표, 곡선 8점(대 H5), 멈춤 규칙·기록 줄, R1′ 값, 시작 점검, Stage 1 끝 점검, T1~T8, 시간(GPU 사용 분: Stage 1, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리, 산출물 목록·크기·md5(design 8장 "서버로 가져갈 것"), `budget_ladder.md` 한 줄(design 6장 틀), 외부 가중치 줄 "meta-llama/Llama-3.1-8B base 공식 원본(rev d04e592b) + 우리 v16-H5 Stage 1 가중치만", "삭제함" 줄.
- **삭제(판정 입력 재료가 나온 뒤, 승인 없이, 이 가설이 만든 것만)**: `out/v18/H3/run_main/ntl_lora_v18h3_stage1_ckpt.pt`, `out/v18/H3/smoke/`. 읽는 작업이 없는지(`fuser`/`ps`) 먼저 본다. 경로·크기를 result.md "삭제함" 줄에. **발산 멈춤·미결이면 체크포인트를 남긴다.** H5 산출물·백본·다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md`에 "실험 18-H3" 절(존댓말, 짧은 문장, 표). `budget_ladder.md`는 고치지 않는다(S1 몫).
- 로그·result.md·EXPERIMENTS.md·design.md 실행 기록을 자기 파일만 커밋·푸시. 결과 커밋은 design 커밋 뒤다.
- S2에 `worker_done`(--outcome succeeded; 멈춤이면 그 사실을 첫 줄에). 본문 순서: 제안 → 단독 OOF(H5 단독·H3m 0.6164와 나란히) → Stage 1 끝 검증 손실(H5 대비) → 참고 Δ 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ; H5 값과 나란히) → "판정 입력" 줄 원문 → 곡선 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5(fold OOF 조각 npz, fold 어댑터 5개, stage1.pt, 곡선, oof.npz, 로그·json) → GPU 사용 분 → budget_ladder 한 줄 → 외부 가중치 줄.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)·하위 워커는 쓰지 않는다.
