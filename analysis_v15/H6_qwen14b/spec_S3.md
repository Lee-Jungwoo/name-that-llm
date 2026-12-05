# S3 "v15 실험 H6 (WSL)" 스펙: v15-H6 — Qwen3-14B-Base 앞 18층 attention LoRA(L18A), P0 예산 A → 통과면 풀 전체 Stage 1 + 5 fold (이 PC GPU)

너는 S3 "v15 실험 H6 (WSL)"이다. 상위는 S2 "실험 설계 v15-H6 (WSL)"(너를 띄운 세션)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).
**이름 주의**: 이 PC에는 옛 v14-H6(`analysis_v14/...`, Gemma, 기각)·v12-H6(8B 예산 A) 기록도 있다. 이번 것은 **v15-H6**이다. 코드·문서 `analysis_v15/H6_qwen14b/`, 산출물 `out/v15/H6/`, 문서 `EXPERIMENTS.md` "실험 15-H6".

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다. `orca skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1; H46이 쓴 peft·bitsandbytes 등 설치됨). 더 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치하고 버전을 design.md에 적는다(S2에 알림).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU(spec_W_lead.md 자원 규칙): i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하.
- `out/`·`data/`는 git 제외. 산출물은 `out/v15/H6/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다. 서버 파일이 더 필요하면 S2에 결정 요청(경로 적기)으로 알린다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit ...`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.
- **사용자 결정**: 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 모두 불허다. 유료 자원도 쓰지 않는다. 원 사전학습 `Qwen/Qwen3-14B-Base`(`/home/linux/jw/models/Qwen3-14B-Base`, revision `0b0bd373…`)만 쓴다.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때는 다섯뿐이다:
  1. **P0 시작 확인**(처음 몇 분~수십 분, 아래 점검이 끝났을 때) `send --type status --subject "H6 P0 시작: ..."` — 고른 탐침 후보, s/스텝, GPU 최대 메모리, RAM 최대(`free -g`와 로그의 RSS), 예상 Stage 1 시간, git 커밋.
  2. **P0 끝**(판정 입력이 나왔을 때) `send --type status --subject "H6 P0 끝: <통과|기각 제안|미결>"` — `logs/h6_p0_decision.log`의 "P0 판정 입력" 줄 원문, 곡선 8점, 참고 평가 값, P0 GPU 분, result.md P0 절 커밋 해시. **통과면 이 메시지를 보낸 뒤 S2 답을 기다리지 않고 바로 본 학습을 시작한다.** 통과가 아니면 이것 대신 `worker_done`을 보낸다(아래).
  3. **본 학습 시작 확인** `send --type status --subject "H6 본 학습 시작: ..."` — 고른 탐침 후보, s/스텝, 탐침 예상 합계와 × r 예상 합계, r 값과 셈, stage1_frac, Stage 1 시간 예산, git 커밋.
  4. **본 학습 Stage 1 검증 다섯째 점(62.5%)이 찍혔을 때** `send --type status --subject "H6 중간 점검 5점"` — 곡선 5점(검증 손실·BA), 경과 학습 분, 남은 예상 시간. (S2가 outbox 진행 보고를 쓴다.)
  5. 멈춤 규칙에 걸렸거나 결정이 필요할 때(status "결정 요청" 또는 escalation).
  그리고 판정 입력이 나오면 `worker_done`(--outcome succeeded. 기각·미결이어도 실험이 끝났으면 succeeded).
- 기다릴 때는 백그라운드 명령을 쓴다. 예: `until grep -q "== H6 P0 GPU DONE ==\|== H6 FAIL ==\|Traceback" out/v15/H6/h6_gpu_p0.log; do sleep 120; done`, 본 학습 다섯째 점은 `until [ "$(wc -l < out/v15/H6/run_main/ntl_lora_v15h6_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 5 ] || grep -q "== H6 FAIL ==\|Traceback" out/v15/H6/h6_gpu_main.log; do sleep 300; done`. orca 메일 폴링은 하지 않는다. 본 학습은 하루 반 이상 걸린다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v15/H6_qwen14b/design.md`** — 특히 3장(자원·시간), 4장(P0), **5장(P0 판정)**, 6장(본 학습·멈춤·r 정의), **7장(본 판정, 평가 명령 E1~E4)**, 8장(삭제·산출물·보고). 판정 기준(5·7장)은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. 앞 실험(틀): `analysis_v15/H3_qwen8b_l24/design.md` 6·7·10·11장, `analysis_v15/H3_qwen8b_l24/result.md`(H3m 본 학습 절), `analysis_v15/H3_qwen8b_l24/spec_S3_H3m.md`(이번 일과 거의 같은 순서), `analysis_v15/H4_newrows/design.md` 5장(E1~E4 평가 틀).
3. `out/orchestration/PROTOCOL.md`(저장소·보고·승인 규칙. expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·P0·삭제 규칙), `out/orchestration/common_v15_S2.md`.
4. 코드(S2가 씀, CPU smoke 80개 통과 `logs/smoke_cpu_h6.log`): `analysis_v15/H6_qwen14b/train_h6.py`, `run_h6_gpu.sh`, `p0_decision_h6.py`, `smoke_cpu_h6.py`. 고칠 일이 생기면 고치고 smoke를 다시 돌려 `### H6 SMOKE 통과`를 확인한 뒤 커밋한다(1GB 아래·CPU로만). 판정 기준을 바꾸는 고침은 하지 않는다.
5. 평가: **공용 도구 `tools/eval/ntl_eval.py`만** 쓴다(`tools/eval/README.md`). 이 PC는 재현 점검 게이트 뒤가 0.6431(서버 0.6420)이라 **`--allow-mismatch`** 를 붙인다. 짝 비교는 `analysis_v15/R6_8b_seed3/pair2.py`(읽기만, 고치지 않음).

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- 백본 `/home/linux/jw/models/Qwen3-14B-Base/` (HF 공식, revision `0b0bd3732e2c374d483664439ea334928b65f304`). 다시 받지 말고 지우거나 고치지 않는다. `Qwen3-8B-Base`, `Qwen3-4B-Base`도 남긴다.
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`, `out/v15/H6/s2_feas.json`(S2), `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz`(T3 대조), `out/v15/H3/oof.npz`(E2 대조).
- **`out/v15/H3/`, `out/v15/H4/`는 읽기만 한다.** 다른 가설 파일도 읽기만.

## 할 일

### 1단계 (GPU P0)
- GPU가 비었는지 `/usr/lib/wsl/lib/nvidia-smi`로 보고, `out/v15/H6/run_p0/`이 없거나 비었는지 본다(있으면 지우지 말고 S2에 알림). `free -g`를 본다.
- 시작: 저장소 루트에서 `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H6_qwen14b/run_h6_gpu.sh p0 > /dev/null 2>&1 &`. 로그 `out/v15/H6/h6_gpu_p0.log`.
- 처음 몇 분~수십 분 안에 로그에서 확인한다: T1, **T2(hidden 5120, 원래 층 40, 남긴 층 18, Linear4bit 126, LoRA 72, 학습 파라미터 10,154,002, 누락 키 0, 남는 키 243)**, **T3(44,984행, v12-H6 K1 표본 md5 같음 True)**, T5(echo: train 잘린 지문 0, 첫 토큰 151643, 두 번째 사본만), T6, T7, 탐침 선택(설계 2.2절 규칙), 예상 Stage 1 시간. 몸통 읽는 동안 RAM(`free -g`, 로그 끝 RSS)을 한 번 본다. 어긋나면 멈추고 S2에 알린다.
- 멈춤(설계 4.1-4): 탐침 예상 Stage 1 > 9.0시간이면 코드가 Stage 1을 시작하지 않는다 → S2에 status "결정 요청"(기본값 "기각 제안(P0가 12시간 승인에 안 들어감)"). 모든 후보 OOM·> 10.0GiB면 → "결정 요청"(기본값 "기각 제안(12GB에 안 들어감)"). Stage 1 예산 10.5시간에 닿으면 코드가 체크포인트만 남기고 멈춘다 → S2에 알림.
- S2에 "H6 P0 시작" status(연락 1).
- 끝나면(`== H6 P0 GPU DONE ==`, Traceback 없음) 산출물 시각·모양을 확인하고:
  - `$PY -I analysis_v15/H6_qwen14b/p0_decision_h6.py > analysis_v15/H6_qwen14b/logs/h6_p0_decision.log` (판정 입력)
  - 참고: `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H6p0=out/v15/H6/h6_p0_L42.npz:oof --mode replace --slot lora > analysis_v15/H6_qwen14b/logs/h6_p0_eval_s42.log`
  - `logs/h6_gpu_p0.log`에 GPU 로그 복사본.
  - `analysis_v15/H6_qwen14b/result.md`에 "P0" 절: 판정 입력 줄 원문, 5장 규칙 표(값·결과), 곡선 8점(검증 손실·BA)과 오름폭, Stage-1만 fold 0(8B 같은 예산 0.5259와 나란히), 참고 평가 표(fold 0 SK Δ·고침·망침·f, 같은 예산 8B fold 0 −0.0241과 나란히), T1~T8 표, 탐침 표, 시간(GPU 사용 분), RAM·GPU 최대, 산출물 md5, `budget_ladder.md` 예산 A 한 줄(설계 5장 틀). 커밋·푸시(결과 커밋은 design 커밋 뒤).
  - S2에 "H6 P0 끝" status(연락 2).
  - **통과**(BA ≥ 0.5630): 바로 2단계. **기각 제안·미결**: P0 체크포인트를 남기고(미결이면 반드시) 3단계의 기록만 하고 `worker_done`(본문: P0 판정 입력 줄 → 숫자 → 커밋 해시 → 산출물 md5 → GPU 분 → budget_ladder 한 줄). 기각 제안이면 판정 입력 뒤 삭제 규칙(8장)대로 `run_p0/*_ckpt*.pt`와 smoke를 지우고 "삭제함" 줄을 적는다. 미결이면 지우지 않는다.

### 2단계 (GPU 본 학습, P0 통과일 때만)
- **r 셈(설계 6.1-4(a))**: r_P0 = P0 Stage 1 실측 s/스텝(`h6_gpu_p0.json` run.stage1.s_per_step, 검증 시간 뺌) ÷ P0 탐침이 고른 후보의 s/스텝(`run_p0/probe.json`). **r = max(r_P0, 1.166)**. 셈을 result.md와 연락 3에 적는다.
- `out/v15/H6/run_main/`이 없거나 비었는지 본다. 시작: `PY=/home/linux/jw/venv-ntl/bin/python NTL_CFG='{"h3_speed_ratio": <r>}' nohup bash analysis_v15/H6_qwen14b/run_h6_gpu.sh main > /dev/null 2>&1 &`. 로그 `out/v15/H6/h6_gpu_main.log`.
- 확인: T1·T2·T3(풀 전체 230,950행, 18라벨)·T5·T6·T7, 탐침 선택, 예상 합계 × r, Stage 1 시간 예산.
- **45시간 점검**: 탐침 예상 합계 × r > 45시간이면 코드가 탐침에서 멈춘다(`[probe] 멈춤 ... 6.1-4(a)`). 그때 `run_main/`에 이번 실행이 만든 파일(probe.json, gpu json 등)을 이름을 바꿔 남기거나(이 실행이 만든 것만) 정리하고, **`NTL_CFG='{"stage1_frac": 0.6, "h3_speed_ratio": <r>}'`로 바로 다시 시작**한 뒤 S2에 status "결정 요청: Stage 1 앞 60%"(첫 줄 기본값 "Stage 1을 풀 전체 앞 60%에서 멈추고 그 체크포인트로 Stage 2", 숫자 포함)를 보낸다.
- S2에 "H6 본 학습 시작" status(연락 3).
- 끊기면(WSL 재시작 등) 같은 명령(같은 NTL_CFG)으로 이어 한다. 이어 한 시각과 끊긴 시간을 로그·result.md에 남긴다. 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- GPU 승인 범위: 본 학습 **45시간 안**(끊긴 시간 제외). 넘을 것 같으면 체크포인트를 남기고 멈춰 S2에 알린다(6.1-4(b)는 코드가 함).
- 다섯째 검증 점이 찍히면 S2에 "H6 중간 점검 5점" status(연락 4). 그 뒤에도 학습은 그대로 둔다.

### 3단계 (평가·기록)
- 끝 표시 `== H6 MAIN GPU DONE ==`, Traceback 없음, `out/v15/H6/oof.npz`(키 `oof` (2699, 18), `test`, `y`, `fold`, `ids`, `test_ids`, `labels`)의 시각·모양·NaN 0을 직접 확인한다.
- 설계 7장 E1~E4를 그대로 돌린다(`PY=/home/linux/jw/venv-ntl/bin/python`, `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch ...`, `mkdir -p out/v15/H6/eval`, 로그 `analysis_v15/H6_qwen14b/logs/`). E2 값이 H3m +0.0052와 같은지 확인한다. "판정 입력" 줄은 도구 출력 그대로.
- 판정 제안은 설계 7.1 그대로: 채택 후보 / 묶음 후보(잡음 안) / 기각, 1 SD 표기. 7.2의 함께 보고 1~6.
- `logs/`에 `h6_gpu_main.log` 복사본을 둔다.
- `analysis_v15/H6_qwen14b/result.md`에 "본 학습" 절을 더한다(P0 절은 지우지 않음): 판정 입력 줄 원문, 핵심 숫자 표(SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, OOF 차이 SD와 1 SD 표기, 게이트 뒤·블렌드 Δ, Δ>0 fold 수, 작은 묶음 경로 Δ), E3 짝 차이, E4 nested, 단독 OOF·fold별 BA를 H3m 0.6164와 나란히, Stage 1 곡선 8점, 탐침 표, r 셈, 시간(GPU 사용 분: 탐침, Stage 1, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리(GPU·RAM), 산출물 목록·크기·md5, 서버로 가져갈 경로, `budget_ladder.md` 예산 B 한 줄, 외부 가중치 줄("Qwen/Qwen3-14B-Base 공식 원본만"), "삭제함" 줄.
- **삭제(판정 입력이 나온 뒤, 승인 없이, 설계 8장)**: 이 가설이 만든 이어 하기 체크포인트 `out/v15/H6/run_p0/*_ckpt*.pt`, `out/v15/H6/run_main/*_ckpt*.pt`, smoke 산출물 `out/v15/H6/smoke/`만. 읽는 작업이 없는지 먼저 본다(`fuser`/`ps`). 지운 경로·크기를 result.md "삭제함" 줄에. 최종 가중치(Stage 1, fold)·OOF·로짓·로그·곡선·`eval/`은 남긴다. **`out/v15/H3/`, `out/v15/H4/`, 백본 세 개, 다른 가설 파일은 건드리지 않는다.**
- `EXPERIMENTS.md`에 "실험 15-H6" 절(존댓말, 짧은 문장, 표)을 더한다. `budget_ladder.md`·`hypotheses_v15.md`는 고치지 않는다(S1 몫).
- 코드·로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시한다. 결과 커밋은 design 커밋 뒤다.
- S2에 `worker_done`(--outcome succeeded). 본문: 판정 제안 → 핵심 숫자 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ, H6 − H3m 짝 차이, 단독 OOF) → 결과 커밋 해시 → "판정 입력" 줄 원문 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분(P0, 본 학습) → budget_ladder 한 줄(예산 A·B).

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 이 PC 앞 결과: H3m(8B L18A 풀 전체) 교체 SK +0.0052, 단독 OOF 0.6164 → 묶음 후보. H3m2(두 시드 평균) +0.0045 → 묶음 후보. H4(새 행 이어 학습) −0.0107 → 기각(lr을 다시 올리자 Stage 1을 잊음). 교훈: 단독 지표가 올라도 블렌드 뒤 이득은 작다. 고침·망침을 꼭 같이 본다. 판정은 블렌드·게이트·SK 뒤 Δ로만 한다.
