# S3 "v11 실험 H4" 스펙: DeBERTa Stage 1을 한 epoch 더 (v10 Stage 1 가중치에서 이어서)

너는 S3 "v11 실험 H4" 세션이다. 상위는 S2 "실험 설계 H4"(dispatch **ctx_9c7d2fbdd88d**)다. 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`으로 S2에게 보고한다. 하위 에이전트(Agent 도구)는 쓰지 않는다. 저장소: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃).

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다(승인, 저장소 규칙, 보고 규칙, S4 요청 형식, 'expq 요청', 'S4 메시지 유실 대비', **'S3의 큐 반영 확인'**).
2. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계: `analysis_v11/H4_deb_stage1_ep2/design.md`.** 이 설계대로 구현한다. 판정 기준(4장)은 S2가 정했고 바꾸지 않는다. 설계와 다르게 해야 할 이유가 생기면 구현 전에 S2에게 `ask`한다.
4. v10 자료: `analysis_v10/make_v10.py`(v9 노트북 → v10 노트북 변환. DeBERTa 셀 21·22번), `name_that_llm_v10.ipynb`, `analysis_v10/colab/`(`make_deb_run.py`, `bootstrap.sh`, `up.sh`, `vm_setup.py`, `vm_launch.py`, `vm_daemon.py`, `fetcher.sh`), `analysis_v10/eval_v10.py`, `analysis_v10/logs/eval_v10.log`, EXPERIMENTS.md 실험 10(실행 절차와 주의점), `tools/exp_queue/README.md`.

## 할 일 (1단계: 학습과 평가)

1. **노트북.** `analysis_v11/H4_deb_stage1_ep2/make_v11_H4.py`로 `name_that_llm_v10.ipynb` → `name_that_llm_v11_H4.ipynb`를 만든다(`make_v10.py`처럼 `sub()`로 정확히 바꾸고 assert). 바꾸는 것(설계 3.1·3.3절):
   - 파일 이름 접두어 `ntl_deb_v10_` → `ntl_deb_v11h4_`(곡선 `deb_curve_v11h4.csv`). 접두어는 설정으로 바꿀 수 있게 해서 C0(`ntl_deb_v11c0_`)에도 쓴다.
   - Stage 1b: `deb_stage1_init`(시작 가중치 파일 이름, `find_optional` 또는 WORK_DIR에서 찾음, `load_deb`로 불러옴), `deb_stage1_lr=1e-5`, `deb_stage1_warmup=0.05`(Stage 1 전용; Stage 2는 `deb_warmup=0.1` 그대로), 배치 순서 seed `CFG["seed"] + deb_stage1_seed_offset`(=1), 새 AdamW·GradScaler. 저장 cfg에 `deb_stage1_init`, `deb_stage1_epochs_total=2`.
   - 이미 `ntl_deb_v11h4_stage1.pt`가 있으면 Stage 1b를 건너뛰고, 체크포인트가 있으면 이어 하는 v10 동작은 그대로 둔다. 체크포인트의 `n_rows`/`n_steps` 확인도 그대로.
   - C0용 설정: Stage 1b 끔(v10 Stage 1 가중치를 그대로 Stage 1 결과로 씀), 접두어 `ntl_deb_v11c0_`, 전체 학습 모델 건너뜀(fold OOF만).
   - 나머지 셀(n-gram, LoRA, 블렌드, 게이트)은 건드리지 않는다. 머리말·4-2장 설명에 H4 변경을 짧게 적는다(존댓말).
2. **Colab 도구.** `analysis_v10/colab/`을 `analysis_v11/H4_deb_stage1_ep2/colab/`에 복사해 고친다: 서버 저장 위치 `out/v11/H4/`(C0는 `out/v11/H4/c0/` 또는 같은 폴더에 c0 접두어), 세션 이름 `ntl-v11h4`, `vm_daemon.py`의 NAMES와 `fetcher.sh`의 받을 파일 이름, `bootstrap.sh`의 이어 하기 대상(`out/v11/H4/`의 v11h4 파일) + **시작 가중치 업로드**(`out/v10/ntl_deb_v10_stage1.pt`, md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, `up_big`으로). `out/v10/`의 파일은 **읽기만** 한다(지우거나 덮어쓰지 않는다. v10 `fetcher.sh`를 그대로 돌리면 `out/v10`에 쓰므로 반드시 고친 사본을 쓴다).
   - 실행 사본: `make_deb_run.py <노트북> <실행 사본> '<추가 JSON>'`. H4 본 실행과 C0 실행 사본 두 개.
   - 실행 순서: H4(Stage 1b → Stage 2 fold 5개 → 전체) → 끝나고 남은 VM 수명 ≥ 1시간이면 C0(fold 5개). `NTL_STOP_AT` = VM 시작 + 7.3시간.
3. **실행 요청 (Colab = S4).** S4 dispatch id **`ctx_ea59e09f0ee3`**. `ORCA orchestration send --to dispatch:ctx_ea59e09f0ee3 --type dispatch --subject ... --body-file <파일>`. 본문은 PROTOCOL "S4 실행 요청 형식"(종류: colab)을 따르고 **요청자 줄에 네 dispatch id**를 넣는다. 정확한 실행 절차(어떤 스크립트를 어떤 환경 변수로, 세션 이름, 받을 파일과 위치, 완료·실패 판정 문자열)를 적는다. **`out/orchestration/requests.md`에도 한 줄 적는다.** 반영 확인은 PROTOCOL 'S3의 큐 반영 확인 (S4)'대로(15분 안에 `queue.md`에 요청 줄, 30분 안에 알림 없으면 한 번 재전송 + requests.md에 "재전송").
   - 모르는 Colab 세션(`pgv4-*`)이 자리를 쓰면 기다린다(절대 건드리지 않는다). 3시간 넘게 자리가 안 나면 S2에게 알리고 Kaggle 커널(비공개)로 넘길지 묻는다.
   - **필수 점검(실행 중):** Stage 1b 0스텝 검증이 손실 1.168 ± 0.003, BA 0.557 ± 0.003인지(v10 Stage 1 마지막 값). 다르면 S4에 멈추라고 하고 S2에 알린다. 행 수 230,950, 라벨 가중치 최소 0.545 / 최대 3.623, 스텝 14,435, warmup 721, 배치 seed 43, fold 분할이 커널과 같음("True", KFold BA 0.3145)을 로그에서 확인한다. 30분마다 체크포인트가 `out/v11/H4/`로 받아지는지(fetch.log, md5) 본다.
4. **평가 (CPU = expq).** `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`를 `eval_v10.py` 계산 그대로 쓴다(설계 4.1절). BASE = `analysis_v10/oof_v10.npz`의 `deb_logits`, n-gram·LoRA = 같은 파일의 `ng_logits`·`lora_logits`, fold = `analysis_v4/oof_v4.npz`. 재현 점검: BASE로 M0 0.5765, M1 0.6320, M2 0.6383, 게이트 + Sinkhorn 0.6390(±0.0005). H4(와 C0가 있으면 C0)의 M0·M1·M2·Sinkhorn·nested, Δ(H4 − BASE, C0 − BASE, H4 − C0) [95% 구간] P(Δ>0), 참고 M3(v10 점수 중심화 0.5), 설계 4.3절 진단, Stage 1b·Stage 2 곡선 표를 로그에 쓴다. 실행은 expq `kind: cpu`(`requester_dispatch`에 **네 dispatch id**), 로그 `analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log`. 아주 작은 점검(1GB 이하, 1분 이하, 1코어)만 직접 돌려도 된다.
5. 끝나면 로그 숫자를 그대로 옮겨 S2에게 `worker_done`으로 보고한다(아래 형식). 판정은 S2가 한다.

## 2단계 (S2가 "채택"을 알릴 때만)
설계 5장: 비공개 Kaggle 데이터셋(`ntl_deb_v11h4_oof.npz`, `ntl_deb_v11h4_full.pt`, `ntl_deb_base/`), 제출용 노트북(v10 노트북에서 DeBERTa 데이터셋만 바꾼 것, 커널 폴더 `analysis_v11/H4_deb_stage1_ep2/kernel/`, `"is_private": true`), expq `kaggle_kernel`로 추론 실행, 커널 로그의 DeBERTa OOF·게이트 뒤 OOF가 로컬과 같은지(±0.0005) 확인. **대회 제출(`kaggle_submit`)은 하지 않는다.** S1이 정하면 따로 지시가 간다.

## 규칙
- **승인(PROTOCOL '승인'):** GPU 학습(Colab/Kaggle 커널)과 CPU 실험은 승인 없이 한다. 사용자 승인이 필요한 것은 이 구조가 만들지 않은 기존 파일 삭제·통째 덮어쓰기뿐이다(`out/v10/`, `analysis_v10/`, 커밋된 파일 등). 필요하면 S2에게 `ask`.
- 새 산출물은 `out/v11/H4/`, 코드·로그는 `analysis_v11/H4_deb_stage1_ep2/`, 노트북은 `name_that_llm_v11_H4.ipynb`. 다른 가설(H1·H2·H3) 폴더와 `analysis_v10/`은 읽기만 한다.
- 커밋: 자기 파일(`analysis_v11/H4_deb_stage1_ep2/` 아래 코드·로그, `name_that_llm_v11_H4.ipynb`)만 `git add <경로>` 뒤 `git commit -m ... -- <경로>`. 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `design.md`, `spec_S3.md`는 S2 파일이니 커밋하지 않는다. `EXPERIMENTS.md`와 docs는 S2가 쓴다. `.pt`·`.npz` 큰 파일은 커밋하지 않는다.
- 메일 폴링 금지. 큐 확인은 파일·프로세스로(PROTOCOL). 기다릴 때는 백그라운드 명령.

## worker_done 본문 (한국어, 짧게)
1. 끝났는지, 필수 점검 결과(0스텝 검증, 행 수·스텝·seed, fold 분할, eval 재현 숫자).
2. 표: BASE / H4 / C0 × M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, 게이트 + Sinkhorn. Δ(H4 − BASE)와 Δ(C0 − BASE)는 [95% 구간] P(Δ>0).
3. Stage 1b 곡선(0스텝, 몇 점, 끝 값), Stage 2 fold별 BA, 진단(설계 4.3절), GPU 시간, fp16 overflow.
4. 로그·산출물 경로. 추측에는 "(추정)".
실험이 끝났으면 결과가 나빠도 `--outcome succeeded`, 학습이나 평가가 끝나지 못했으면 `failed`.
