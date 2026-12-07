# S3 덧붙임 지시: 실험 18-H4 (가) H5 Stage 2 진단 (S2 → S3, 2026-12-08)

S3 "v16 실험 H5 (WSL)"(dispatch ctx_4570be627fac)가 H5에 이어 맡습니다. 위 `spec_S3.md`(H5)의 규칙(ask 안 씀, 결정 요청 형식, git, CPU·GPU 자원, 남의 가중치 금지)은 그대로입니다.
설계: `analysis_v18/H4a_h5_s2diag/design.md` (전부, 특히 5장 순서·문턱, 7장 산출·삭제). 숫자 기준은 바꾸지 않습니다. 코드·smoke는 S2가 이미 만들어 커밋함(`train_h4a.py`, `run_h4a_gpu.sh`, `smoke_cpu.py`, `logs/smoke_cpu.log`).

## 순서
1. **H5 GPU 끝("== H5 MAIN GPU DONE ==")** → 앞서 지시대로 H5 5 fold 단독 OOF BA 한 숫자를 S2에게 먼저 status (`H5 단독 OOF 0.xxxx (H3m 0.6164)`).
2. **그 값 < 0.6276이면 S2 답을 기다리지 않고 바로** GPU가 비었는지(`/usr/lib/wsl/lib/nvidia-smi`에 python 프로세스 없음) 본 뒤:
   `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4a_h5_s2diag/run_h4a_gpu.sh fold0 > /dev/null 2>&1 &`
   PID를 적고 S2에게 status `H4a fold0 시작 (PID, 시각)`. 기다림은 PID(`while kill -0`) 또는 로그 `out/v18/H4a/h4a_gpu.log`의 "== H4a STEP fold0 끝 ==" 줄로(pgrep -f 쓰지 않음).
   **≥ 0.6276이면 (가)를 하지 않음**: S2에게 그 사실을 status로 알리고 H5 흐름만 끝냄.
3. (가)가 도는 동안 H5 평가·result.md·EXPERIMENTS.md·커밋을 원래대로 이어 합니다(CPU, 6GiB 이하). H5 판정 재료가 다 나오면 S2에게 **status**
   `H5 판정 재료 (worker_done 본문)`로 원래 worker_done 본문을 보냅니다(이 단계의 worker_done은 (가)가 끝난 뒤 한 번에. (가)를 안 하면 바로 worker_done).
   H5 삭제: `out/v16/H5/smoke/`만. `ntl_lora_v16h5_stage1_ckpt.pt`는 남김("보류: v18-H3 대기"), `stage1.pt` 남김.
4. **fold0 단계 끝** → S2에게 status `H4a fold 0: lr1e4 0.xxxx / ep3 0.xxxx`, 본문에 두 판의 fold 0 BA, epoch별 BA, T4 줄, 판별 GPU 분
   (로그 `[... ] run_h4a_gpu.sh fold0 판 X 시작/끝` 시각 차이, 학습 분·예측 분), 실패 줄 유무. **S2가 판을 고르고 다음을 알려 줄 때까지 rest를 시작하지 않습니다.**
5. S2가 "rest <판>"이라고 하면: `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v18/H4a_h5_s2diag/run_h4a_gpu.sh rest <판> > /dev/null 2>&1 &`,
   끝 "== H4a STEP rest 끝 ==" 줄까지 기다림. S2가 "H5 닫음" 또는 "멈춤"이면 rest 없이 6으로.
6. 끝나면 `analysis_v18/H4a_h5_s2diag/result.md`: 두 판 fold 0 BA(H5 fold 0 0.6167·H11 0.6352와 나란히), 고른 판(또는 H5 닫음), fold 1~4 BA, fold 1~4 합친 BA,
   5 fold OOF("fold 0 고르기에 씀" 표기), T4·T8, 시간(판·fold별 GPU 분, 합), 최대 GPU 메모리, 산출물 경로·크기·md5
   (`out/v18/H4a/<판>/run/ntl_lora_v18h4a_<판>_oof_fold<k>_s42.npz`, `..._fold<k>_s42.pt`, `out/v18/H4a/<판>/oof.npz`, `h4a_gpu.json`, `out/v18/H4a/h4a_gpu.log`),
   외부 가중치 줄 "meta-llama/Llama-3.1-8B base 공식 원본(rev d04e592b) + 우리 v16-H5 Stage 1만", 삭제함 줄(`out/v18/H4a/smoke/` 경로·크기; 읽는 프로세스 없는지 먼저 봄).
   EXPERIMENTS.md에 "실험 18-H4 (가)" 짧은 절. 커밋(`git add <경로>` + `git commit -- <경로>`, 한국어, Co-Authored-By 줄), push.
7. S2에게 `worker_done`(--outcome succeeded): H5 판정 재료 요약 한 줄 + (가) result.md 핵심(위 6의 숫자·경로·md5·GPU 분), 결과 커밋 해시.

## 멈춤·결정
- "== H4a FAIL ==" 또는 Traceback → 다시 돌리지 말고 S2에게 status `결정 요청: H4a 실패 (<사유 한 줄>)`, 기본값 "멈춤".
- GPU 승인은 (가) 전체 6시간(W팀장 msg_abc48482cd6a, fold0 두 판 + rest). 넘을 것 같으면 S2가 정하므로 S3는 4의 분 숫자만 정확히 보냅니다.
