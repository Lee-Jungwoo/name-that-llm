# 실험 큐 데몬 (expq)

S4 에이전트(LLM)가 하던 전역 실험 큐를 규칙대로 처리하는 작은 데몬입니다.
표준 라이브러리만 씁니다. 판단은 하지 않고 `out/orchestration/PROTOCOL.md`의 규칙만 따릅니다.

Colab GPU는 이 프로그램이 다루지 않습니다. 요청자가 직접 합니다.
Kaggle 커널과 Kaggle 제출만 다룹니다.

## 시작과 멈춤

저장소 루트에서 실행합니다.

```
.venv/bin/python tools/exp_queue/expq.py start     # 데몬을 백그라운드로 시작
.venv/bin/python tools/exp_queue/expq.py status    # 큐 표와 데몬 상태
.venv/bin/python tools/exp_queue/expq.py stop      # 데몬만 멈춤 (돌고 있는 작업은 그대로)
.venv/bin/python tools/exp_queue/expq.py cancel <작업id>
.venv/bin/python tools/exp_queue/expq.py daemon --once   # 한 번만 순회 (점검용)
```

- 데몬은 30초마다 순회합니다. pid 파일 잠금으로 하나만 뜹니다.
- 데몬이 죽거나 재시작돼도 작업은 계속 돕니다. 재시작하면 `state.json`을 읽고 PID로 다시 붙습니다.
  PID 재사용을 막으려고 프로세스 시작 시각과 명령줄을 함께 확인합니다.
- 데몬은 자기가 띄운 작업만 종료합니다 (`timeout_h` 초과, `cancel`). 다른 프로세스는 건드리지 않습니다.

## 요청 보내기

요청 JSON을 만들고 `submit`으로 냅니다. 임시 파일에 쓴 뒤 rename하므로 반쯤 쓰인 파일이 읽히지 않습니다.
검증에 실패하면 그 자리에서 사유를 출력하고 종료 코드 2를 돌려줍니다.

```
.venv/bin/python tools/exp_queue/expq.py submit --file req.json     # 성공하면 작업 id를 출력
```

손으로 `out/orchestration/queue/requests/`에 `.json`을 넣어도 됩니다.
규칙에 맞지 않으면 데몬이 `requests/rejected/`로 옮기고(`<이름>.reason.txt` 포함) 요청자에게 알립니다.
받아들인 파일은 `requests/accepted/`로 옮깁니다. 요청 파일은 지우지 않습니다.

### 공통 필드

| 필드 | 필수 | 설명 |
|---|---|---|
| `title` | 예 | 요청 이름. 알림 제목에 쓰입니다 |
| `requester_name` | 예 | 요청자 이름 |
| `requester_dispatch` | 예 | 알림을 받을 dispatch id (예: `ctx_a1b9bd8b496d`) |
| `requester_run` | 아니오 | Orca run id. 있으면 `--run`으로 붙입니다 |
| `kind` | 예 | `cpu`, `kaggle_kernel`, `kaggle_submit` |
| `outputs` | 아니오 | 끝났을 때 있어야 하는 경로 목록 (저장소 기준) |
| `done_marker`, `fail_marker` | 아니오 | 로그에서 찾을 문자열 |
| `timeout_h` | 아니오 | 시간 제한. 넘으면 우리 작업의 프로세스 그룹을 종료 |

### cpu

| 필드 | 설명 |
|---|---|
| `cmd` | 문자열이면 `bash -lc`로, 목록이면 그대로 실행합니다. 저장소 루트에서 실행 |
| `log` | 로그 경로. 표준 출력과 오류가 모두 여기로 갑니다 |
| `est_mem_gb`, `est_cores` | 예상 최대 메모리(GB)와 코어 수 |

```json
{
  "title": "v11 H3 풀 11/25",
  "requester_name": "v11 실험 H3",
  "requester_dispatch": "ctx_a1b9bd8b496d",
  "kind": "cpu",
  "cmd": "bash analysis_v11/H3_pool1125/run_h3.sh",
  "log": "analysis_v11/H3_pool1125/logs/run_h3.log",
  "outputs": ["analysis_v11/H3_pool1125/h3_result.json"],
  "done_marker": "H3 DONE",
  "fail_marker": "H3 FAILED",
  "est_mem_gb": 5,
  "est_cores": 2,
  "timeout_h": 3
}
```

### kaggle_kernel

`kernel_dir`(kernel-metadata.json이 있는 폴더)와 `download_dir`(결과를 받을 폴더)가 필요합니다.
메타데이터에 `"is_private": true`가 없으면 받아들이지 않습니다.
`enable_gpu`가 true면 GPU 커널로 보고 한 번에 하나만 돌립니다.
`outputs`와 `done_marker`는 `download_dir`에 받은 파일과 `*.log` 기준으로 판정합니다.

```json
{"title": "v11 LoRA", "requester_name": "v11 실험 H4", "requester_dispatch": "ctx_xxx",
 "kind": "kaggle_kernel", "kernel_dir": "analysis_v10/kernel", "download_dir": "out/v11_h4",
 "outputs": ["out/v11_h4/oof.npz"], "done_marker": "DONE", "timeout_h": 9}
```

### kaggle_submit

S1이 정한 제출만 받습니다. `"s1_decision": true`가 없으면 거부합니다.
이 프로젝트는 코드 대회라 커널 버전을 지정해 제출합니다 (`handoff.md` 3단계와 같은 방식).
`kaggle competitions submit -c <competition> -k <kernel> -v <kernel_version> -f <file> -m <message>`를 실행합니다.
하루 제출 한도는 `EXPQ_MAX_DAILY_SUBMITS`(기본 5)로 막습니다. 대회의 실제 한도에 맞게 조정하세요.
점수는 자동으로 읽지 않습니다. 알림에 확인 명령을 적어 둡니다.

```json
{"title": "v11 제출", "requester_name": "S1", "requester_dispatch": "ctx_844812c0a723",
 "kind": "kaggle_submit", "s1_decision": true, "competition": "name-that-llm",
 "kernel": "blkbeansoymilk/name-that-llm-v11", "kernel_version": 1,
 "file": "submission.parquet", "message": "v11: ..."}
```

## 스케줄 규칙

- 시작 전에 `/proc/meminfo`의 MemAvailable을 읽습니다. `MemAvailable - est_mem_gb >= 2GB`일 때만 시작합니다.
  최근 2분 안에 시작한 작업의 예상 메모리는 아직 덜 쓴 것으로 보고 한 번 더 뺍니다.
- 무거운 작업은 `est_mem_gb > 6` 또는 `est_cores >= 4`입니다. 단독으로 돕니다.
- 가벼운 작업은 코어 합계 4까지, 메모리가 허락하는 만큼 함께 돕니다.
- FIFO입니다. 맨 앞 작업이 못 시작하면 뒤 작업도 기다립니다. 무거운 작업이 맨 앞이면 새 가벼운 작업을 시작하지 않습니다.
- 대기 사유는 `queue.md`의 사유 칸에 적힙니다.

## 완료 판정

종료 코드 0이고, `fail_marker`가 로그에 없고, `Traceback (most recent call last)`가 없고,
`done_marker`가 있으면 로그에 있고, `outputs`가 모두 있으며 수정 시각이 시작 이후일 때만 done입니다.
아니면 failed이고 사유를 적습니다. `/usr/bin/time -v`의 "Maximum resident set size"를 최대 메모리로 씁니다.
`time -v`가 찍는 "Command being timed" 줄은 문자열 검색에서 뺍니다.

## 알림

접수(queued), 시작(running), 끝남(done/failed)에 요청자에게 Orca로 보냅니다.
`orca orchestration send --to dispatch:<id> --type status --subject "<title> <상태>" --body ...`
보내기에 실패하면 30초, 60초, 120초... 간격으로 최대 6번 다시 시도하고 그 뒤에는 포기합니다(로그에 남깁니다). 데몬은 멈추지 않습니다.
done 본문에는 산출물, 로그 경로, 걸린 시간, 최대 메모리, 완료 판정 줄이 들어갑니다. failed 본문에는 사유와 로그 끝 30줄이 들어갑니다.

## 상태 파일

기본 위치는 `out/orchestration/queue/`입니다 (커밋하지 않습니다).

- `requests/`, `requests/accepted/`, `requests/rejected/`
- `state.json`, `daemon.log`, `daemon.pid`, `jobs/<id>.exit` (종료 코드), `cancel/`
- `out/orchestration/queue.md`: 상태 표. 상태가 바뀔 때마다 데몬이 새로 씁니다

## 설정

| 환경 변수 | 뜻 |
|---|---|
| `EXPQ_STATE_DIR` 또는 `--state-dir` | 상태 디렉터리 (테스트용). 지정하면 queue.md도 그 안에 씁니다 |
| `EXPQ_QUEUE_MD` | queue.md 경로 |
| `EXPQ_REPO_ROOT` 또는 `--repo-root` | 작업을 실행할 저장소 루트 |
| `EXPQ_ORCA` | orca 실행 파일 (기본 `/home/ubuntu/.orca/cli/bin/orca`) |
| `EXPQ_NOTIFY_FILE` 또는 `--dry-run-notify` | 알림을 보내지 않고 JSON 줄로 파일에 기록 |
| `EXPQ_KAGGLE` | kaggle 실행 파일 (기본 `.venv/bin/kaggle`). 테스트는 가짜를 씁니다 |
| `EXPQ_KAGGLE_POLL_S` | 커널 상태 확인 간격 (기본 300초) |
| `EXPQ_INTERVAL` | 순회 간격 (기본 30초) |
| `EXPQ_MEMINFO` | meminfo 대신 읽을 파일 (테스트용) |
| `EXPQ_MAX_DAILY_SUBMITS` | 24시간 제출 한도 (기본 5) |

kaggle 인증 파일은 읽지도 복사하지도 않습니다. kaggle CLI가 알아서 읽습니다.

## 한계

- Kaggle 커널은 CLI에 취소 명령이 없어서 timeout이나 cancel이 와도 Kaggle 쪽 커널은 멈추지 않습니다. 웹에서 직접 멈춰야 합니다.
- 제출 도중 데몬이 죽으면 그 작업은 failed로 두고 Kaggle에서 직접 확인하라고 알립니다.
- 커널 상태 문자열 해석(`COMPLETE`, `ERROR`, `CANCEL...`)은 kaggle CLI 출력 형식에 기대고 있습니다.

## 테스트

```
.venv/bin/python -m unittest tools.exp_queue.test_expq
```

테스트는 임시 디렉터리만 쓰고, 가짜 kaggle과 알림 dry-run을 씁니다.
서버 부하가 높으면 `bash -lc`가 느려 시간이 걸릴 수 있습니다.
