# 실험 큐 데몬 (expq)

S4 에이전트(LLM)가 하던 실험 큐 가운데 CPU와 Kaggle 몫을 규칙대로 처리하는 작은 데몬입니다.
표준 라이브러리만 씁니다. 판단은 하지 않고 `out/orchestration/PROTOCOL.md`의 규칙만 따릅니다.

다루는 것은 세 가지입니다. 이 서버의 CPU 작업, 비공개 Kaggle 커널, Kaggle 대회 제출입니다.
Colab은 다루지 않습니다. Colab은 S4가 계속 맡고, S4의 표 `out/orchestration/queue.md`도 건드리지 않습니다.
이 데몬의 표는 기본으로 `out/orchestration/cpu_queue.md`에 씁니다.

## 시작과 멈춤

저장소 루트에서 실행합니다. **Orca 터미널 안에서 시작해야 합니다.**
데몬은 Orca 터미널이 아니라서, 알림을 보낼 때 시작한 터미널의 핸들(`ORCA_TERMINAL_HANDLE`)을 `--from`으로 씁니다.
핸들이 없으면 `send`가 `no_active_sender_terminal`로 실패하므로 데몬이 시작을 거부합니다.
알림용으로 일반 셸 터미널 하나(예: 탭 이름 "expq")를 따로 열어 두고 거기서 시작하는 것을 권합니다.
그 터미널을 닫으면 알림이 실패합니다. 실패는 표 위쪽 "마지막 알림 실패" 줄과 `daemon.log`에 남습니다.

```
.venv/bin/python tools/exp_queue/expq.py --queue-md out/orchestration/cpu_queue.md start
.venv/bin/python tools/exp_queue/expq.py status    # 큐 표와 데몬 상태
.venv/bin/python tools/exp_queue/expq.py stop      # 데몬만 멈춤 (돌고 있는 작업은 그대로)
.venv/bin/python tools/exp_queue/expq.py cancel <작업id>
.venv/bin/python tools/exp_queue/expq.py daemon --once   # 한 번만 순회 (점검용)
```

- 전역 옵션(`--state-dir`, `--queue-md`, `--orca-from` 등)은 하위 명령 앞에 씁니다. `start`는 이 옵션을 데몬에 그대로 넘깁니다.
- 데몬은 30초마다 순회합니다. pid 파일 잠금으로 하나만 뜹니다.
- 데몬이 죽거나 재시작돼도 작업은 계속 돕니다. 재시작하면 `state.json`을 읽고 PID로 다시 붙습니다.
  PID 재사용을 막으려고 프로세스 시작 시각과 명령줄을 함께 확인합니다.
- 작업을 띄우거나 제출하기 직전에 `state.json`을 저장합니다. 그 사이에 데몬이 죽어도 같은 작업을 두 번 띄우거나 두 번 제출하지 않습니다.
- `state.json`이 깨져 있으면 데몬은 시작하지 않습니다. 실행 중인 작업을 모르는 채로 새 작업을 띄우지 않으려는 것입니다.
- 데몬은 자기가 띄운 작업만 종료합니다 (`timeout_h` 초과, `cancel`). 다른 프로세스는 건드리지 않습니다.

## 요청 보내기

요청 JSON을 만들고 `submit`으로 냅니다. 임시 파일에 쓴 뒤 옮기므로 반쯤 쓰인 파일이 읽히지 않습니다.
검증에 실패하면 그 자리에서 사유를 출력하고 종료 코드 2를 돌려줍니다.
같은 `job_id`가 이미 있으면 `-2`, `-3`을 붙여 내고, 실제 작업 id를 출력합니다.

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
| `job_id` | 아니오 | 작업 id (영문·숫자·`_.-`). 없으면 만들어 줍니다 |
| `outputs` | 아니오 | 끝났을 때 있어야 하는 경로 목록 (저장소 기준) |
| `done_marker`, `fail_marker` | 아니오 | 로그에서 찾을 문자열 |
| `timeout_h` | 아니오 | 시간 제한. 넘으면 우리 작업의 프로세스 그룹을 종료 |

### cpu

| 필드 | 설명 |
|---|---|
| `cmd` | 문자열이면 `bash -c`로, 목록이면 그대로 실행합니다. 저장소 루트에서 실행합니다. 로그인 셸이 아니므로 `.venv/bin/python`처럼 경로를 적습니다 |
| `log` | 로그 경로 (`.log`, `.txt`, `.out`). 표준 출력과 오류가 모두 여기로 갑니다 |
| `est_mem_gb`, `est_cores` | 예상 최대 메모리(GB)와 코어 수 |

로그는 지우지 않고 뒤에 덧붙입니다. 완료 판정은 이번 실행이 덧붙인 부분만 봅니다.
그래서 같은 로그 경로로 다시 돌려도 지난 실행의 완료 문자열이나 Traceback을 세지 않습니다.

```json
{
  "title": "v11 H3 풀 11/25",
  "requester_name": "v11 실험 H3",
  "requester_dispatch": "ctx_a1b9bd8b496d",
  "kind": "cpu",
  "cmd": "bash analysis_v11/H3_pool1125/run_h3.sh",
  "log": "analysis_v11/H3_pool1125/logs/run_h3.log",
  "outputs": ["out/v11_H3"],
  "done_marker": "H3 끝",
  "fail_marker": "H3 실패",
  "est_mem_gb": 6.5,
  "est_cores": 4,
  "timeout_h": 4
}
```

### kaggle_kernel

`kernel_dir`(kernel-metadata.json이 있는 폴더)와 `download_dir`(결과를 받을 폴더)가 필요합니다.
메타데이터에 `"is_private": true`가 없으면 받아들이지 않습니다.
`download_dir`는 없거나 빈 폴더여야 합니다. `kaggle kernels output`이 같은 이름의 파일을 덮어쓰기 때문입니다.
`enable_gpu`가 true면 GPU 커널로 보고 동시에 2개까지 돌립니다(Kaggle 계정 한도, `expq.py`의 `KAGGLE_GPU_SLOTS`). 3번째 GPU 커널은 앞의 하나가 끝날 때까지 대기합니다.
`outputs`와 `done_marker`는 `download_dir`에 받은 파일과 `*.log` 기준으로 판정합니다.

```json
{"title": "v11 LoRA", "requester_name": "v11 실험 H4", "requester_dispatch": "ctx_xxx",
 "kind": "kaggle_kernel", "kernel_dir": "analysis_v10/kernel", "download_dir": "out/v11_h4",
 "outputs": ["out/v11_h4/oof.npz"], "done_marker": "DONE", "timeout_h": 9}
```

### kaggle_submit

S1이 정한 제출만 받습니다. `"s1_decision": true`가 없으면 거부합니다.
이 프로젝트는 코드 대회라 커널 버전을 지정해 제출합니다 (`handoff.md` 4.1과 같은 방식).
`kaggle competitions submit -c <competition> -k <kernel> -v <kernel_version> -f <file> -m <message>`를 실행합니다.

제출 전에 두 가지를 확인합니다.

- `kaggle competitions submission-limits <competition>`의 "Remaining today"가 0이면 기다립니다. 다른 세션이 직접 낸 제출도 여기에 들어갑니다.
- 데몬이 오늘(UTC) 낸 제출 수가 `EXPQ_MAX_DAILY_SUBMITS`(기본 5, 대회의 하루 한도)에 닿으면 기다립니다.

Kaggle의 하루는 UTC 자정(한국 시각 오전 9시)에 바뀝니다. 점수는 자동으로 읽지 않습니다. 알림에 확인 명령을 적어 둡니다.

```json
{"title": "v11 제출", "requester_name": "S1", "requester_dispatch": "ctx_844812c0a723",
 "kind": "kaggle_submit", "s1_decision": true, "competition": "name-that-llm",
 "kernel": "blkbeansoymilk/name-that-llm-v11", "kernel_version": 1,
 "file": "submission.parquet", "message": "v11: ..."}
```

## 스케줄 규칙

- 시작 전에 `/proc/meminfo`의 MemAvailable을 읽습니다.
  실행 중인 작업마다 "예상 메모리 - 지금 RSS"(0 이상)를 앞으로 더 쓸 몫으로 보고 뺍니다.
  `MemAvailable - 그 몫의 합 - est_mem_gb >= 2GB`일 때만 시작합니다.
- 무거운 작업은 `est_mem_gb > 6` 또는 `est_cores >= 4`입니다. 단독으로 돕니다.
- 가벼운 작업은 코어 합계 4까지, 메모리가 허락하는 만큼 함께 돕니다.
- CPU 작업은 엄격한 FIFO입니다. 맨 앞 작업이 메모리나 코어 때문에 못 시작하면 뒤 작업도 기다립니다.
  뒤의 작은 작업이 계속 끼어들어 큰 작업이 굶는 일을 막으려는 것입니다.
- Kaggle 커널과 제출은 CPU 줄과 따로 FIFO로 처리합니다.
- 대기 사유는 표의 사유 칸에 적힙니다.

## 완료 판정

종료 코드 0이고, `fail_marker`가 로그에 없고, `Traceback (most recent call last)`가 없고,
`done_marker`가 있으면 로그에 있고, `outputs`가 모두 있으며 수정 시각이 시작 이후일 때만 done입니다.
아니면 failed이고 사유를 적습니다. `/usr/bin/time -v`의 "Maximum resident set size"를 최대 메모리로 씁니다.
`time -v`가 찍는 "Command being timed" 줄은 문자열 검색에서 뺍니다.

## 알림

접수(queued), 시작(running), 끝남(done/failed/cancelled)에 요청자에게 Orca로 보냅니다.
`orca orchestration send --to dispatch:<id> --type status --subject "<title> <상태>" --body-file <임시 파일> --from <핸들>`
보내기에 실패하면 30초, 60초, 120초... 간격(최대 30분)으로 최대 10번 시도하고 그 뒤에는 포기합니다.
같은 요청자에게 보낼 앞 알림이 남아 있으면 뒤 알림도 기다려서 순서를 지킵니다. 데몬은 멈추지 않습니다.
done 본문에는 산출물, 로그 경로, 걸린 시간, 최대 메모리, 완료 판정 줄이 들어갑니다. failed 본문에는 사유와 로그 끝 30줄이 들어갑니다.

## 상태 파일

기본 위치는 `out/orchestration/queue/`입니다 (커밋하지 않습니다).

- `requests/`, `requests/accepted/`, `requests/rejected/`
- `state.json`, `daemon.log`, `daemon.pid`, `jobs/<id>.exit` (종료 코드), `cancel/`, `outbox/` (알림 본문 임시 파일)
- 표: 기본 `out/orchestration/cpu_queue.md`. 상태가 바뀔 때마다 데몬이 새로 씁니다.
  첫 줄에 "expq 자동 생성"이 없는 파일은 데몬이 만든 표가 아니라고 보고 덮어쓰지 않습니다.

## 설정

| 옵션 / 환경 변수 | 뜻 |
|---|---|
| `--state-dir`, `EXPQ_STATE_DIR` | 상태 디렉터리. 지정하고 `--queue-md`가 없으면 표도 그 안(`queue.md`)에 씁니다 |
| `--queue-md`, `EXPQ_QUEUE_MD` | 표 경로 (저장소 기준 또는 절대 경로) |
| `--repo-root`, `EXPQ_REPO_ROOT` | 작업을 실행할 저장소 루트 |
| `--orca-from`, `EXPQ_ORCA_FROM` | `send --from` 핸들. 없으면 시작한 터미널의 `ORCA_TERMINAL_HANDLE` |
| `--notify-to`, `EXPQ_NOTIFY_TO` | 시험용. 모든 알림의 `--to`를 이 주소로 바꿉니다 (예: `run:<id>`) |
| `--dry-run-notify`, `EXPQ_NOTIFY_FILE` | 알림을 보내지 않고 JSON 줄로 파일에 기록 |
| `EXPQ_ORCA` | orca 실행 파일 (기본 `/home/ubuntu/.orca/cli/bin/orca`) |
| `EXPQ_KAGGLE` | kaggle 실행 파일 (기본 `.venv/bin/kaggle`). 테스트는 가짜를 씁니다 |
| `EXPQ_KAGGLE_POLL_S` | 커널 상태 확인 간격 (기본 300초) |
| `EXPQ_INTERVAL` | 순회 간격 (기본 30초) |
| `EXPQ_MEMINFO` | meminfo 대신 읽을 파일 (테스트용) |
| `EXPQ_MAX_DAILY_SUBMITS` | 데몬 쪽 하루(UTC) 제출 한도 (기본 5) |

kaggle 인증 파일은 읽지도 복사하지도 않습니다. kaggle CLI가 알아서 읽습니다.

## 한계

- Kaggle 커널은 CLI에 취소 명령이 없어서 timeout이나 cancel이 와도 Kaggle 쪽 커널은 멈추지 않습니다. 웹에서 직접 멈춰야 합니다.
- kaggle CLI 2.2.5는 접근 토큰이 만료된 뒤 약 30분 동안 갱신하지 않고 옛 토큰을 씁니다. 그동안은 인증 오류나 비공개 커널 권한 거부가 납니다.
  데몬은 이 오류를 일시 오류로 보고 push, 제출, 결과 받기를 최대 12번(기본 5분 간격) 미룹니다.
- 제출이나 push 도중 데몬이 죽으면 그 작업은 failed로 두고 Kaggle에서 직접 확인하라고 알립니다. 다시 제출하거나 다시 push하지 않습니다.
- `kaggle kernels push`와 제출은 데몬 순회 안에서 끝날 때까지 기다립니다 (최대 15분, 10분). 그동안 다른 작업의 갱신이 늦어집니다.
- Traceback과 완료 문자열은 `log` 파일만 봅니다. 스크립트가 파이썬 출력을 다른 로그로 돌리면 그 안의 Traceback은 보지 못합니다. 스크립트에 `set -e`와 끝 표시를 넣어 주세요.
- 작업 안에서 `setsid`로 프로세스 그룹을 새로 만든 자식은 timeout이나 cancel 때 함께 종료되지 않고, 메모리 몫 계산에서도 빠집니다.

## 테스트

```
.venv/bin/python -m unittest tools.exp_queue.test_expq
```

테스트는 임시 디렉터리만 쓰고, 가짜 kaggle, 가짜 orca, 알림 dry-run을 씁니다. 실제 Kaggle이나 Orca에는 보내지 않습니다.

## Kaggle 출처 가드 (12-04, 사용자 결정: 공개 가중치 불허)
- `kaggle_kernel`은 접수할 때와 push 직전에 `kernel-metadata.json`의 `dataset_sources`·`kernel_sources`·`model_sources`·`competition_sources`를 `source_allowlist.json`과 대조합니다. 목록 밖이 하나라도 있으면 거절합니다.
  - dataset·kernel: 커널과 같은 계정(우리 계정) 또는 `public_data_datasets`(공개 **데이터**, 가중치 아님).
  - model: `base_models`(베이스 사전학습 모델 공식 원본, 버전 번호는 무시).
  - competition: `competitions`.
- `kaggle_submit`은 `kernel`이 우리 계정(`own_accounts`) 커널일 때만 받습니다.
- 목록에 더할 때는 S1이 "공개 데이터" 또는 "베이스 모델 공식 원본"인지 확인하고, 커밋 메시지에 근거를 적습니다. 데몬은 시작할 때 목록을 읽으므로 고친 뒤 데몬을 다시 띄웁니다.
