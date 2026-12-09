# v19-TPU 설계: Kaggle TPU v5e-8 학습 줄 열기 (R39)

작성: T1 "실험 v19-TPU" (task_b364d20623f6, dispatch ctx_84ae0b98615d), 2026-12-09 16시대 KST.
근거: S8 반성 15회 `out/orchestration/reflection_20261209-1620.md` 3.3(R39). TPU 이번 주 0.00h / 20h, 2026-12-12 09:00 KST 갱신.
Colab(12-09 12:3x 사용자 접음)·PC(12-09 03:3x 내림)가 닫혀 학습 줄이 0이다. 외부 자료는 사용자 12-09 14:2x 완전 허용(출처·라이선스 기록).

## 0. 한 줄

- **가설(기반 시설)**: 공개 TPU 노트북의 비공개 사본이 우리 계정에서 TPU v5e-8로 2번 안에 돌아 5 fold 학습을 끝낸다. 돌면 같은 틀로 더 큰 판독기·더 큰 데이터 학습(둘째 단계)을 설계한다.
- **바꾸는 요소**: 없음(그대로 한 번). `kernel-metadata.json`의 `id`·`title`·`code_file` 이름, `is_private: true`, `docker_image` 줄 삭제(고정 금지 규칙, 메모리 kaggle-queued-fixes), `id_no` 삭제. 노트북 바이트는 원본과 같다(sha256 `3c8f31208c1dc642297b6290f5239c314513bf78450a681f7dc2a0db54bbb2d9`).
- **외부 가중치**: 없음 — 베이스 사전학습 모델 `unsloth/Llama-3.2-3B`(Meta Llama 3.2 3B base의 그대로 사본, 실패하면 `meta-llama/Llama-3.2-3B`)를 커널 안에서 HF로 받는다. 남이 학습한 가중치·어댑터 입력 0.

## 1. 출처 (R34·사용자 12-09 기록 규칙)

| 무엇 | slug / 저장소 | 올린 사람 | 라이선스 | 판 |
|---|---|---|---|---|
| 노트북(코드) | `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public` | aikhmelnytskyy (Andrij) | Kaggle 노트북 기본 Apache 2.0(추정, 노트북에 별도 표기 없음) | 2026-12-08 20:10 UTC 실행판(`kaggle kernels pull -m` 12-09 16:25 KST) |
| 레시피 | github `elevenp1gff/name-that-llm-research` (`train/lora24.py`, `train/train_lora.py`) | Name That LLM research notes contributors | MIT | 노트북이 인용한 판 |
| 입력: pool | kernel output `aikhmelnytskyy/name-that-llm-build-pool-publicv2` (`pool_sample.parquet`) | aikhmelnytskyy | 공개 데이터 묶음(원 데이터셋 라이선스 따름, 노트북 기본 Apache 2.0 추정) | 2026-12-08 20:10 UTC 출력(COMPLETE) |
| 베이스 모델 | HF `unsloth/Llama-3.2-3B` | Meta(원본) / unsloth(사본) | Llama 3.2 Community License | 커널 실행 시점 최신 |
| 대회 | `name-that-llm` | — | 대회 규칙 | — |

expq 출처 가드: `kernel_sources`의 남의 커널은 `open_sources_from` 2026-12-09T14:20 뒤라 경고만 하고 통과(tools/exp_queue/source_allowlist.json).

## 2. 노트북이 하는 일 (코드 읽기)

- 셀 2 `cl6_load.py`: 베이스를 앞 19/28층으로 자름(0.67), 층 16~18 전부 학습(fp32), 0~15층 q,k,v,o,gate,up,down에 LoRA r16 α32, 마지막 norm 끔, 8 깊이 masked mean(BOS 뺌) + 깊이마다 LayerNorm → plain 머리 + centred 머리.
- 셀 3 `ntl_tpu.py`: **한 프로세스 = 한 job `model:fK` = 칩 하나**(`TPU_VISIBLE_CHIPS=i`, PJRT). stage 1 = pool 1 epoch(held-out fold 3번 채점), stage 2 = 대회 train의 학습 fold 2 epoch, lr × 0.5. 배치 15(같은 prompt 3개 묶음 5개), 384 토큰 + EOS, 길이 통(bucket) 8개로 고정 모양(XLA 재컴파일 막음), 재컴파일 가드(800~1600 step에 새 컴파일 ≥ 5면 job 멈춤).
- 셀 4: 대회 train + pool 읽기(cl5 거름: src_flag low 뺌, 40~250단어, 대회 글과 겹침 뺌), GroupKFold(5, prompt_id) fold, HF 내려받기·토큰화·자른 베이스 저장.
- 셀 5: 칩 탐침(칩마다 프로세스 하나로 256×256 곱) → 큐. job 5개(f0~f4)를 칩 8개 중 5개에 45초 간격으로 띄움. 실패 job은 최대 3번 다시.
- 셀 6: fold별·OOF BA_zero(회사 먼저), `oof.npz`(y, fold, stage1, stage2 로짓), `info.json`.
- 저자 실행 결과(노트북 머리말): f0 0.5741 / f1 0.5870 / f2 0.6130 / f3 0.5778 / f4 0.6153, **OOF 0.5934**(stage 1 뒤 0.5478), **TPU v5e-8에서 3.9h**.

## 3. 실행 길: expq로 낸다

- `tools/exp_queue/expq.py`는 `kind: kaggle_kernel`을 `kaggle kernels push -p <dir>`로 낸다. Kaggle CLI 2.2.5는 `--accelerator`가 없으면 메타의 `machine_shape`(`TpuV5E8`)·`enable_tpu`를 그대로 보낸다(`kaggle_api_extended.py` 7267·7279줄). 그래서 expq를 고치지 않고 TPU 커널을 낼 수 있다.
- expq는 `enable_gpu`만 GPU 칸(동시 2개)으로 센다. 이 커널은 `enable_gpu: false`라 GPU 칸을 쓰지 않고 바로 push된다.
- 걸리는 점: expq는 끝나면 커널 출력을 **전부** `download_dir`로 받는다(`--file-pattern` 없음). 출력은 약 10.7GB로 추정한다(자른 베이스 bf16 약 4.6GB + fold×stage 10개 × 약 0.6GB). 서버 빈 공간은 36GB다. 받은 뒤 자른 베이스 사본(`ntl_cl6_base/`)은 서버에서 지운다(Kaggle 출력에 남음, 이 세션이 만든 파일).
- 요청서: `analysis_v19/TPU/req/tpu_cl6_r1.json`, job id `v19_tpu_cl6_r1`, `timeout_h` 10(Kaggle 9h 한도 + 대기), `done_marker` `queue over`.
- **TPU가 GPU 동시 2칸과 별개인지**: 지금 GPU 커널 Av20b v2가 expq에서 RUNNING이다. TPU 커널이 그동안 QUEUED가 아니라 RUNNING이 되면 별개 칸으로 적는다. 오래 QUEUED면 원인을 적는다(추측은 "(추정)").

## 4. 판정 기준 (결과 전에 적음)

이 카드는 점수 가설이 아니라 학습 줄 열기다. 판정은 다음 숫자로 한다.

| 판정 | 조건 |
|---|---|
| **줄 열림** | 2번 안의 push 중 하나가 COMPLETE이고, 로그에 `probe exit codes` 전부 0(칩마다 프로세스), 5 fold 중 ≥ 4개 `done`, OOF BA_zero(stage 2)가 저자 0.5934 ± 0.03 안 |
| **줄 열림(부분)** | COMPLETE이나 칩 탐침 실패로 칩 1개만 씀, 또는 fold 2~3개만 끝남 → 둘째 단계 셈에 실측 속도만 씀 |
| **줄 닫힘** | 2번 안에 돌지 않음: TPU 할당 실패(QUEUED 3h 넘음, 또는 push 거절), torch_xla import·컴파일 오류, 재컴파일 가드 멈춤이 두 번 모두 |
| **재시도 하나 허용** | 1회가 환경 탓(HF 내려받기 실패, 일시 인증 오류)이면 같은 슬러그로 한 번 더. 코드 고침은 하지 않음(그대로 돌리는 카드) |

점수 참고(판정 아님): `oof.npz`의 stage 2 로짓을 `tools/eval/ntl_eval.py --cand cl6=...:stage2 --mode add --w 0.1,0.2 --take lora`에 넣어 v11 기준 추가 SK Δ와 "판정 입력" 줄을 적는다. fold가 우리 v11 fold와 다르므로(저자 GroupKFold) 참고값이다. 단독 0.59라 Δ는 0 근처로 본다(추정).

학습 중간 점검: 로그의 stage 1 held-out 3번 + stage 2 끝 1번 = fold마다 4번 단독 BA_zero가 남는다.

## 5. 기록할 것 (result.md)

- 칩마다 job 하나인지(`probe exit codes`, `START … on chip i`), torch_xla·torch·transformers 판, 칩 메모리(`chip memory used / peak`), 재컴파일 수.
- fold 수·fold별 BA_zero(stage 1 세 점, stage 2), OOF, 걸린 시간(커널 전체·job별 stage 1·2), rows/s.
- 산출물: `ntl_cl6_tpu/llama32_3b/job_fK.npz`·`oof.npz`, `ntl_cl6_weights/llama32_3b/fK_stage{1,2}.pt`. 학습 산출물은 비공개 커널 출력에 그대로 둔다(우리 비공개 Kaggle 데이터셋으로 만들 때도 비공개만).
- TPU 사용 시간: 커널 시작~끝 wall clock(Kaggle은 TPU VM 세션 시간으로 셈, 추정).

## 6. 둘째 단계 셈의 틀 (실행은 S1 신호 뒤)

- 데이터: Open Pool v22 348,023행 전부(`crtproduction/name-that-llm-open-pool` 최신) + 대회 train.
- 판독기: 칩당 HBM 16GB(v5e). 후보 Qwen3-8B 앞층. Qwen3-8B 층당 약 193M 파라미터(hidden 4096, inter 12288, kv 1024), 임베딩 622M.
  - 24/36층(0.67) bf16 고정 몸통 = 5.25B × 2B ≈ 10.5GB. 같은 레시피로 위 3층 fp32 전부 학습이면 3 × 193M × 16B(가중치+기울기+Adam 둘) ≈ 9.3GB → 16GB 넘음.
  - 그래서 셈할 판: (a) 24층, 위 1층 전부 학습 + LoRA(≈ 10.5 + 3.1 + 활성 1~2 ≈ 14~16GB, 빠듯) (b) 18층(0.5), 위 1층 전부 학습(≈ 8.2 + 3.1 + 1~2 ≈ 13GB) (c) 24층 LoRA만(≈ 11~12GB).
  - 시간: 이번 실행의 실측 rows/s(Llama 3B 19층, 비임베딩 1.91B)를 비임베딩 파라미터 비로 나눠 늘린다(24층 4.63B면 2.4배 느림, 추정). 348k 행 1 epoch를 fold마다 다시 학습하면 5배라, stage 1을 한 번만(또는 8칩 데이터 병렬) 하고 stage 2만 fold마다 하는 판도 셈한다.
  - 남은 TPU 시간(20h − 이번 실행)과 Kaggle 한 세션 9h 한도 안에 드는지 적는다.

## 7. 예산

- TPU: 약 4h(저자 3.9h) + 대기. 이번 주 20h 중. GPU 0. CPU: 서버에서 읽기·셈만(몇 분).
- 실패하면 두 번째 push까지(합 TPU 8h 안).

## 8. 덧붙임: R14 TPU 대기 원인 탐침 (12-09 21:30, 결과 보기 전 — 아직 COMPLETE 없음)

경과: 1회 `ntl-v19-tpu-cl6` 16:27 push → QUEUED 3h → 19:27 지움(설계 4장 기준). 2회 `ntl-v19-tpu-cl6b` 19:27 push(커밋 68a9e12) → 21:30에 QUEUED 2h. 오류 문구는 없다. 같은 시간 GPU 커널 `ntl-v19-h3-av20c`·`ntl-v19-h2-dsmoke`는 COMPLETE였다. 그래서 TPU는 GPU 2칸과 다른 줄이다.

| 점검 | 결과 |
|---|---|
| (4) machine_shape 이름 | Kaggle CLI 2.2.5 `kaggle_api_extended.py` 488~489줄: 은퇴한 `tpuv38`·`tpu1vmv38`은 "Sessions run on the default TPU (**TpuV5E8**) instead". `cli.py` 3040줄 도움말 예도 `'TpuV5E8' for TPU v5e-8`. 이 이름은 맞다. 다른 자료: 제3자 스크립트 https://huggingface.co/spaces/cuilabs/bee/blob/main/scripts/push_kaggle_tpu_kernel.py 는 `--accelerator TpuV6E8`을 쓰고 "2026-05 기준 Kaggle TPU는 v6e-8"이라고 적었다(로그인이 필요해 원문은 못 읽음, 검색 요약만). 공개 저자는 12-08에 TpuV5E8로 3.9h를 돌렸다(노트북 머리말). |
| 쿼터 | `kaggle quota`(21:3x): TPU used 0.00h / remaining 20.00h / total 20.00h, refreshAt 2026-12-12T00:00Z. GPU used 23.29h / remaining 6.71h / 30h. 쿼터 부족은 아니다. |
| (2) 입력 없는 탐침 | `analysis_v19/TPU/probe_tpu`(슬러그 `ntl-v19-tpu-probe-2130`, script, TpuV5E8, 입력·internet 없음). expq job `v19_tpu_probe_2130`의 push가 거절됐다: **"Kernel push error: Maximum batch TPU session count of 1 reached."** 그래서 **계정당 TPU 세션은 1개이고, QUEUED인 cl6b가 그 1칸을 잡고 있다.** cl6b를 둔 채 탐침을 같이 세울 수는 없다. expq job은 취소했다(CLI 종료 코드가 0이라 expq는 running으로 적었다). |
| (1) 웹 | Kaggle 공식 자료에서 v5e-8 대기 시간은 찾지 못했다. 개인 글(https://chloechiaw.github.io/two-weeks)은 해커톤 막바지에 "50~60명 줄"이 자주 있었다고 적었다. 오래된 일반 안내(https://publish.obsidian.md/eriktuck/base/enable+GPU+or+TPU+in+Kaggle)는 "몇 분 대기"다. 지금 대회 막바지에 TPU 수요가 몰렸을 수 있다(추정). |

다음(기본값, S1 답이 없으면): 22:27(cl6b 3h)까지 그대로 기다린다. 그때도 QUEUED면 cl6b를 지우고 **같은 TpuV5E8 탐침만 혼자** push해 15분 본다.
- 탐침이 RUNNING이 되면 cl6b 쪽 문제(공개 커널 입력·internet)로 본다. 입력을 우리 비공개 데이터셋 사본으로 바꾼 cl6c를 내고, 이것을 2회째 실제 시도로 친다.
- 탐침도 QUEUED면 TPU 용량 문제로 보고 줄을 닫는다. 이름 시험(TpuV6E8 탐침) 한 번은 S1이 원할 때만 한다.
