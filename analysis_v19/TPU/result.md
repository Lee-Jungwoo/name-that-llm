# v19-TPU 결과: Kaggle TPU 학습 줄 — **닫힘(TPU 할당 안 됨, 5h 40m 동안 4개 커널 모두 QUEUED)**

작성: T1 "실험 v19-TPU" (task_b364d20623f6, dispatch ctx_84ae0b98615d), 2026-12-09 22:1x KST.
설계: `design.md`(커밋 7986629, 결과 전), 8장 R14 덧붙임(커밋 47da2c0). 재시도 슬러그 cl6b 커밋 68a9e12, 탐침 파일 18d15da.

## 1. 판정 제안

**줄 닫힘** (설계 4장 "2번 안에 돌지 않음: TPU 할당 실패(QUEUED 3h 넘음)"와 R14 지시 "V6도 QUEUED면 TpuV5E8 탐침 혼자 15분, 그래도 막히면 줄 닫음").
- 우리 계정에서 TPU 커널은 한 번도 RUNNING이 되지 않았다. 원인은 Kaggle TPU 할당(용량) 쪽으로 본다(추정). 근거: 입력·internet이 없는 몇 초짜리 탐침도 v5e-8·v6e-8 둘 다 15분 QUEUED였다. 같은 시간 GPU 커널은 돌았다. 쿼터는 TPU 0.00h / 20h가 그대로 남아 있다.
- torch_xla 동작, fold 수, 걸린 시간, 산출물: **없음**(실행 0).

## 2. 시도 기록 (kaggle kernels status 1분 간격 로그, 이 세션 터미널)

| # | 커널 | machine_shape | 입력 | push | 끝 | 상태 |
|---|---|---|---|---|---|---|
| 1 | `blkbeansoymilk/ntl-v19-tpu-cl6` v1 (expq `v19_tpu_cl6_r1`) | TpuV5E8 | 대회 + `aikhmelnytskyy/name-that-llm-build-pool-publicv2` 출력, internet 켬 | 16:27 | 19:27 지움 | QUEUED 3h 00m |
| 2 | `blkbeansoymilk/ntl-v19-tpu-cl6b` v1 (expq `v19_tpu_cl6b_r2`) | TpuV5E8 | 1과 같음(노트북 바이트 같음) | 19:27 | 21:40 지움(R14 지시) | QUEUED 2h 13m |
| (거절) | `ntl-v19-tpu-probe-2130` (expq `v19_tpu_probe_2130`) | TpuV5E8 | 없음 | 21:30 | — | push 거절: **"Kernel push error: Maximum batch TPU session count of 1 reached."** (cl6b가 QUEUED로 1칸을 잡음) |
| 3 | `ntl-v19-tpu-probe-v6-2140` (직접 push) | **TpuV6E8** | 없음, internet 끔, 몇 초짜리 script | 21:40 | 21:56 지움 | QUEUED 15분 |
| 4 | `ntl-v19-tpu-probe-v5-2157` (직접 push) | TpuV5E8 | 없음 | 21:56 | 22:12 지움 | QUEUED 15분 |

- TPU 사용 시간: **0.00h**(`kaggle quota` 22:1x: TPU used 0.00h, remaining 20.00h, refreshAt 2026-12-12T00:00Z). GPU 쿼터에도 영향 없음(그사이 GPU used 23.29h → 23.99h는 다른 세션 커널 몫).
- 남은 QUEUED TPU 커널: 0(모두 지움). TPU 칸은 비어 있다.

## 3. 알아낸 것 (다음 TPU 시도에 쓸 것)

1. **expq는 TPU 커널을 다룰 수 있다.** `kind: kaggle_kernel`의 `kaggle kernels push -p`가 메타의 `machine_shape`·`enable_tpu`를 그대로 보낸다(CLI 2.2.5 `kaggle_api_extended.py` 7267·7279줄). `enable_gpu: false`라 GPU 2칸에 세지 않는다. 단점이 둘 있다.
   - push가 "Maximum batch TPU session count" 오류여도 CLI 종료 코드가 0이다. 그래서 expq는 running으로 적는다(`v19_tpu_probe_2130`).
   - 끝나면 출력을 전부 받는다(이 노트북은 약 10.7GB, 추정).
2. **TPU는 GPU와 다른 줄이다.** cl6이 QUEUED인 동안 GPU 커널 `ntl-v19-h3-av20c`·`ntl-v19-h2-dsmoke`는 COMPLETE였다. 쿼터도 따로다(GPU 30h, TPU 20h).
3. **계정당 TPU 세션은 1개다.** QUEUED도 그 칸을 잡는다. 탐침과 본 커널을 함께 세울 수 없다.
4. machine_shape 이름: CLI 2.2.5는 `TpuV5E8`을 기본 TPU로 적는다(은퇴한 `tpuv38` → "default TPU (TpuV5E8)"). `TpuV6E8`도 push는 받아 주었지만 역시 QUEUED였다. 제3자 스크립트(https://huggingface.co/spaces/cuilabs/bee/blob/main/scripts/push_kaggle_tpu_kernel.py, 검색 요약만 봄)는 TpuV6E8을 쓴다.
5. 웹: Kaggle 공식 자료에서 TPU 대기 시간은 찾지 못했다. 개인 글(https://chloechiaw.github.io/two-weeks)에 "해커톤 막바지에 50~60명 줄"이라는 말이 있다. 이 대회도 막바지라 수요가 몰린 것으로 본다(추정).

## 4. 둘째 단계 셈 (실측 없음, 모두 추정 — 실행은 S1 신호 뒤, TPU가 할당될 때만)

실측 속도가 없어 저자 기록(3B 19층, 5 fold 병렬, 3.9h)에서 거꾸로 셌다. pool_sample은 315,066행이다(pool 노트북 로그). cl6 거름 뒤 약 25만 행으로 둔다(추정). 칩 하나가 stage 1에서 약 20 rows/s를 낸 것으로 추정한다. 비임베딩 1.91B 기준이다.

| 판 | 몸통 (bf16 고정) | 학습 부분 | 칩 HBM 셈 | rows/s/칩 (비임베딩 비례) | Open Pool v22 348k 1 epoch |
|---|---|---|---|---|---|
| 같은 틀 3B (참고) | 4.6GB | 위 3층 fp32 + LoRA | ~10GB | ~20 | 4.8h/칩 |
| Qwen3-8B 24/36층, 위 1층 + LoRA | 10.5GB | 193M × 16B = 3.1GB | **~15GB(v5e 16GB 빠듯)** | ~8 | 12h/칩 → 9h 한도 넘음 |
| Qwen3-8B 18/36층, 위 1층 + LoRA | 8.2GB | 3.1GB | ~13GB | ~11 | 8.8h/칩 → 한도 끝 |
| Qwen3-8B 24층, stage 1을 8칩 데이터 병렬로 한 번 + stage 2만 fold마다 | 10.5GB/칩 | 1층 + LoRA | ~15GB | ~8 × 8 | stage 1 ≈ 1.5h, stage 2(train 2 epoch) 5 fold ≈ 0.3h → **약 2h/회, 20h 안** |

- 한 줄로: 같은 틀 그대로(fold마다 pool 다시 학습)는 8B로 348k가 9h 세션에 들지 않는다. stage 1을 8칩 데이터 병렬로 한 번만 하도록 고치면 회당 약 2h라 이번 주 TPU 20h 안에 든다(추정, 코드 고침 필요).
- v6e-8이 할당되면 칩당 HBM이 32GB(v5e의 2배)다. 그러면 Qwen3-8B 24층에 위 3층 전부 학습(원 레시피, ~20GB)도 든다. 칩 수(8)는 같다.

## 5. 다음 (제안)

- TPU 줄을 다시 열려면 시간대를 바꿔 탐침 하나만 세운다(예: 12-10 오전 UTC 한산할 때, 추정). 쿼터 20h는 12-12 09:00 KST에 사라진다.
- 탐침이 RUNNING이면 cl6c(cl6 바이트 + 같은 machine_shape)를 바로 낸다. 탐침이 끝나 칸이 비면 그때 낸다.
- expq로 낼 때는 push 출력에서 "Kernel push error" 문구를 보도록 고치는 것을 제안한다(expq 담당 몫, 이 카드는 고치지 않음).

## 삭제함

- Kaggle 커널 4개(`ntl-v19-tpu-cl6`, `ntl-v19-tpu-cl6b`, `ntl-v19-tpu-probe-v6-2140`, `ntl-v19-tpu-probe-v5-2157`, 모두 QUEUED, 출력 없음). 서버 산출물·체크포인트·캐시는 없다(`out/v19/TPU` 없음). 커널 폴더(`kernel_cl6`, `kernel_cl6b`, `probe_tpu*`)는 다시 낼 때 쓰려고 남긴다.
