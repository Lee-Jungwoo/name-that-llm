# v20-H7 설계: v5 어댑터 fold 확인 탐침 (q8v5_f0..f4 × train 2,699행)

작성: T1 "탐침 v20-H7"(task_add7047d1897, 자기 dispatch ctx_fad77eb52526). 상위 S1(가설 제안). R46 고침(사라질 쿼터 0.85h, 12-12 09:00 KST), S8 반성 20회 3.1.
이 파일은 결과(커널 출력·공개 대조 자료 내용) 보기 전에 커밋한다(R55). 결과 뒤 기준은 고치지 않는다.

## 가설 한 줄
공개 `dhruvtibarewal/nlm-l24-adapters-v5`의 fold 어댑터 q8v5_f0..f4는 train의 서로 다른 1/5을 빼고 학습했고, 어댑터 k가 "안 본" 행에서만 정답 확률이 뚜렷이 낮다. 그 분할이 우리 공식 fold(또는 알려진 다른 분할, 또는 데이터로 복원한 프롬프트 분할)와 맞으면 공개 어댑터 출력이 그 fold의 정직한 OOF가 된다.

## 바꾸는 요소
없음(진단 탐침). A의 q8v5 칸을 train 행에 돌려 어댑터별 정답 확률만 잰다. 직접 LB 0.

## 외부 가중치 (카드 칸)
| 자산 | slug | 올린 사람 | 라이선스 | 판 |
|---|---|---|---|---|
| L24 LoRA 어댑터 q8v5_f0..f4 (각 `adapter_config.json`·`adapter_model.safetensors` 116,434,760 B·`heads.pt` 4,986,739 B) | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | Kaggle 최신 판(파일 날짜 2026-10-25 04:46 UTC, 데이터셋 id 12836595). A(Av20c)가 이미 붙이는 그 판 |
| 베이스 | `qwen-lm/qwen-3/Transformers/8b-base/1` (Qwen/Qwen3-8B-Base) | Qwen | Apache 2.0 | 1 (A와 같음) |
새 외부 자료 0: 위 둘과 대회 데이터만 붙인다(A가 이미 붙이는 것의 부분집합).

## 커널 (`kernel_v5fold/`, 슬러그 `blkbeansoymilk/ntl-v20-h7-v5fold`)
- 입력 3개: 대회 `name-that-llm`, 데이터셋 `dhruvtibarewal/nlm-l24-adapters-v5`, 모델 `qwen-lm/qwen-3/Transformers/8b-base/1`. 인터넷 끔, 비공개, T4×2(`NvidiaTeslaT4`), docker_image 고정 없음.
- 코드: A 셀 11 `pipe.py` 바이트 그대로. A 셀 23 `infer.py`의 `l24_predict`를 옮겨 씀. 바꾼 곳은 셋뿐이고 `l24_diff.txt`에 diff로 남긴다:
  (1) 모델은 한 번만 읽고(A와 같은 `dp` 두 벌 적재), 행을 넷(쿼터)으로 나눠 쿼터마다 어댑터 f0..f4를 차례로 합치고(merge) 특징 → plain 머리 → 빼기(unmerge),
  (2) 어댑터별 plain 로그 확률을 따로 저장(A는 6 어댑터 평균을 더함),
  (3) 시간 가드(아래). 토크나이즈·특징(층 [2,4,6,8,12,16,20,24] 평균 풀링·LayerNorm)·LoRA 합치기·머리 셈·bf16 다시 하기는 A 줄 그대로.
- spec은 A 셀 26의 q8v5 줄 그대로: `keep 24, layers [2,4,6,8,12,16,20,24], bs 16, max_len 384, dp True`(가중·twin·gauss는 이 탐침에 안 씀).
- 행 순서: train.csv 2,699행을 `RandomState(0).permutation`으로 섞어 쿼터 4개(675·675·675·674). 쿼터 하나가 끝나면 5 어댑터 모두의 그 쿼터 행이 생긴다.
- 출력 `/kaggle/working/v5fold/`: `v5fold_lp.npz`(ids, y, lp[5, 2699, 18] plain 로그 확률, 안 한 칸 NaN, quarter[2699], done[5, 4], 단위 시간), `run.log`. 단위(쿼터 × 어댑터)마다 원자적으로 덮어 저장.
- 끝 표시: 모든 단위 끝 `== V5FOLD DONE 20/20`, 시간 가드로 멈추면 `== V5FOLD DONE <n>/20 (time stop)`, 예외 `== V5FOLD FAIL`.

## 시간·쿼터 장부
- 남은 Kaggle GPU 0.85h(12-12 09:00 KST에 사라짐). 이 탐침 stop **0.75h**: 커널 첫 셀 시각 T0 기준, 다음 단위 예상 끝이 T0 + 0.75h − 60s를 넘으면 시작하지 않고 저장·종료. 감시 스레드가 T0 + 0.75h에 저장 뒤 강제 종료. expq timeout_h 1.2(대기 포함).
- (빌드 때 덧붙임, 결과 전) 컨테이너 시작·끝 정리 약 2~3분이 쿼터에 들어가므로 스크립트 안 stop은 첫 셀 기준 **0.70h**로 둔다(`build_kernel.py` STOP_H). 세션 전체가 0.75h(= 남은 0.85h − 0.1h) 안.
- 추정: 적재 약 3~5분(16 GB × 2벌), 추론 13,495 행·회 × 0.12 ~ 0.17 s(H3 survey 3장) = 27 ~ 38분 → 0.52 ~ 0.72h(추정). 넘으면 쿼터 2~3개로 판정(아래 행 부족 조건).
- gsqf0: 탐침이 12-11 20:00 KST까지 빌드 안 끝나거나 0.75h에 안 든다고 나오면 대신 냄. 탐침 뒤 남은 쿼터(0.85h − 탐침 RUNNING→COMPLETE 벽시계) ≥ 0.45h면 이어서 냄(H7 폴더 사본 요청서, requester_dispatch = 자기 dispatch). 합은 남은 쿼터 − 0.1h를 넘지 않음.
- CPU: 빌드·판정 약 1h. 내려받기: 출력 npz 약 3 MB.

## 판정 (결과 전 고정)
정의: 행 i의 어댑터 k 정답 확률 c_k(i) = exp(lp[k, i, y_i]). 판정에 쓰는 행 = 5 어댑터가 모두 끝낸 쿼터의 행.
분할 S(행 → fold 0..4)에 대해 M_S[k, j] = 어댑터 k의 S-fold j 행 c_k 평균.

후보 분할(순서대로 본다):
1. **공식 fold**: `analysis_v4/oof_v4.npz`의 `fold`(ntl_eval.py가 쓰는 것, 540·540·540·539·540).
2. **B0**: v18-H6 sources.md 3장 — `sorted(prompt_id.unique())` → `np.random.RandomState(0).shuffle` → 순번 i % 5.
3. **GK**: sklearn `GroupKFold(5).split(train, groups=prompt_id)`(train.csv 순서) — dhruvtibarewal 글 "GroupKFold by prompt_id".
4. **복원 분할 R**: 프롬프트 p마다 m_k(p) = 어댑터 k의 p 행 c_k 평균, h(p) = argmin_k m_k(p), 여유 g(p) = (둘째로 낮은 m) − (가장 낮은 m). R(p) = h(p).

분할 S가 "맞음"의 조건(모두):
- (a) 짝짓기: fold j마다 argmin_k M_S[k, j]가 서로 다른 어댑터(5개 일대일).
- (b) 차이: 짝 (k, j)마다 M_S[k, j] ≤ min_{j′≠j} M_S[k, j′] − **0.10**.
- (c) 순도: 프롬프트 h(p)가 S의 짝과 같은 비율 ≥ **0.95**(150개 중 ≥ 143개). (S = R이면 대신: g(p) ≥ 0.10인 프롬프트 ≥ 95% 이고 어댑터마다 프롬프트 20 ~ 40개.)

판정:
- **PASS(공식 fold)**: 1이 맞음. → q8v5 f_k 출력의 짝 fold 행 = 공식 fold 정직 OOF(`out/v20/H7/q8v5_oof_official.npz`, 로짓 (2699, 18), ntl_eval 꼴).
- **fold 다름 PASS**: 1은 아니고 2 → 3 → 4 순서로 처음 맞는 분할. 그 분할 표(`fold_<이름>.csv`: id, prompt_id, fold)를 남기고, 그 분할의 정직 OOF npz도 남긴다(공식 fold와 다르다는 표시를 파일·result에).
- **FAIL**: 어느 것도 안 맞음. q8v5·ll8v5는 닫힌 그대로.
- **미결(행 부족)**: 끝난 쿼터 < 2(1,350행 미만). 판정 숫자는 적되 PASS로 올리지 않는다.

문턱 근거: fold 어댑터가 학습한 행의 정답 확률은 학습 적합으로 높고(LoRA + 머리), 안 본 행은 OOF 수준(공개 q8v5 정직 OOF BA 약 0.615, v18-H7 survey 15번)이라, 예상 차이는 0.2 이상(추정). 공식 fold 사이 난이도 차이는 OOF BA 기준 fold별 약 ±0.03(native 공개 OOF fold0 0.6259 vs 평균 0.6516)이라 0.10이면 난이도 차이로는 넘지 않는다. 순도 0.95는 다른 분할과 일부만 겹친 경우(공식 vs B0 교차표 최대 칸 162/540 = 30%)가 (b)를 우연히 넘는 것을 막는다.

ll8v5: 돌리지 않는다. 같은 저자·같은 데이터셋·같은 학습 코드라 q8v5 판정을 옮겨 적는다. 이 가정은 result.md에 명시한다(ll8v5를 쓰는 카드는 먼저 ll8v5_f0 한 어댑터로 같은 짝을 확인할 것, 약 0.1h).

## 미리 정한 대조(CPU, 판정과 독립)
`kaushikkaushik/ntl-honest-oof-l24-readers`(2.6 MB, 11-29, 공개 q14v5·q8v5·ll8v5 "정직 OOF"; v18-H7 survey 15번: fold를 정답 로그 확률이 가장 낮은 어댑터로 행마다 복원)를 design 커밋 뒤 받아 본다. 쓰임: (i) 우리 복원 분할·OOF와 행 일치율(참고), (ii) 그 자료에 행별 fold 어댑터 출력이 있으면 우리 커널 출력과 c_k 상관(코드 일치 확인, 참고). 판정은 우리 커널 출력만으로 한다.

## 비교 기준 (R18)
판정 시점의 v 기준 구성 = v20(Av20c, LB 0.729). 이 탐침은 블렌드 Δ를 재지 않는다(진단). PASS면 OOF npz를 `ntl_eval.py`에 단독 BA·fold별 BA로 한 번 넣어 결과에 적는다(참고, 판정 아님).

## 삭제
판정 뒤: 서버에 받은 공개 가중치·캐시는 없음(커널 안에서만 읽음). 대조용 kaushik 자료(약 2.6 MB)는 판정 뒤 지우고 "삭제함" 줄에 적는다. 출력 확률 npz·로그·분할 표는 남김.
