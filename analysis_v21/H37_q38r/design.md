# v21-H37 design: Av734q38 = Av734tp(Av734p20 + H11 TRPRE) + q38r 늦은 칸(낮은 확신 25 % 행만) — 결과 전

**R75 줄**: q38r는 A에 **없는 새 칸**입니다(무게 0이 아니라 칸 없음). A의 27B 칸은 GSQ-27B(`--gsq_share 0.0325`, 셀 27)이고 그대로 둡니다.

**R73 줄**(grep 27B · Run6A · D″ · AS27 · q38r):
- **v19-H2 D″ `a573c2e`: A(Av20c) + 공개 27B Run6A-closest, 확률 몫 0.15, 전 행 → LB 0.727(Av20c −0.002).** 같은 "A 끝에 공개 27B 판독기 섞기" 길이 한 번 닫혔습니다. 이번이 다른 점: (1) Run6A는 fold 0 모델(정직 OOF 없음, 대리 Δ를 못 잼)이었고, q38r는 공개 정직 OOF로 대리 Δ를 잼(v21-H34 `b15b84f`: B 위 +0.0200 [+0.0093, +0.0308], 27B 대역 뒤에도 +0.010); (2) 전 행 4,000(약 1h, V1 창을 먹음) → **낮은 확신 25 % 행만**(약 0.3h, V1 덮개 20 % 지킴); (3) 확률 선형 몫 0.15 → log 확률 더하기(대리와 같은 꼴). D″의 −0.002가 V1 덮개 손실 탓인지 27B 정보 탓인지는 갈라 보지 못했습니다(추정).
- v19-H8 AS27(27B 전 행, 장부 안 듦) 안 냄 `652ecb5`. v21-H34 R3-01 강한 PASS `b15b84f` → S1 05:3x 이 카드.

**R76 줄**: 아래 2장(CPU 관문 둘, 이 커밋 전에 한 것 — 형식 점검이지 성능 결과가 아님).

- 2026-12-13 05:4x KST. T1 v21-H37(task task_3010bedc3a52, dispatch ctx_30e41815baee). 상위 S1.
- 비교 기준(R18): **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 바탕 커널은 Av734tp(`ntl-v21-h11-av734tp` v1 = Av734p20 + TRPRE, H15, 같은 점수 바이트 · 런마다 −0.167h).
- 승인: Kaggle P0 GPU ≤ 0.6h(expq, timeout ≥ 1.5h), 제출 0(요청서만), 서버 CPU 소량. 받기: q38r__full.pt · q38r__stage1.pt 각 436MB(df 85 %, 여유 31GB).

## 1. 외부 자료
| slug | 올린 이 | 라이선스 | 판 | 쓰는 것 |
|---|---|---|---|---|
| Kaggle `siddhantrajhans/name-that-llm-pipeline-weights` | Siddhant Rajhans | Apache-2.0 | 파일 12-12 07:40Z | `q38r__full.pt` sha256 `ec82e95e88ae8eabc6739ae4c744e10f1d5e49065bb82a9f8b337b563220a0f5`(436,056,417 B), `q38r__stage1.pt`(P0 재현 관문용) |
| Kaggle `siddhantrajhans/name-that-llm-pipeline-code` | Siddhant Rajhans | Apache-2.0 | 파일 12-12 07:39Z | `q38r__args.json`, `check_l63_mean.npy`, `oof__q38r4__stage1_on_train.npz`, `infer_lora5.py`(읽기만, 우리 판독기로 옮김) |
| `blkbeansoymilk/ntl-27b-run6a-bundle`(우리, 바이트 사본) | 원본 nischaydnk(NF4 샤드 ×4, Apache-2.0, 11-08) · takasuh168(`base/` config · 토크나이저, 라이선스 표기 없음, Qwen3.8-27B Apache-2.0 파생) | 위 | 12-09 | Qwen3.8-27B NF4 몸통(15.1GB) + config · 토크나이저 |
| 베이스 `Qwen/Qwen3.8-27B` | Qwen | Apache-2.0 | HF rev `37561816`(v19-H2) | 몸통 원본 |

- 우리 데이터셋 `blkbeansoymilk/ntl-v21-h37-q38r-ds`(비공개) 하나에 위 siddhantrajhans 파일 6개 + 우리 `q38r_reader.py` + H11 TRPRE 3파일(`trpre_manifest.json`, `prm_q14v5.npz`, `prm_q8v5.npz`, 바이트 그대로)을 넣습니다. 그래야 입력 수가 **50**에 머뭅니다(Av734tp 49 − trpre-ds 1 + 이 ds 1 + bundle 1; Kaggle 한도 50 추정, v19-H2: 53 거절 · 47 · 48 통과). push가 400이면 S1에 결정 요청(기본값: 무게 0 입력 `josephadamski91/ntl-atlas-qwen3-8b-v1`을 빼고 셀 3 · 6 · 7 입력 점검 목록에서도 뺌 — 셀 13 `atlas_infer` 무게 0 · 바뀐 행 0, H34 design R75 줄).

## 2. R76 CPU 관문 (이 커밋 전, 형식만)
### 2.1 `q38r__full.pt` 열쇠 ↔ `infer_lora5.Clf` — **PASS**
- `torch.load(weights_only=True)` → dict 815열쇠: `lw` (6,), `norms.{0..5}.{weight,bias}` (5120,), `head.weight` (18, 5120) · `head.bias` (18,), LoRA 800(전부 float32, r 16).
- Clf 층 = `sorted({max(1, round(64·f)) for f in (.25,.4,.55,.7,.85)} ∪ {63})` = [16, 26, 35, 45, 54, 63] → norms 6개 일치. 층 63 = `dec[62]` 출력(마지막 층 아님).
- LoRA 자리(열쇠 `bb.base_model.model.layers.N.…lora_{A,B}.default.weight` → 우리 모듈 `model.language_model.layers.N.…`): 64층 모두 mlp gate · up · down(17408); full-attention 16층(3, 7, …, 63 = config `layer_types` full과 같음) q(12288 = 24 × 256 × 2, attn_output_gate) · k · v(1024) · o(in 6144); linear-attention 48층 in_proj_qkv(10240 = 2 × 16 × 128 + 48 × 128) · in_proj_z(6144) · out_proj(in 6144). 모양 전부 config(hidden 5120, inter 17408)와 맞음. lora_B 0 아닌 것 393/400. 비율 α/r = 32/16 = 2.0(infer_lora5 `lora_alpha = 2r`).
### 2.2 베이스 — 그쪽 사본(`check_l63_mean.npy`가 든 폴더)은 공개 안 됨 → 우리 bundle NF4로 대체
- infer_lora5는 bf16 HF 판을 `BitsAndBytesConfig(nf4, double quant, fp16 compute)`로 올림. bundle의 config `quantization_config` = nf4 · double quant · fp16 compute · uint8 저장 → **같은 양자화 설정**. 같은 원본이면 같은 NF4가 나옴(추정, bnb 결정적).
- 토크나이저: bundle(takasuh) `eos_token <|im_end|>`, pad `<|endoftext|>`(248044). q38r args에 eos 없음 → 그쪽 토크나이저의 eos. 그쪽 사본의 eos가 무엇인지 모름 → P0에서 두 후보(im_end · 248044)를 재현 관문으로 고름(K0류 코드 일치 탐침, R55 허용).
- Kaggle 이미지 transformers 5.20.2(H15 env 줄) = bundle config `transformers_version` 5.20.2 → `qwen3_5` 내장. 없으면 lightningv08 `qwen38-offline-linux` 바퀴(이미 A 입력).
- 그 밖: 그쪽 코드는 AutoModel(텍스트) 키 `layers.N`, 우리 bundle은 SeqCls 꼴 `model.language_model.layers.N` → v19-H2 `d27b.load_backbone`(T4 검증된 판: TextOnly · `FusedRMSNormGated = None` · 삼각 해법 gated delta)으로 올리고 언어 모델 몸통만 씀.

## 3. 판독기 `q38r_reader.py` (우리 코드, infer_lora5 `run_member`를 옮김)
- 몸통: d27b `stage_shards`(복사 또는 미리 읽기) · `build_base` · `load_backbone` 그대로. LoRA = float32 forward hook(`out + 2.0 · (x Aᵀ) Bᵀ`), 같은 몸통에서 stage1 ↔ full 바꿔 끼움.
- 토큰: `tok(texts, truncation, max_length=383, add_special_tokens=False)` + [eos], 길이순 배치 16(OOM이면 반), 오른쪽 채움(pad = pad_token_id).
- 풀링: `dec[l-1]` 출력 forward hook, 마스크에서 첫 토큰 뺀 평균(float32). z = Σ softmax(lw)_i · LayerNorm_i(pool_l_i) → head → log_softmax(라벨 알파벳 순).
- 출력 npz: ids, labels, lp (n, 18), scored (n,), rec.

## 4. Kaggle P0 (`kernel_p0/`, GPU ≤ 0.6h, timeout 1.5h)
1. 올리기(시간 load_s).
2. **재현 관문 R**: stage1 LoRA로 train 32행(`train.sample(32, random_state=1)`, 그쪽 probe 행과 같음)을 eos 두 후보로 점수 → 공개 `oof__q38r4__stage1_on_train.npz` lp와 argmax 일치 · max|Δlp| 중앙값. 일치가 높은 eos를 고름.
3. **check_l63 대조 C**: 고른 eos로 train 앞 4행(csv 순)과 32행 중 앞 4행의 층 63 풀링(LoRA 끔 · stage1 · full 세 판)을 `check_l63_mean.npy` (4, 5120) 각 행과 cosine. 최고 cos 기록.
4. **probe P**: full LoRA로 같은 32행 정확도(그쪽 관문; full 모델은 train을 봤음).
5. **시간 T**: full로 train 1,000행(32행 밖, `random_state=2`) 점수 → s/행(배치 16). 이 점수는 학습 안 점수라 평가에 안 씀.

**P0 PASS(결과 전 고정)** = R 일치 ≥ 0.90(32행 중 ≥ 29) ∧ P 정확도 ≥ 0.5 ∧ C(최고 cos ≥ 0.99, 또는 모든 후보 < 0.9면 "입력 불명 · R로 갈음"으로 기록 — 0.9 ~ 0.99면 FAIL) ∧ **load_s + 1,000 × s/행 ≤ 1,584 s(0.44h)**.
- R FAIL(두 eos 모두 < 0.90) = **베이스 관문 FAIL** → B안(6장).
- T만 FAIL → 25 % 대신 덮개 20 %가 허락하는 행 수로 줄인 판(같은 규칙, 몫 같음)을 S1에 결정 요청(기본값: 내지 않음).

## 5. 빌드 Av734q38 (P0 PASS 뒤, `make_h37.py`)
- 바탕 = H15 `kernel_Av734tp` 노트북(sha 확인). 바뀌는 것: (a) 메타 입력 trpre-ds → `ntl-v21-h37-q38r-ds`, + `ntl-27b-run6a-bundle`; (b) 셀 3 · 6 · 7 입력 점검 목록에 둘 더함(있으면); (c) **셀 28과 29 사이에 새 셀 하나**(`if not FAST_COMMIT:`), FAST_COMMIT 길에는 판독기 import · 열쇠 점검만.
- 새 셀:
  1. `FINAL_LOGITS`(셀 27 S10 log 확률) 읽음 → 1 · 2위 차가 작은 **25 %** 행(n_sel = ceil(0.25 · n)).
  2. 가드: 경과 h > `Q38R_START_MAX_H` = 8.8 − 1.825 − est_h(est_h = 1.1 × (load_s + n_sel · s/행)/3600, P0 실측)이면 건너뜀. 하위 프로세스 timeout = (8.8 − 1.825)h − 경과. 실패 · 시간 넘음 · NaN이면 A 그대로("Q38R SKIPPED").
  3. `FINAL_LOGITS[sel] += w_A · lp_q38r[sel]` → 다시 저장, OUT = argmax로 다시 씀(V1 이후 단계는 그대로 이 S10 점수를 읽음).
  4. **R54 가드**: 고른 행 중 argmax가 바뀐 비율 c > max(1.5 · c_proxy, c_proxy + 0.05)면 w_A를 반으로 한 번만(온도 하나). q38r과 A의 일치율 · c · 최종 w 기록.
- **w_A 정하는 규칙(결과 전)**: A의 S10은 log(확률) 한 단위인데 대리 B는 여러 몫의 합이라 눈금이 다름. 대리에서 Bn = log_softmax(B / T*)(T* = 2,699행 NLL 최소, 격자 1 ~ 8 · 0.25)로 맞춘 뒤, Bn의 낮은 확신 25 % 행에서 q38r 몫을 nested(격자 0 ~ 1.5 · 0.05)로 고르고 fold 몫의 **중앙값**을 w_A로 씀. 같은 판에서 c_proxy(고른 행 중 바뀐 비율)를 셈. 결과(`weight_h37.py` 로그)는 이 커밋 뒤 한 번만 재고 고치지 않음.
- 점검(push 전 모두 PASS): 바탕 sha, 바뀐 셀이 위 셋뿐, 새 셀 compile, 가짜 FINAL_LOGITS(무작위 4,000 × 18) · 가짜 판독기 출력으로 셀 실행 → 25 % 행만 바뀜 · 가드 길 · R54 길, 메타 입력 50개, expq.validate 0.
- 커밋 런(FAST_COMMIT, expq kaggle_kernel) → done_marker pool 245,586 + 새 셀 smoke 줄 → 제출 요청서 `req/submit_av734q38.json`(S1 결정).

## 6. 판정
- **LB 문턱(결과 전, S1 지시)**: **≥ 0.736 채택 · > 0.734(0.735)면 v22 · ≤ 0.732 닫음** · 0.733 ~ 0.734 묶음.
- 기대(H34 result 4장, 추정): E ≈ +0.004 ~ +0.006, p ≈ 0.35.
- **B안(베이스 관문 FAIL)**: q14_seth(Qwen3-14B-Base, A 입력에 있음; set 판독기, 그룹 = A의 `qwen_groups` 결과)로 같은 꼴(25 % 행, 같은 w 규칙, 같은 가드). R1-04의 Gemini 조건 FAIL(H34: −0.0133 < +0.03)은 알고 진행(S1 지시). 대리 25 % 판 +0.0126.

## 7. 삭제 계획
- 서버 `out/v21/H37/dl/w/*.pt`(872MB)는 데이터셋 올린 뒤 판정 입력이 나오면 지움(Kaggle 데이터셋에 남음). 커널 출력은 남김.

## 덧붙임 1 (06:5x, S1 지시, 결과 전): R3b-01 둘째 27B `q27b_p2x` 정직 OOF — H34 틀, CPU
- 자료: HF 데이터셋 `halley1812/name-that-llm-artifacts`(올린 이 halley1812, **라이선스 표기 없음 → 기록하고 비공개 사용만**, commit `9c28e46e3604cf210ae9bdf70136a4088192ca42`, 11-21) `artifacts/models/q27b_p2x/oof_logp.npy`(194,456 B, 2,699 × 18, 라벨 순서 = `full/meta.json` labels, 베이스 `greghavens/Qwen3.8-27B-bnb-4bit` 48층, eos 248046).
- 관문: 단독 BA가 카드 값 0.6042 ± 0.002(행 = train.csv 순, 라벨 = meta 순)가 아니면 멈춤.
- ① B 위 nested(격자 0 ~ 2 · 0.1) ② **B + q38r4(nested) 위 nested** ③ ②를 B의 낮은 확신 25 % 행에만. `judge_h20.paired`.
- **판정**: ② Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0 → "짝"(q38r 칸에 함께, 같은 베이스 · 어댑터만 바꿈 — 단 베이스가 48층 bnb-4bit라 R76 다시); ①만 통과 → "q38r FAIL 때의 대체"; 둘 다 아니면 FAIL. ③은 장부용 참고.

## 덧붙임 2 (07:0x, S1 지시, 결과 전): R76 베이스 관문에 R3b-03 · R3b-05 반영
- **R3b-03 베이스 후보** `lightningv08/ntl-olmo2-native24-final-inference-assets` 안 `name-that-llm-artifacts/qwen38-27b-nf4/`(Apache-2.0 LICENSE 동봉, 원 출처 `greghavens/Qwen3.8-27B-bnb-4bit` rev `26157380225e`(카드 값), 7 샤드 19.4 GB, `Qwen3_5ForConditionalGeneration` · visual · mtp 포함, NF4 · double quant · compute bf16, 키 `model.language_model.*` 3,330개). A와 P0 커널에 **이미 붙어 있음**(입력 +0).
  - 확인 방법: P0에 정보용(관문 아님) `B76` 칸 — 우리 번들(nischaydnk) 샤드와 층 0 · 3 · 31 · 62 · 63 + embed/norm의 language_model 텐서를 dtype · 모양 · 바이트 sha256으로 대조. 로컬 가짜 샤드 시험 같음/다름 둘 다 맞음.
  - 쓰임: 이번 빌드는 입력 50이 이미 맞아 **번들을 그대로 씀**(P0가 잰 길). `B76 = byte-equal`이면 다음 판(v22)에서 번들 입력을 빼고 이 판으로 바꿀 수 있음(입력 −1), `different`면 이 판은 q38r 베이스로 쓰지 않음(어댑터가 nischaydnk 양자화 위에서 재현됐는지만 R로 봄).
  - `qwen38-nf4-119899-final`(무절단 64층) · `qwen38-27b-lora-tail8`은 다른 저자 판독기 — 이번 H37 범위 밖(새 멤버 = 별도 가설).
- **R3b-05 `rusalmighty/qwen-3-8-27b-salsa-calibration-adapter-for-ntl-v0`** (Kaggle Models, v3, 2026-10-27, Apache-2.0(카드 값), 파일 3개: DATA_SOURCES.md 3,077 B · adapter_config.json 1,224 B · adapter_model.safetensors 1,740,746,608 B). CLI가 낱 파일 받기를 못 해(전체 1.74 GB 묶음만) 서버 디스크 88 %에서 받지 않음 → **이번 빌드에 넣지 않음**. 정직 OOF가 없어 판정 길(외부 패널 또는 holdout)이 따로 필요하고, 어댑터 크기(1.74 GB ≫ q38r 0.44 GB)로 보아 대상 모듈 · 머리가 다를 수 있음(추정). 별도 가설로 S1에게 넘김.

## 덧붙임 3 (07:5x, S1 07:4x 지시 · 고침, 결과 전): P0 관문을 Kaggle T4 1장(16GB)으로
- 까닭: T4×2(NvidiaTeslaT4) 칸이 04:55부터 안 남. machine_shape NvidiaTeslaP100을 넣으면 지금은 **T4 1장 16GB** 세션이 나옴(S1 p100probe1 로그 'GPU 0: Tesla T4'). T4×2 판 P0 커널은 S1이 지움. PC판 요청은 이것으로 바뀜(`run_pc37.sh`는 남겨 둠, 안 띄움). 커널 첫머리에 `nvidia-smi -L` · torch · bnb 판과 실제 GPU를 기록.
- 몸: 27B NF4 통째(14.1 GiB) + LoRA fp32 0.6 GB + 활성값은 16GB 1장에 빠듯 → **두 토막**(층 0~31 + embed, 층 32~63; `q38r_split.py`, 토막 사이 출력을 inputs_embeds로 넘김). CPU 시험 `logs/test_split.log`: 작은 무작위 Qwen3.5 64층에서 토막 판 = 통째 판(|Δlp| 0, 층 63 풀링 1e-6, 배치 1 = 4). 베이스는 지금과 같은 번들(nischaydnk NF4) — Kaggle 빌드와 같은 바이트.
- 커널 첫머리 환경 점검: fp16 matmul · bnb NF4 Linear4bit · qwen3_5 import. 못 하면 "환경 FAIL"로 끝내고 status(관문 판정 아님).
- 관문(앞 4장 그대로): R 일치 ≥ 0.90 ∧ P ≥ 0.5 ∧ C(≥ 0.99 PASS, 모두 < 0.9 입력 불명, 0.9~0.99 FAIL).
- **T(결과 전 고정 환산)**: T4 1장에서 train 200행(32행 밖, random_state=2)을 full LoRA로 잰 GPU 시간(토막 둘의 forward 합, 올리기 뺌)/행 = s₁. 채점의 T4×2는 층을 두 장에 나눈 차례 실행(병렬 아님)이라 **T4×2 s/행 = s₁**(장 사이 옮김은 작음, 추정). 올리기는 600 s로 가정(추정, 보수; 통째 2장 올리기는 이 커널에서 못 잼). T 통과 = 600 + 1,000 × s₁ ≤ 1,584 s(⇔ s₁ ≤ 0.984). LoRA 끔 시간 · 비율 · 토막 올리기 시간은 기록만. T만 FAIL이면 앞 4장대로 S1 결정 요청.
- 빌드의 est_h는 s₁과 600 s를 씀(셀의 시간 가드 · 하위 프로세스 timeout · 실패 시 A 그대로는 그대로).

## 덧붙임 4 (08:2x, PC 관문 결과 뒤 · 빌드 전): 빌드 베이스를 PC에서 검증된 바이트로
- 판정 입력(PC, `out/v21/H37/pc/p0_pc.json`, run_pc37 28a8a59): R 일치 1.000(eos 248046) ∧ P 0.969 ∧ C PASS(LoRA 끔 cos ≥ 0.9997) → **관문 R · C · P PASS**(S1: 먼저 나온 관문 결과로 판정). 이 바이트는 greghavens rev `26157380225e`(sha256 = HF lfs oid 7개) — A에 이미 붙은 `lightningv08/…/name-that-llm-artifacts/qwen38-27b-nf4`와 같은 판·같은 크기.
- **빌드 베이스 = lightningv08 qwen38-27b-nf4**(번들 대신). 까닭: 관문을 통과한 것은 이 바이트이고, 번들(nischaydnk)은 한 번도 재현을 잰 적이 없음. 입력 `blkbeansoymilk/ntl-27b-run6a-bundle`는 빼서 입력 49. 설정 = 번들의 seq-cls config(fp16 compute, PC와 같음, 우리 ds에 `bundle_config.json`으로 넣음), 토크나이저 = lightningv08 폴더.
- 올리기: language_model 키만 로컬 디스크로 바이트 복사(PC와 같은 `write_half`, 64층 한 토막) → 두 T4에 층 0~29 / 30~63. 디스크가 모자라면 붙은 샤드를 symlink하고 visual · mtp · lm_head를 unexpected로 허용(CPU 시험: LM 무게 그대로 올라감), score.weight 없음 허용.
- est: s/행 = t41(T4 1장, 번들 바이트, LM 15.1 GB로 같은 크기) s₁이 있으면 그것, 없으면 K2 0.86 s/행(추정, 보수); 올리기 600 s(추정). 셀의 시간 가드 · timeout · 실패 시 A 그대로는 그대로. T 문턱(≤ 1,584 s)은 t41이 나오면 기록하고, FAIL이면 앞 4장대로 S1 결정 요청.
- 나머지(25 % 행, w_A 1.2, c_proxy 0.4119, R54 가드, LB 문턱)는 그대로.
