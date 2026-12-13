# v21-H56 design: Av734kim = INT4 GLM V1 + Kimi-K3 단계 빌드 (결과 전)

- 2026-12-13 11:4x KST. T1 v21-H56(task_5680281b46a2, dispatch ctx_e7f55469e569). 상위 S1(ctx_e33261833b1a). 스펙 `out/orchestration/spec_T1_v21_H56.md`.
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**. 바탕 두 판(R48: q38r LB 59782111이 아직 채점 중이므로 그 판 없이 지은 판도 함께): **B안 `Av734tpkim` = Av734tp(H15, LB 0.734 = 같은 출력) 바탕**, **A안 `Av734q38kim` = Av734q38(H37, 제출 59782111 채점 중) 바탕**. q38r LB가 > 0.734면 A안, 아니면 B안을 S1이 고름.
- 승인: 서버 CPU 2h(`nice -n 10`), 받기 ≤ 2GB, GPU 0(빌드만), 제출 0. push · 제출은 S1.

## 0. 규칙 줄

- **R75**: 이 판이 바꾸는 A 단계는 V1(무게 켜짐: `--hybrid-alpha 0.50` · `--max-cover 0.40`, 실효 덮개 0.243, v21-H36 design 첫 줄)과 새 Kimi 단계(A에는 없음, 무게 0 · 바뀐 행 0 → 새 칸)입니다.
- **R73 grep**(hypotheses_v20 · v21, `kimi` · `int4` · `INT4`): v21-H35 P0 끝(합친 B안 PASS, 이 카드의 근거), v21-H36 "묶음 후보 + 시간 카드"(빌드 없음), v21-H41 kirilltym V27 통째 사본(빌드 PASS, 제출 없음; 우리 노드에서 Kimi 문이 안 열림 — 이 카드는 그 문을 시간 예약으로 엶), v19-H4 Kimi Q1 GGUF 닫힘(다른 길). **"Av734 사본 + INT4 V1 + Kimi 단계" 빌드는 닫힌 적 없음.**
- **R76**: GLM INT4 저장소(v21-H36 4장 PASS) · Kimi INT3 저장소(v21-H35 2장 PASS, v21-H41 35/35)는 앞 카드 표를 씁니다. 이번에 새로 본 것은 **Flash INT4 저장소**입니다(1.1).
- **R80**: push 전 CPU dry-run 로그를 이 디렉터리 `logs/dryrun_h56.log`에 붙입니다(6장).

### 0.1 Flash INT4는 이번 빌드에 넣지 않음 (R76, 결과 전 사실 확인)

`rameshln/ntl-glm53-flash-int4-store` 3 instance의 작은 파일 · 머리만 받았습니다(`r76_flash_fetch.py`, 99,650 B, `logs/r76_flash_fetch.log`, `out/v21/H56/ext/flash_meta/`).
- `ntl_store.json`: `arch glm5_next`, 45층, group 64 · bits 4, source `zai-org/GLM-5.3-Flash` rev `46a050be…`, prefix `model.language_model.`.
- 층 머리(layer_000 · 003 · 044): `attn_hc.{base,fn,scale}` · `ffn_hc.*`(**mHC 하이퍼커넥션**), `self_attn.{b_proj, conv1d, forget_gate.*, g_a_proj, g_b_proj, q/k/v_proj, o_norm}`(**KDA 선형 어텐션**), DSA 층은 MLA(`kv_a_proj_with_mqa` · `q_a/b_proj`, qk_rope 0) + indexer(`index_kpool_compress_*`). 전문가 꼴(`::q` U8 · `::scale` F16 · `::zp` U8, E 288)만 GLM-5.3 저장소와 같습니다.
- `glm_reader.py`(siddhant · kirilltym)는 `glm_moe_dsa`(MLA + 일반 잔차)만 계산합니다. KDA · mHC가 없습니다. **Flash용 PyTorch 판독기는 공개된 것이 없습니다**(R1 2차 카드 3도 "siddhant 코드에만 있음"이라 적었으나, siddhant 코드의 Flash는 IQ3 GGUF `score_stream` 경로). 새 아키텍처 판독기를 쓰면 GPU 없이 수치를 확인할 길이 없습니다(가중치 172GB, 받기 한도 2GB).
- 그래서 **이 빌드의 V1 = GLM-5.3 INT4 층 스트림 + Flash IQ3 512토큰(같은 토큰 열, `--locked-tokens`)** 입니다. v21-H36 P0 · v21-H35 합친 대리(`int4_at_c`)가 잰 꼴과 같습니다. 장부(3장)는 Flash INT4 없이 셉니다.

## 1. 가설 · 바꾸는 요소

- **가설 한 줄**: A(사본)의 V1을 kirilltym V27 `--streamed` 경로(GLM-5.3 INT4 512토큰 + Flash IQ3 같은 토큰)로 바꾸고, V1 뒤 · CLM 앞에 Kimi-K3 INT3 한 패스(GLM INT4 패스에 Kimi 후보 기준 우도를 얹음)를 넣으면 LB가 0.734보다 오른다(대리: v21-H35 B안 합친 Δ +0.0171, A_w 위).
- **바꾸는 요소(R51 · R52)**: V1 판독기와 Kimi 단계 하나. 둘 다 공개 레시피(kirilltym V27, Apache-2.0)를 **고르기 규칙까지** 옮깁니다(GLM 질량 순 큐 · shared_priority · Kimi 후보 = rank ≤ 3 ∧ 차 < 2 · 덧 후보 차 < 1 · top-2 + Kimi 도전자 · 활자 금지 · 바뀐 행 ≤ 25 % / 8 % 가드). S10 · APEX · CLM · 채점 셀은 바이트 그대로.
- 옮기며 바꾸는 것(우리 노드 시간 때문, 목록 전부):
  1. `v1_stage.py` = V27 판(= A `prefix_variant_stage.py` + `--streamed` 분기, AST 비교로 다른 곳 없음 확인 → `logs/make_h56.log`). A 셀 32 호출에 `--streamed`만 더하고 α 0.50 · 덮개 상한 0.40 · ramp는 A 그대로.
  2. `paired_reader.py`: V27의 Kimi 공유 문턱 `left() ≥ 10,600 s`(우리 노드 V1 시작 때 약 8,160 s라 늘 닫힘)를 **R43 덮개 가드**로 바꿈 — Kimi 예약 `KIMI_RES = 2,700 s`를 빼고도 V1 큐가 시험의 20 % 이상이면 공유 켜고 예약, 아니면 공유 끄고 예약 0(Kimi 건너뜀, V1은 전체 창).
  3. `kimi_plan.py`: `PROBE_SECONDS 3,000 → 2,000`, `FULL_SECONDS 4,000 → 2,700`(v21-H35 P0 실측 한 패스 2,190 s · 단계 2,217 s, 86,688토큰; 층 69까지만 ≈ 0.75 × 2,190), Kimi 융합 json을 **우리 것**(`kint3_fusion_h56.json`, 같은 열 · 같은 형식, W는 R78 바탕에서 맞춤, 2장)으로. 공개 L69 probe(0.10)는 그대로.
  4. `kimi_apply.py`: Kimi 창 끝 `9h − 30분` → **`NB_T0 + 8.8h`**(A의 V1 마감과 같음 → CLM이 받는 시간은 A와 같음).
  5. 새 Kimi 셀(V27 셀 71 꼴)은 A의 APEX 셀(34) 뒤 · CLM 앞. `validate_submission`은 셀 안에서 A 채점 셀과 같은 점검으로 정의.
- **시간 가드(A 그대로로 떨어지는 길)**: INT4 경로 예외 → V27 `use_iq3_fallback`(A의 IQ3 V1 그대로, 남은 시간 안에서). Kimi는 문(시간 · 후보 ≥ 24 · 입력 sha) 하나라도 안 맞거나, 일꾼 시간 초과 · 예외 · 가드에 걸리면 앞 파일 그대로. Kimi 일꾼 `stop = min(start + 5,000 s, NB_T0 + 8.8h)`에서 죽임.

## 2. R78 대리 — A 눈금 바탕에서 합친 판 Δ 다시 재기 (`proxy_h56.py`)

- **바탕**: `analysis_v21/H54_cqerr/cq_base.load()` — **Bn** = log_softmax(B/3)(BA 0.7109), **Cq** = Bn + 1.2·q38r4·[Bn 1·2위 차 낮은 25 %](BA 0.7302). B안 빌드의 주 바탕은 Bn, A안 빌드의 주 바탕은 Cq(R78: q38 채택 뒤 Cq). 둘 다 적습니다. H35 judge의 A_w 값은 참고로만.
- **V1 팔(A V1 갱신 식 그대로, v21-H36 `p0_int4.v1_update`: α 0.50 · W 1.5 · ramp · 마진 항)**: 행 순서 = 그 바탕의 GLM 두 열 질량 순. `p0_ll18.npz`의 PB-115 OOF 18열.
  - X_A = 바탕 + IQ3-A(lumibee 맞춤 · 160토큰 읽기) @ 덮개 0.243(A 지금).
  - X_I = 바탕 + INT4 @ 덮개 **c_kim**(3장 장부가 Kimi 예약 때 내는 계획 덮개, B안 nominal; 라벨 안 봄). 참고: X_I @ 0.3272(예약 없음).
  - 한계: Bn은 PB-115 머리(lumibee mt_lr)를 이미 모든 행에 담고 있어 V1 갱신이 겹쳐 들어갑니다(두 팔 모두 같은 겹침, 차이만 봄).
- **Kimi 팔(V27 규칙 그대로)**: `kimi_plan.decision_scores(refined = 바탕, base = 바탕, posterior = V1 뒤)` → `locked` · 점수, `kimi_plan.candidates` → 큐 · contrast 행. 읽은 행 = v21-H35 P0가 읽은 584행 ∩ 큐(못 읽은 큐 행은 그대로 → 보수적). 특징 F1 = [Kimi mean, Kimi tail(t ≥ 16), GLM INT4 mean, GLM tail(t ≥ 32 근사; 공개 표에 t ≥ 16 열 없음)].
  - **KN(정직, 판정에 씀)**: fold j contrast 행의 W = fold ≠ j contrast 행에서 `judge_h35.fit_offset`(lam 0.003, 표준화도 그 행으로). `kimi_plan.update`(top-2 + Kimi 도전자, 활자 금지, GLM 잠금)로 적용, probe 0. 바뀐 행 > 25 % · 8 % 가드면 바뀜 0.
  - KB(빌드 꼴, 참고 · in-sample 낙관): W = contrast 행 전부로 한 번 맞춘 값(= `kint3_fusion_h56.json`), 공개 probe 0.10.
- **비교(J.paired, prompt 묶음 bootstrap 2,000, f · 2 SD)**: 주 = **합친(X_I @ c_kim + KN) − X_A**. 단독 = INT4만(X_I − X_A), Kimi만(X_A + KN − X_A).
- **판정 문턱(결과 전, 바탕마다)**:
  - **PASS(빌드 그대로 제출 권고)**: 합친 Δ ≥ 2 SD ∧ 95 % 아래 > 0. **R81**: 합친 Δ ≥ +0.010이면 그날 첫 제출 칸 예약 권고.
  - **묶음**: 0 < Δ < 2 SD → 빌드는 준비 상태로 두고 R74(기대 LB Δ < 0.002면 단독 탐침 안 냄)로 S1 판단.
  - **FAIL**: Δ ≤ 0 → 제출 권고 안 함(빌드는 남김).
  - R74 참고 줄: 합친 Δ ≥ max(단독 둘) + 2 SD 여부(둘 다 같은 판에 들어가므로 판정 밖, 기록만).
- 장부가 A안(q38r 돎)에서 Kimi를 건너뛰는 판이면, A안 대리는 "INT4만" 줄이 주 값입니다(3장 표로 정함).

## 3. R43 9h 장부 (`ledger_h56.py`, 라벨 안 씀)

- 시험 행 N_te = 4,053(A 985글 / 0.243), train 길이 분포(`pb_train_int4_d9.parquet` `glm53:n_tok`, 512 캡)를 Bn GLM 질량 순으로 늘려 씀(v21-H36 `ledger` 식).
- V1 INT4(V27 상수): `STREAM_PLAN` 1,450 s(184,000 position 한 패스) + `FIT_RESERVE` 145 s + Flash IQ3 512 = 1.25 × (638.4 + 0.01172 × Σ(n + 29)), `GPT_RESERVE` 960 s(V27 그대로 남김). 큐 상한 0.40.
- Kimi: 한 패스 2,217 s(P0 실측) · 가드 `FULL_SECONDS` 2,700 · `PROBE_SECONDS` 2,000, 창 끝 8.8h. 예약 `KIMI_RES` 2,700 s. 공유 GLM 기준 ≤ 20,000 position(184k 안).
- S10 끝(추정): B안 6.533h(Av734tp, v21-H37 result 3장) · 느린 노드 6.70h. A안 = 그 + q38r 칸 {건너뜀 0, 0.289h, 0.38h}(v21-H49 장부 값).
- 칸마다: V1 시작 · 계획 덮개(예약 있음/없음) · R43 가드(≥ 0.20) · V1 끝 · Kimi 남는 시간 · Kimi 모드(full / probe / 건너뜀) · CLM 시작(≤ 8.8h면 A와 같음).
- **V1 덮개 ≥ 20 %**: 가드가 코드에 있으므로(1장 2번) 어떤 칸도 20 % 아래로 Kimi를 넣지 않습니다. c_kim = B안 nominal 칸의 예약 덮개.

## 4. 입력 ≤ 50 (죽은 입력 빼기)

- 더함: `rameshln/ntl-glm53-int4-store` 6 instance(`int4-g64-p1..p6` 판 1), `andy2709/kimi-k3-int3-t4` 8 instance(p0–p6 판 1, p7 판 2), `siddhantrajhans/name-that-llm-pipeline-code`(pb_train_int4_d9 · glm_prefix_ids · kimi_prefix), `siddhantrajhans/name-that-llm-pipeline-weights`(kprobe_d9_69_c01) = **+16**. 코드 · 우리 Kimi json은 `%%writefile` 셀(입력 +0).
- 빼기(코드가 읽지 않음 — 근거: A 셀 25 `comp_stack.py`는 쓰기만 하고 실행되지 않음(`COMP_SEC 0.0`, `--comp_w 0.0`), ATLAS는 `--atlas_dir` 없이 off, 같은 S10 경로를 쓰는 kirilltym V27은 데이터셋 9 · 노트북 1 · 모델 6만 씀(v21-H41)):
  - 데이터셋 8: `josephadamski91/ntl-atlas-qwen3-8b-v1`, `seyitkaangunes/ntl-extra-api-passages`, `abdullah1afify/ntl-generations`, `dophuchung/ntl-proxy-generations`, `lucasboesen/ntl-free-proxy-generations`, `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head`, `pjmathematician/ultrabert-380m-ntl`, `prvsiyan/prvsiyans-extended-name-that-llm-dataset`.
  - 노트북 9: `lucasboesen/name-that-llm-{glm4-9b-trunc25, extract-encoders2, electra-large-weights, desklib-weights, train-lora24-s7, train-tokattn, train-tokattn2}`, `vnton37nguyn/ntl-train-lora-qwen25-instyle`, `estopadilla/ntl-glm-likelihood-train`(V1 바이너리는 `ntl-glm-prefix-ab`).
  - 모델 3: `qwen-lm/qwen-3/Transformers/8b/1`, `qwen-lm/qwen-3/Transformers/14b/1`, `qwen-lm/qwen2.5/Transformers/7b/1`(`model_dir`이 `8b-base` · `14b-base` · `qwen2.5 14b`만 찾음).
  - = **−20**. 남기는 것(V27에는 없으나 A가 읽거나 확신 없음): open-pool-v20(assert 셀), nlm-matched-clean, ntl-q14-lora(셀 9 `first` assert), nlm-offline-wheels(bitsandbytes), nlm-l24-adapters(v1) · nlm-enc-v5 · two-stage 둘 · spectral · svc-prefit · qwen35-9b(같은 이름 파일 중복이면 glob 첫 결과가 바뀔 수 있어 건드리지 않음), IQ3 GLM-5.3 조각 2(INT4 실패 때 A 경로).
- 셈: B안 49 + 16 − 20 = **45**, A안 같은 셈(q38r-ds가 trpre-ds 자리) **45**. 셀 3 · 6 · 7의 입력 목록도 같이 고침.

## 5. 빌드 (`make_h56.py`)

- 바탕 ipynb sha 기록 · 확인(B안 Av734tp `1a7a4139…`, A안 Av734q38 `d0724c3e…`).
- 바뀌는 셀: 3 · 6 · 7(입력 목록), V1 설정 셀(A 31/32: tar payload는 그대로 풀고 그 위에 V27 파일 `v1_stage.py` · `run_pipeline.py`(`--locked-tokens`) · `glm_reader.py` · `stream_author.py` · `paired_reader.py` · `kimi_plan.py`를 덮어씀, `V1_ENV`에 `NTL_KIMI` · `NTL_ORIGINAL_LIBS` · `NTL_KIMI_RES`), V1 실행 셀(`--streamed`), 새 셀: `%%writefile` V27 모듈(kimi_reader · kimi_worker · kimi_apply · 위 파일들 · `kint3_fusion_h56.json`), Kimi 실행 셀(APEX 뒤). 다른 셀 바이트 그대로(점검).
- ipynb `metadata.kaggle` 5열쇠 판, kernel-metadata에 docker_image 없음, machine_shape NvidiaTeslaT4(T4×2), pool 판 20 assert 셀 그대로.

## 6. CPU 점검 · R80 dry-run (`dryrun_h56.py`, 결과는 `logs/dryrun_h56.log`)

- **환경**: 서버 torch venv(`out/venv_torch/venv/bin/python`)로 새 모듈 모두 import(torch · transformers · tokenizers · safetensors · numpy · pandas · sklearn · lightgbm). tiktoken은 서버에 없음 → Kimi `Tok`은 Kaggle 이미지 몫(v21-H35 P0 커널에서 `tokenizer tiktoken`으로 돎).
- **가짜 /kaggle/input**: 실제 저장소 파일 목록 · 크기로 만든 희소 파일(본문 0바이트) + 실제 작은 파일(GLM INT4 tokenizer · 머리, Kimi manifest · config · tiktoken · 94조각 머리, siddhant 코드 · probe). 
  1. **locate**: `paired_reader.assets()`(6 root · 78층 + top · tokenizer sha · DIGESTS), `kimi_plan.verify_inputs()`(manifest sha 8 · 94조각 크기 · config · tiktoken sha · ARTIFACTS sha).
  2. **열쇠 읽기**: `glm_reader.Store`(79 머리) → 층마다 `layer_plan`이 찾는 열쇠가 모두 있음; `kimi_reader.Store`(94 머리) → 93층 열쇠.
  3. **V1 `--streamed` 끝까지**: 실제 train.csv · `pb_train_int4_d9.parquet` · 실제 GLM tokenizer로 `prepare()`(토큰 수 = 표의 n_tok), 가짜 test 4,000행(train 글) · 가짜 FINAL_LOGITS, `stream_author` · Flash `run_pipeline`만 가짜(같은 토큰 · 같은 꼴 점수 npz). → paired_matrix · PB-115 맞춤 · 갱신 · OUT · prefix-votes · `kimi_reference.npz`.
  4. **가드 길**: (a) R43 가드 통과 → 공유 켜짐 · 예약, (b) 시간 부족 → 공유 꺼짐 · 예약 0, (c) INT4 예외 → `use_iq3_fallback` 표시, (d) Kimi 일꾼 가짜 결과로 `kimi_apply.run` → 바뀐 행이 큐 안 · 잠금 행 안 바뀜, (e) 가드 초과 · 시간 부족 · 일꾼 실패 → OUT 바이트 그대로.
  5. 노트북: 바뀐 셀 compile, 바뀌지 않은 셀 바이트 같음, 입력 45 · expq.validate 0.
- push 전 모두 PASS여야 요청서를 씀.

## 7. 요청서 · LB 문턱 (결과 전)

- FAST_COMMIT 요청서 `req/av734tpkim.json` · `req/av734q38kim.json`(T4×2, **timeout 4h**, requester T1 v21-H56 ctx_e7f55469e569), 제출 요청서 `req/submit_*.json`(`s1_decision` true).
- **LB 문턱**: **≥ 0.736 채택 · > 0.734(0.735)면 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음.**
- **R83(≤ −2 × 잡음 = ≤ 0.730일 때의 다음 수)**: A의 "V1 판독기를 바꿔도 PB-115 머리(lumibee 160토큰 맞춤 상수 W 1.5 · entropy_ref 0.5692)의 눈금이 맞다"는 가정이 같은 방향입니다 → 다음 수는 Kimi 끈 INT4만 판(`USE_KIMI=0` 같은 바이트) 한 번으로 V1 · Kimi 몫을 가름.

## 8. 외부 자료 (slug · 올린 이 · 라이선스 · 판)

| slug | 올린 이 | 라이선스 | 판 | 쓰는 곳 |
|---|---|---|---|---|
| `kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets` V27 코드(v21-H41 `nbfiles/`) | Kirill Tymchishin | Apache-2.0 | run 381952214 | v1_stage · paired_reader · glm_reader · stream_author · run_pipeline · kimi_plan · kimi_reader · kimi_worker · kimi_apply(바꾼 곳 1장) |
| `rameshln/ntl-glm53-int4-store` int4-g64-p1..p6 | Ramesh Arvind | GLM-5.3 License(v21-H36) | 판 1 | GLM INT4 가중치 |
| `andy2709/kimi-k3-int3-t4` int3-t4-p0..p7 | NguyenThanhNhan | Kimi K3 License | p0–p6 판 1, p7 판 2 | Kimi INT3 가중치 |
| `siddhantrajhans/name-that-llm-pipeline-code` | Siddhant Rajhans | Apache-2.0 | 12-12 v1 | pb_train_int4_d9.parquet(472a3a7b…) · glm_prefix_ids.txt · kimi_prefix.txt |
| `siddhantrajhans/name-that-llm-pipeline-weights` 중 kprobe_d9_69_c01.npz | 같음 | Apache-2.0 | 12-12 v1 | 공개 L69 probe(0.10) |
| (넣지 않음) `rameshln/ntl-glm53-flash-int4-store` | Ramesh Arvind | MIT | 판 1 | 0.1장 — 판독기 없음 |

## 9. 삭제 계획
- 가짜 /kaggle/input(희소 파일, 실제 디스크 수 MB) · dry-run 산출물은 점검 뒤 지움. 받은 머리 · 작은 파일(`out/v21/H56/ext/`)은 R76 근거로 남김. 체크포인트 · 캐시 없음.

## 10. 덧붙임 1 (결과 전, 12-13 12:0x — 장부만 돌린 뒤, 대리 돌리기 전; 시간 상수만, 성능 문턱 그대로)

- 장부 첫 실행(`KIMI_RES` 2,700)에서 V27 `paired_read`가 이미 `GPT_RESERVE` 960 s를 남겨 두므로 예약이 겹쳐 Kimi 뒤 약 0.37h가 빔 → **`KIMI_RES` = FULL 2,700 + APEX 120 − GPT_RESERVE 960 = 1,860 s**로 고침(1장 2번 · 3장 값 대체).
- Kimi 기준 공유가 켜지면 GLM 한 패스 184k position 중 ≤ 20,000을 Kimi 후보 기준이 씀(V27 `GLM_POSITIONS_FOR_KIMI`) → 예약 덮개를 164k 상한으로 셈.
- 결과(`logs/ledger_h56.log`): B nominal 덮개 0.3264 → **0.2946**(c_kim), V1 끝 8.00h, Kimi full(남은 2,757 s), Kimi 끝 8.65h ≤ 8.8h. B 느린 노드 0.2349 · Kimi full. **A안에서 q38r이 돌면(0.289 · 0.38h) 예약 덮개 0.09 · 0.06 < 0.20 → 가드가 Kimi를 끔**(V1 0.3264 그대로) → A안 = q38r + INT4만, q38r 건너뛰면 B안과 같음.
