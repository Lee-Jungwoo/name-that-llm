# 실험 12-H10 설계: 계열별 토크나이저 효율 피처로 학습한 LR 분기를 v11 블렌드에 섞기

작성: S2 "실험 설계 v12-H10" (dispatch ctx_26fb9c903335), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 사용자 아이디어(자체 쪽으로 셈).
**실행 전에 쓴 문서입니다. 7장의 판정 기준과 3·4장의 고정값(토크나이저 목록, 피처 목록, C, w)은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 모델은 **자기 계열 토크나이저로 잘게 쪼개지지 않는 글**을 쓰는 경향이 있을 수 있습니다(자기 어휘에 있는 토큰 열을 고르기 쉬움, 추정). 공개 토크나이저 6개로 지문을 토큰화해 만든 **효율 피처 42개**(토크나이저별 36개 + 토크나이저 사이 상대 값 6개)로 학습한 작은 LR 분기를 v11 블렌드에 w = 0.1로 섞으면, 목표 쌍의 혼동이 줄고 **게이트 + Sinkhorn OOF BA**가 오릅니다.
- 바꾸는 요소는 **토크나이저 효율 피처 LR 분기를 블렌드에 더하는 것 하나**입니다. 분기(n-gram v8, LoRA v9, DeBERTa H4), 분기별 온도, 블렌드 비(0.6 / 0.2 / 0.2), 회사 게이트(α gpt 0.75, gemini 0.25, claude 0.5, glm 1.0, C 1.0, 특화 LR 입력은 세 분기 log 확률 그대로), G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 사용자가 함께 낸 (2) 계열별 공개 LM 퍼플렉시티, (3) flash와 원본의 반복·꼬리 차이는 **이 가설에 넣지 않습니다.** 결과를 보고 다음 가설로 정합니다.
- 분기 재학습이 없고 GPU를 쓰지 않습니다. 모델 가중치는 받지 않고 **토크나이저 파일만** 받습니다.
- 섞는 방식은 **블렌드 w**를 고릅니다. "목표 라벨에만 쓰는 게이트"는 고르지 않습니다. 이유: (1) 목표 4쌍이 세 회사 다섯 라벨에 걸쳐 게이트 하나로 묶기 어렵습니다. (2) 같은 세 라벨 게이트는 v12-H7이 이미 시험해 기각됐습니다. (3) v12-H8(같은 틀, w 0.1)과 숫자를 바로 비교할 수 있습니다.

## 2. 목표 쌍, 방향, 근거, 위험

- 목표 쌍(주 목표 4쌍, v11 게이트 뒤 상호 오답, hypotheses_v12.md): gemini-3.7-flash · gemini-3.8-flash(86), glm-5.3 · glm-5.3-flash(70), claude-fable-5 · glm-5.3-flash(57), claude-fable-5 · glm-5.3(58).
- 방향: **다른 방향(새 정보원: 아키텍처/토크나이저).** 이 4쌍에 아래가 모두 효과 없었습니다.

| 시도 | 종류 | 결과 |
|---|---|---|
| v11-H9, v11-H11 | 데이터 양 | 기각 (Δ −0.0028, −0.0022) |
| v11-H4 | 백본 강화 | GPT 쌍만 고침, 4쌍 쌍 AUC 변화 −0.000 ~ +0.009 |
| v11-H10, v12-H2 | 헤드 | 기각 / 보류 |
| v12-H5 | 학습 목표 | 게이트 + Sinkhorn −0.0022 |
| v12-H7 | 문체 게이트 | 게이트 + Sinkhorn −0.0000 |
| v12-H8 | LM 예측 가능성(Qwen3-4B 토큰 확률 통계) | 게이트 + Sinkhorn +0.0000, 4쌍 쌍 LR AUC 0.511 ~ 0.578 |

- 근거와 기대:
  - fable-5(Anthropic)와 GLM(Z.AI)은 회사가 달라 토크나이저가 다릅니다. 리포트 §1.1-3은 GLM이 Claude 문체를 증류했을 가능성을 말합니다. 문체가 닮아도 토크나이저 흔적은 다를 수 있습니다(추정). → fable-5 · GLM 두 쌍이 주 기대 대상입니다.
  - **glm-5.3과 glm-5.3-flash는 토크나이저가 같습니다.** 사전 확인(2026-11-30, HF API): `zai-org/GLM-5.3`(커밋 ba32f8c)과 `zai-org/GLM-5.3-Flash`(커밋 46a050b)의 `tokenizer.json` sha256이 둘 다 `19e77364…a82d`(20,217,442 B)로 같습니다. 그래서 이 쌍에는 효과가 작을 것입니다(추정). 효과가 없으면 S1에 보고해 (3) 반복·꼬리 차이를 다음 가설로 검토합니다.
  - gemini-3.7 · 3.8은 Gemini 토크나이저가 공개되지 않아 Gemma 4로 근사합니다. 두 모델이 같은 토크나이저를 쓸 가능성이 커서(추정) 효과가 작을 수 있습니다.
- 위험 (미리 적어 둠)
  - **문체 통계량과 겹침**: 토큰/단어 비는 단어 길이·어휘 난이도와 강하게 상관됩니다. 문체 통계량 27개(`word_len_mean`, `long_word_ratio` 포함)와 겹칠 수 있습니다. → P0에서 "문체 + 토크나이저 vs 문체만"의 몫을 봅니다(5.1). 블렌드에서도 STK − STY 몫을 채택 조건(C6)에 넣습니다.
  - **길이**: 길이 신호는 train에만 있습니다(docs/08 5.7절). 모든 피처를 비율·평균으로 만들어 길이로 정규화하고, 단어 수·토큰 수·문자 수의 절대값은 넣지 않습니다. 길이를 빼낸 판(TKR)도 이득이 있어야 채택합니다(C5).
  - **피처 사이 공선성**: 토크나이저 6개의 토큰 수는 서로 강하게 상관됩니다(추정). LR(L2, C 1.0, 표준화)로 다루고, 상대 값은 중심화 log 비(clr)라 합이 0입니다.
  - v12-H8 교훈: 쌍 AUC 점검을 통과해도 블렌드 뒤 Δ가 0이었습니다. 정보가 이미 잘 갈리는 쌍에 몰리면 BA가 오르지 않습니다.
  - 기대 크기(추정, 판정과 무관): 게이트 + Sinkhorn Δ −0.002 ~ +0.003.

## 3. 토크나이저와 피처 (실행 전 고정)

### 3.1 토크나이저 목록 (6개, 고정)

모두 공개되어 로그인 없이 내려받을 수 있는 것입니다(2026-11-30 HF API에서 `gated: False` 확인). **tokenizer 파일만** 받고 모델 가중치는 받지 않습니다. 받는 URL에는 아래 커밋을 고정합니다(`https://huggingface.co/<repo>/resolve/<commit>/<file>`).

| 키 | 대상 라벨(근사) | 출처 (repo @ 커밋 / URL) | 받는 파일 | 크기, sha256 (사전 확인값) | 라이선스 | 라이브러리 |
|---|---|---|---|---|---|---|
| `glm` | glm-5.3, glm-5.3-flash | `zai-org/GLM-5.3-Flash` @ `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | `tokenizer.json` | 20,217,442 B, `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` (GLM-5.3과 같음) | MIT (repo 태그) | `tokenizers` |
| `qwen` | qwen3.8-max | `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `tokenizer.json` | 12,809,320 B, `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` | Apache-2.0 | `tokenizers` |
| `gemma` | gemini-* (근사) | `google/gemma-4-E4B` @ `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` | `tokenizer.json` | 32,156,872 B, `7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a` | Apache-2.0 | `tokenizers` |
| `kimi` | kimi-k3 | `moonshotai/Kimi-K3` @ `c7945ea0e737dcaddd22c68ddb7639b1407c081c` | `tiktoken.model` | 2,795,286 B, `b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103` (K2·K3.1과 같음) | other (Modified MIT, repo `LICENSE`를 함께 받아 기록) | `tiktoken` |
| `o200k` | gpt-5.x, gpt-6 (근사) | `https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken` | `o200k_base.tiktoken` | sha256 `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d` (tiktoken 0.14.0 `expected_hash`) | MIT (tiktoken) | `tiktoken` |
| `cl100k` | 옛 GPT (참조용) | `https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken` | `cl100k_base.tiktoken` | sha256 `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7` (tiktoken 0.14.0 `expected_hash`) | MIT (tiktoken) | `tiktoken` |

- **Claude 토크나이저는 쓰지 않습니다.** Anthropic의 공식 공개 토크나이저가 없고, 비공식 추정본은 쓰지 않는다는 규칙 때문입니다. fable-5 · opus · sonnet은 "어느 토크나이저에도 맞춰지지 않은 글"로 남습니다.
- `Qwen3-4B-Base`(v11 LoRA 백본, 어휘 151k)는 넣지 않습니다. qwen3.8-max에 더 가까운 Qwen3.5 이후 어휘(Qwen3.5·3.6·3.8의 `merges.txt` sha가 같음)를 씁니다.
- 받는 곳: `out/v12/H10/tokenizers/<키>/`. 각 파일의 sha256, 크기, 받은 시각, URL을 `out/v12/H10/tokenizers/manifest.json`과 로그에 적습니다. sha256이 위 표와 다르면 멈추고 S2에 알립니다(R2a).
- **원격 코드는 실행하지 않습니다.** Kimi의 `tokenization_kimi.py`는 받지도 실행하지도 않고, 그 파일(커밋 c7945ea)의 `pat_str`(8개 정규식을 `|`로 이은 것, 첫 줄 `[\p{Han}]+`)을 코드에 상수로 옮겨 `tiktoken.Encoding(name, pat_str, mergeable_ranks=load_tiktoken_bpe(path), special_tokens={})`로 만듭니다. o200k·cl100k도 같은 방식으로 파일에서 만들고, `pat_str`는 tiktoken 0.14.0 `tiktoken_ext/openai_public.py`의 것을 상수로 옮깁니다. 이렇게 하면 인터넷 없이 파일만으로 돕니다.
- HF 세 개는 `tokenizers.Tokenizer.from_file(path)`로 올리고 `encode(text, add_special_tokens=False)`를 씁니다. tiktoken 세 개는 `encode_ordinary(text)`(특수 토큰 해석 안 함)를 씁니다.
- 실행 환경: 토큰화는 `out/v11/H4/smoke/venv`(tokenizers 0.23.3, tiktoken 0.14.0, 확인함)에서 합니다. 공유 `.venv`에는 설치하지 않습니다. 평가는 공유 `.venv`(scikit-learn 1.9.1)에서 합니다.
- **Kaggle 오프라인 사용(채택 시, 8장)**: 위 파일 6개(+ Kimi LICENSE)를 비공개 데이터셋 `blkbeansoymilk/ntl-v12h10-tokenizers`로 올립니다(약 72MB). 위 방식은 파일 경로만 쓰므로 `enable_internet: false`에서 돕니다. `tokenizers`는 v11 커널이 이미 쓰는 transformers와 함께 Kaggle 이미지에 있습니다(추정). `tiktoken`이 Kaggle 이미지에 없을 수 있으므로, 같은 데이터셋에 커널 이미지 파이썬 버전에 맞는 `tiktoken` wheel을 넣고 import 실패 시 `pip install --no-index --no-deps`로 설치합니다. 로컬에서는 네트워크를 끈 상태(`HF_HUB_OFFLINE=1`, 데이터셋 폴더 사본만 사용)로 같은 셀을 돌려 피처가 그대로 나오는지 확인합니다(8장 3).

### 3.2 입력과 토큰 단위 값

- 지문: `data/train.csv`(없으면 `data/name-that-llm/train.csv`)의 `text`를 `analysis_v10/oof_v10.npz`의 `ids` 순서로 맞춘 것. 정규화·소문자화는 하지 않습니다.
- 단어: 문체 통계량과 같은 정규식 `WORD_RE = [A-Za-z’']+`(`analysis_intra_org/features.py`)의 매치. n_w = 매치 수(최소 1), 각 단어의 문자 구간 [a, b).
- 토큰 k마다 id와 문자 구간 [s, e):
  - HF: `Encoding.ids`, `Encoding.offsets`(문자 단위).
  - tiktoken: `decode_with_offsets(tokens)`의 시작 위치 s_i, e_i = s_{i+1}(마지막은 len(text)).
- 단어 w가 쪼개진 수 c_k(w) = 구간이 단어 구간과 겹치는 토큰 수 (#{i : s_i < b 그리고 e_i > a}). 앞 공백을 품은 토큰(예: " the")도 겹치면 셉니다.
- V_k = 특수 토큰을 뺀 일반 어휘 크기: HF는 `get_vocab_size(with_added_tokens=False)`, tiktoken은 `len(mergeable_ranks)`.

### 3.3 피처 42개 (지문마다, 순서 고정)

토크나이저 순서는 `glm, qwen, gemma, kimi, o200k, cl100k`입니다. n_k = 토크나이저 k의 토큰 수, n_c = len(text).

**토크나이저별 6개 × 6 = 36개** (이름 `<피처>_<키>`):

| # | 이름 | 정의 |
|:-:|---|---|
| 1 | tpw | n_k / n_w (토큰/단어 비) |
| 2 | cpt | n_c / n_k (토큰당 문자 수) |
| 3 | split2 | mean_w [c_k(w) ≥ 2] (여러 토큰으로 쪼개진 단어 비율) |
| 4 | split3 | mean_w [c_k(w) ≥ 3] |
| 5 | logid | mean_i log(1 + id_i) (어휘 id가 클수록 늦게 병합된 드문 토큰이라는 BPE 순서를 씀) |
| 6 | rare | mean_i [id_i ≥ V_k / 2] (어휘 id 상위 절반 토큰 비율) |

**토크나이저 사이 상대 값 6개** (이름 `clr_<키>`):

| # | 이름 | 정의 |
|:-:|---|---|
| 37~42 | clr_k | log n_k − (1/6) Σ_j log n_j (중심화 log 비) |

- 두 토크나이저의 비(예: GLM 토큰 수 / Qwen 토큰 수)의 log는 clr_glm − clr_qwen입니다. LR이 선형이므로 15개 쌍 비를 모두 이 6개로 나타냅니다. 길이(n_w)는 비에서 지워집니다.
- **단어 수, 토큰 수, 문자 수의 절대값은 넣지 않습니다.** logwc = log n_w, lognc = log n_c는 길이 점검·LEN 군·TKR 잔차에만 씁니다.
- 6번 `rare`·5번 `logid`는 "id 순서 ≈ 병합 순서 ≈ 흔한 정도"를 가정합니다. tiktoken과 byte-level BPE(glm, qwen)는 맞고, Gemma는 확인이 필요합니다. 그래서 토크나이저마다 train 전체에서 토큰 id와 그 토큰의 출현 빈도의 Spearman ρ를 참고로 보고합니다(판정에 안 씀, 피처 정의도 바꾸지 않음).
- 계산 함수는 `analysis_v12/H10_tok_eff/h10tok.py`의 `tok_feats(texts, toks)` 하나로 둡니다(토큰화 쪽, smoke venv). 평가와 (채택 시) 노트북이 같은 코드를 씁니다.
- 저장 `out/v12/H10/tok_feats.npz`: `ids`(oof_v10 순서), `X`(2,699 × 42, float64), `names`, `logwc`, `lognc`, 그리고 참고용 `ntok`(2,699 × 6 int), `tok_meta`(토크나이저별 V_k, 파일 sha256).

### 3.4 문체 통계량 27개 (비교 기준, v12-H3·H7과 같음)

- `analysis_intra_org/features.py`의 `feats(text)` 27개를 `FEATURES` 순서로, `log1p(clip(x, 0, None))` 뒤 float32. 노트북 `stylo_raw`와 같습니다. 함수는 `analysis_v12/H7_trio_stylo/h7lib.py`의 `load_features_module`, `stylo_from_features`, `notebook_stylo_raw`를 옮겨 씁니다(h7lib는 import해도 됩니다).
- 27개에는 `n_words`, `n_sents`(길이)와 `word_len_mean`, `long_word_ratio`가 들어 있습니다. 그래서 "문체만" 기준은 길이도 품습니다.

### 3.5 LR 분기와 섞기 (v12-H8과 같은 틀)

- 분기 M: fold k마다(`h1lib.load_base()["folds"]`, 프롬프트 그룹 5-fold) fold 밖 행으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000)`(lbfgs, 다항 18라벨, 나머지 기본값) 학습, fold k 행에 `predict_log_proba`. 결정적입니다.
- 온도: `T_M = h1lib.best_t(LR OOF log 확률, y)`, `M = h1lib.lsm(LR OOF log 확률, T_M)`.
- 섞기: `MIX = (1 − w) · BLEND + w · M`, **w = 0.1 고정**. 그다음 회사 게이트를 v11 그대로(`Blend.gate(MIX)`), 특화 LR 입력에는 M을 넣지 않습니다(v12-H3·H8과 같음).
- 코드는 v12-H8의 `h8lib.py`(`lr_oof`, `to_M`, `resid_fit`, `resid_apply`, `pair_lr_auc`, `pair_dz`), `h8_eval.py`, `sim_h8.py`, `run_h8.sh`를 복사해 피처만 바꿉니다(import 금지, 복사만).

## 4. 군 (실행 전 고정)

| 군 | 점수 | 역할 |
|---|---|---|
| **BASE** | v11: gate(BLEND) | 기준 |
| **TKS** | gate(0.9·BLEND + 0.1·M), M = 3.3의 42개 피처 LR | **판정군** |
| TKR | 같은 MIX, M을 길이 뺀 42개로: fold k마다 fold 밖 행으로 피처마다 OLS `x_j ~ 1 + logwc + lognc`를 맞추고 모든 행에서 잔차를 씀 → 같은 Scaler·LR·T | 길이 아닌 몫 (C5) |
| STY | 같은 MIX, M을 문체 27개 LR로 | 문체만 기준 (C6의 비교 대상) |
| STK | 같은 MIX, M을 문체 27개 + 토크나이저 42개(69개) LR로 | 문체 위 토크나이저 몫 (C6) |
| 참고 LEN | 같은 MIX, M을 logwc, lognc 2개 LR로 | 길이만 |
| 참고 w 표 | TKS에서 w ∈ {0.05, 0.1, 0.2, 0.3}, nested w(바깥 fold를 뺀 4개 fold의 SK BA가 가장 높은 w) | 판정에 안 씀 |
| 참고 C 표 | TKS에서 C ∈ {0.1, 0.3, 1, 3} (w 0.1) | 판정에 안 씀 |
| 참고 토크나이저 하나 빼기 | TKS에서 토크나이저 k의 6개 + clr_k를 뺀 35개 LR (k 6가지) | 판정에 안 씀 |

- DeBERTa: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), v10(`analysis_v10/oof_v10.npz`의 `deb_logits`). M은 DeBERTa와 무관하므로 그대로 쓰고, 블렌드·게이트만 그 DeBERTa로 다시 계산합니다(BASE·TKS만).

## 5. 지표

### 5.1 사전 점검 P0 (블렌드 전에 먼저 봄)

- **쌍 LR AUC**: 주 목표 4쌍과 나머지 4쌍(docs/08 8쌍) 각각, 두 라벨 행만 써서 fold 밖으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=5000)` 이진 학습, fold 행의 `decision_function`을 모아 AUC(라벨 A = 1). (v12-H8 `pair_lr_auc`와 같음.) 입력 여섯 가지:

| 입력 | 피처 수 | 역할 |
|---|---|---|
| LEN | 2 (logwc, lognc) | 비교 대상 1: 길이만 |
| STY | 27 | 비교 대상 2: 문체만 |
| TOK | 42 | 토크나이저만 |
| STY+TOK | 69 | **P0 판정**: 문체 위 몫 |
| LEN+TOK | 44 | 참고: 길이 위 몫 |
| TOKR | 42 (잔차는 그 쌍 학습 행으로 logwc·lognc에 OLS) | 참고 |

- 몫 d_P = AUC(STY+TOK) − AUC(STY), 그리고 참고로 AUC(LEN+TOK) − AUC(LEN).
- **P0 규칙: 주 목표 4쌍 모두 d_P < +0.010이면 블렌드 평가 없이 기각합니다.** (5.2 이후는 같은 작업에서 계산하더라도 판정에 쓰지 않습니다. CPU 몇 분이라 한 번에 돌립니다.)
- 함께 보고(참고):
  - 토크나이저별 쌍 LR AUC: 토크나이저 k의 6개 + clr_k(7개)만으로, 주 목표 4쌍.
  - 18라벨 TKS LR 단독: OOF BA, 8쌍 쌍 AUC(M의 log p(A) − log p(B)).
  - **"자기 계열" 점검표**: 라벨 18개 × 토크나이저 6개의 clr_k 평균(라벨 안 평균). 토크나이저마다 clr_k가 가장 낮은(= 상대적으로 가장 덜 쪼개는) 라벨 3개. 가설이 맞다면 glm 라벨은 clr_glm, kimi-k3는 clr_kimi, qwen3.8-max는 clr_qwen, gemini 라벨은 clr_gemma, gpt 라벨은 clr_o200k가 낮을 것입니다(추정).
  - 주 목표 4쌍의 같은 프롬프트 짝 효과 크기 dz(A − B, ddof 1), 피처별 |dz| 상위 5개와 clr 6개 전부.
  - 각 피처와 logwc의 Spearman ρ, |ρ| 상위 5개. 각 피처와 문체 27개 사이 최대 |Spearman ρ| 상위 5개(겹침 점검).
  - 토크나이저마다 id와 train 출현 빈도의 Spearman ρ(3.3 가정 점검).

### 5.2 OOF (v12-H8 h8_eval.py 방식)

- **SK (주) = 게이트 + Sinkhorn OOF BA**: gate(MIX) → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. V11(BASE) 값 0.6446.
- M1 = 블렌드(게이트 전) BA, M2 = 게이트 뒤 BA(V11 0.6420).
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h8_eval.py와 같은 BOOT 생성 순서). fold 부호: fold별 BA 차이가 0보다 큰 fold 수(0은 양수로 세지 않음).
- **G2 test 경로**: `analysis_v12/H8_lm_stats/sim_h8.py`를 복사해 군만 BASE · TKS · TKR로 바꿉니다(M은 `out/v12/H10/tok_oof.npz`, w 0.1). 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 같은 가중 평균)와 bootstrap은 sim_h8.py 그대로입니다.
- **8쌍 지표**: `pair_v10_v11.py`의 `pair_stats`(옮겨 씀)로 **게이트 뒤 점수**(gate(MIX), Sinkhorn 전)의 상호 오답(A→B + B→A), 두 recall, 쌍 AUC. SK 점수로도 같은 표(참고).

### 5.3 재현·정합 점검 (하나라도 어긋나면 멈추고 S2에 알림. R5만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | H4 BASE: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2a | 토크나이저 파일 6개 sha256 = 3.1 표 | 같음 | 정확히 |
| R2b | o200k·cl100k: 파일로 만든 Encoding vs `tiktoken.get_encoding(이름)`(smoke venv, 인터넷 있음)의 `encode_ordinary` ids, train 2,699개 전부 | 같음 | 정확히 |
| R2c | 왕복: `decode(encode(text)) == text`인 지문 수, 토크나이저마다 | tiktoken 3개·glm·qwen은 2,699/2,699 | gemma는 기록만 |
| R3 | `tok_feats` 단위 점검: 손으로 만든 작은 예(지문 3개: 축약형 `don’t`·`it's`, 대시 —, 숫자, 긴 단어 포함)에서 42개 피처를 토큰 목록을 직접 세어 계산한 값과 비교 / tiktoken 구간이 text 전체를 빈틈없이 덮는지 | 같음 | ≤ 1e-12 / 정확히 |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H8/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | BASE 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 정확히 (기록만) |
| R6 | 누수: 바깥 fold마다 Scaler·LR·잔차 OLS 학습 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R7 | 정렬: `tok_feats.npz` ids = `oof_v10.npz` ids, 2,699행 × 42 모두 유한값 | 같음 | 정확히 |
| R8 | 문체: `features.feats` 27열(log1p 뒤) vs 노트북 `stylo_raw` 방식 2,699행 (v12-H7 R3과 같음) | 같음 | ≤ 1e-6 |

- selftest(CPU, 피처 계산 전에도 됨): 피처 자리에 가짜 입력(난수 42열, seed 0)을 넣고 **w = 0**으로 TKS = TKR = STY = STK = BASE를 만들어 모든 Δ(OOF, test 경로)가 정확히 0인지 봅니다.

## 6. 함께 보고할 것 (판정에 안 씀)

- P0 표 전부(5.1).
- 요약 표(H4): BASE / TKS / TKR / STY / STK / LEN의 M1, M2, SK. 차이 줄 TKS − BASE, TKR − BASE, STY − BASE, STK − BASE, **STK − STY**, LEN − BASE (SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ).
- 가드 표: C0, v10에서 BASE / TKS의 M2, SK와 Δ.
- 바뀐 지문 수, 고침(BASE 오답 → TKS 정답), 망침. M2·SK 각각.
- 8쌍 표(BASE → TKR → TKS, 게이트 뒤와 SK): 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 8쌍 합과 전체 오답. 라벨별 SK recall 변화.
- w 표, nested w, C 표, 토크나이저 하나 빼기 표. T_M, M의 OOF NLL(온도 뒤).
- G2 test 경로: 시나리오별 평균 Δ(TKS − BASE, TKR − BASE), Δ̄의 bootstrap 구간, m18의 주 목표 4쌍 상호 오답.
- LR 계수: 42개의 |w|(18클래스 평균, fold 평균) 상위 5개.
- 토큰화: 토크나이저마다 V_k, 총 토큰 수, train 평균 tpw, 걸린 시간, 최대 RSS.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다.

- 문턱 근거: LoRA 시드만 바꿔도 게이트 + Sinkhorn이 −0.0015 / −0.0044 움직였습니다(v12-H4, `h4_eval.log` 59·64행). 이 지표의 시드 잡음은 약 ±0.004입니다. 그래서 주 문턱을 **+0.0040**으로 둡니다(v12-H8과 같음).

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 주 목표 4쌍 중 d_P = AUC(STY+TOK) − AUC(STY) ≥ +0.010인 쌍 | ≥ 1개 | 아니면 바로 기각 |
| **C1 (주)** | Δ_SK(TKS − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | G2 test 경로 P 6개 Δ̄(TKS − BASE) | ≥ 0 | 채택 조건 |
| C3 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(TKS − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C4 | 주 목표 4쌍 중 게이트 뒤 상호 오답이 BASE보다 줄어든 쌍 수 | ≥ 2/4 | 채택 조건 |
| C5 | Δ_SK(TKR − BASE) (길이를 뺀 피처로도 이득) | > 0 | 채택 조건 |
| C6 | Δ_SK(STK − STY) (문체 위에 토크나이저가 더하는 몫) | > 0 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(TKS − BASE) | ≥ 0 | 채택 조건 |
| G2 | 가드: v10 DeBERTa에서 Δ_SK(TKS − BASE) | ≥ −0.0020 | 채택 조건 |

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(TKS − BASE) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택**: C1~C6, G1, G2 모두 참. → 8장 후보를 만듭니다.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다(S1이 다음을 정함).
- 토큰화·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.
- 다음 가설 연결(판정과 무관, S1 보고용): glm-5.3 · glm-5.3-flash 쌍의 d_P와 게이트 뒤 상호 오답 변화가 0 근처면 "같은 토크나이저라 효과 없음"으로 적고 (3) 반복·꼬리 차이를 다음 후보로 올립니다.

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H10.ipynb` = `name_that_llm_v11.ipynb`에 **토크나이저 피처 셀 하나**를 블렌드 셀 앞에 넣고, 블렌드 셀의 OOF·test 블렌드에 `0.9 · blend + 0.1 · M`을 적용하는 줄을 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v12/H10_tok_eff/make_v12_H10.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - 셀: `/kaggle/input/ntl-v12h10-tokenizers/`에서 3.1 방식으로 토크나이저 6개를 올려(인터넷 없음, tiktoken import 실패 시 데이터셋 wheel 설치) train·test 둘 다 3.3 피처를 계산합니다. 피처 함수는 `h10tok.tok_feats`를 그대로 복사합니다. OOF는 `cv_folds`에서 3.5절대로 M_oof와 T_M, test는 train 2,699행 전체로 Scaler·LR 학습 → M_test.
   - 출력: 토크나이저별 파일 sha256, train 피처 42개 평균(로컬 값과 비교용), M 단독 OOF BA, MIX 블렌드·게이트 뒤 OOF BA, 걸린 시간. 커널 시간 증가는 수 분 이내입니다(추정).
2. 데이터셋 폴더 `analysis_v12/H10_tok_eff/kaggle_dataset/`(파일은 `out/v12/H10/tokenizers/`의 사본, `dataset-metadata.json` id `blkbeansoymilk/ntl-v12h10-tokenizers`, 비공개, 라이선스 표 README 포함, tiktoken wheel). 커널 폴더 `analysis_v12/H10_tok_eff/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v12-h10`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게 + `dataset_sources`에 토크나이저 데이터셋 추가), `name-that-llm-v12-h10.ipynb`(노트북 사본, 바이트까지 같음). 큰 파일(토크나이저)은 git에 넣지 않고 `out/` 쪽 사본 경로만 적습니다.
3. 로컬 점검: 노트북 셀의 피처·LR 코드를 뽑아 **네트워크를 쓰지 않고**(`HF_HUB_OFFLINE=1`, 데이터셋 폴더 사본만) 돌려 `tok_feats.npz`의 X와 같은지(≤ 1e-9), TKS M2·SK가 h10_eval 값과 같은지(±0.0005) 확인합니다. tiktoken wheel의 태그가 커널 docker 이미지 파이썬 버전과 맞는지 적습니다.
4. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v12/H10_tok_eff/design.md`, S3 스펙 `spec_S3.md` |
| 토큰화(S3, smoke venv) | `fetch_tokenizers.py`(3.1 받기·sha 확인·manifest), `h10tok.py`(토크나이저 올리기, `tok_feats`), `tokenize_train.py`(R2·R3·피처 저장), `unit_tok.py`(R3) |
| 평가(S3, .venv) | `h10lib.py`(h8lib 복사 + 문체), `h10_eval.py`(5.1·5.2 OOF, R1·R5~R8), `sim_h10.py`(test 경로, R4), `run_h10.sh` |
| 로그 | `analysis_v12/H10_tok_eff/logs/` (`fetch.log`, `tokenize_train.log`, `unit_tok.log`, `h10_eval.log`, `sim_h10.log`, `run_h10.log`) |
| 결과 요약 | `analysis_v12/H10_tok_eff/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v12/H10/tokenizers/`(약 72MB), `tok_feats.npz`, `tok_oof.npz`(ids, M_TKS·M_TKR·M_STY·M_STK·M_LEN, T), `sim_runs.csv` |

- **GPU: 쓰지 않습니다.** S1에 GPU 승인을 올릴 일이 없습니다.
- 인터넷: 토크나이저 파일 받기(약 72MB, HF·openaipublic)와 R2b의 `tiktoken.get_encoding`만.
- CPU: 토큰화 train 2,699행 × 6개 수 분 이내, RSS 약 1~2GB(Gemma tokenizer.json 32MB를 올림, 추정). 평가 수 분 + test 경로 약 3분, RSS 1.5GB 이하(추정).
- expq 작업: (1) `tokenize_train.py` cpu(est_mem_gb 2, est_cores 1, timeout_h 1), (2) `run_h10.sh selftest`, (3) `run_h10.sh` 본 평가(est_mem_gb 1.5, est_cores 2, OMP_NUM_THREADS=2, timeout_h 1). 받기(72MB)는 S3가 직접 합니다.
