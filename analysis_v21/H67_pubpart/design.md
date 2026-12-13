# v21-H67 design: 공개 0.734 ~ 0.735 노트북 GPU 부품을 PC에서 재현 — 카드 2장, K1 PC 1h 스크립트

- T1 v21-H67(task task_3e2827666504, dispatch ctx_84ee32d394b2), 12-13 15:4x KST. 상위 S1 ctx_e33261833b1a.
- 기준(R18): v21 = **Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**. 대리 바탕은 R78 **Cq 0.7302**(= Bn + 1.2 · q38r4[Bn 1 · 2위 차 낮은 25 %], `analysis_v21/H54_cqerr/cq_base.py`)입니다.
- 승인: 서버 CPU 1h, PC GPU ≤ 1.5h(S1이 띄움), 받기 ≤ 15 GB, 제출 0.
- **R75 첫 줄**: A에서 class-tagged LM 단계(`clm_member.py`)는 켜져 있습니다(CLM_ENABLED True, CLM_W 0.5, CLM_MAX_CHANGED 0.25). 그러나 태그는 GPT 넷뿐입니다. 그래서 Claude 다섯 클래스의 무게는 0이고, 이 단계가 Claude 행에서 바꾼 결정도 0행입니다. 이 카드는 꺼진 레버를 돌리는 카드가 아닙니다. 같은 모듈의 **새 칸**(Claude 태그 5개)을 더하는 카드입니다(R51: 같은 구조 · 같은 출력 꼴).
- **R73 grep**(hypotheses_v21 `a4f6713`, v20 H20 줄):
  - 무리 안 class LM은 v20-H20 Gemini 넷이 FAIL했습니다(head 4-way 0.555 < A 0.69). H13 gpt-5.5 ↔ kimi 짝 태그는 FAIL, H12 GPT 넷 이어 학습은 묶음입니다.
  - **Claude 무리 class LM은 닫힌 줄이 없습니다.**
  - 그 밖의 닫힌 길은 피했습니다: 우도 통계 · 증류(H10 · H59), DeBERTa 무리 안 head(H22), n-gram head(H39 · H46), 27B 중간층(H54 · H65), 공개 fold OOF(H55 · H57 · H62 · H63), 묶음 할당(H14), gauss OOF(H18), 묶음 재고(H64).

## 1. 공개 0.734 ~ 0.735 부품 조사 (읽기만, 노트북 실행 안 함)

- 이 T1이 새로 받은 노트북 4개입니다(`out/v21/H67/pull/`, `logs/diff_pub.log`):
  - prvsiyan `the-prompt-is-not-the-author` v48(0.735 주장)
  - leoprovorov `he-who-must-not-be-named`(0.734)
  - potterhan `ntl-0734-residual-sibling-gating`
  - proamari `ntl-the-line-up-who-is-mistaken-for-whom`
- H29가 이미 diff한 13판(`analysis_v21/H29_pubdiff/logs/diff_pub*.log`)과 합쳐 V46(= Av734p20 원본) 대비로 보았습니다.

| 판 | V46 대비 GPU 부품 | 판정 |
|---|---|---|
| leoprovorov · proamari | 모듈 19개 바이트 같음. 바뀐 것은 EDA 셀과 CLM_W 0.6 · α 0.55뿐 | 무게만(R69) |
| prvsiyan | 모듈 15개 같음. IceFire 프리셋(α · CLM_W), 입력 점검 셀, 그림 | 무게만(R69) |
| potterhan residual | 모듈 0개 같음. 그러나 diff의 대부분은 경로 · 형식입니다. 새로운 것은 V1 GLM 단계의 Fast-DetectGPT · rank 특징(`features.py` 24열: fdg · z_mean · surprise · logrank · top-k), `conditional_glm_vote`(54열 보조 머리가 Stage-1과 같을 때 GLM 형제 뒤집기 누름), Apostrophe Veto(문자 규칙) | GPU 부품은 GLM-5.3 / Flash GGUF 위의 특징뿐이라 PC에서 못 돌림 → **K2(안 지음)**. 나머지는 CPU 규칙 |
| kirilltym(H29) | INT4 GLM 층 흘려 읽기(`glm_reader` · `stream_author` · `paired_reader`), 512 캡, DP | H36 · H38(K5) · H29 K2가 맡음. `native_q8` · `ntl660_readout` · `qwen_groups`의 diff는 포맷(black)뿐(이 T1 확인) |
| siddhantrajhans(H29) | Kimi INT3, ATLAS 8B · 14B, 늦은 27B | H35 · H48 · H61 · H34가 맡음 |
| leeyang1(H29) | `infer.py` 165줄 = capped_agglo 빠른 판 + ATLAS 인자 뺌. `prefix_variant_stage` = 시간 가드 뺌 | 속도 · 가드만, GPU 판독기 새것 없음 |
| 나머지 9판(H29) | 무게만 | R69 |

- **결론**: 공개 0.734 ~ 0.735 계열에는, 이미 다른 카드가 맡지 않았으면서 PC 12 GB로 train 2,699행 점수를 낼 수 있는 **새 GPU 판독기 · 우도 모듈이 없습니다.**
- PC로 돌릴 수 있는 공개 GPU 모듈은 sanpier class-tagged LM(Qwen3-4B-Base + LoRA, `clm_member.py`) 하나뿐입니다. A는 이 모듈을 GPT 넷에만 씁니다. 이 모듈을 아직 안 쓴 무리에 거는 것이 남은 유일한 "새 칸"이고, 그것이 K1입니다.

## 2. 카드

| 카드 | 바꾸는 요소 하나 | E × p(추정) | 자원 | 상태 |
|---|---|---|---|---|
| **K1** | 공개 class-tagged LM 모듈의 태그를 GPT 넷에서 **Claude 다섯**(fable-5 · opus-4-6 · opus-4-8 · opus-5 · sonnet-5)으로 바꿔, Cq가 Claude로 답한 행을 Claude 안에서 다시 고름 | 누설 상한 +0.027(selftest). 현실 대리 +0.004 → LB +0.002 × p 0.07 = **+0.00014** | 서버 CPU 15분(행 · selftest · dry-run). PC 3060: 받기 Qwen3-4B-Base 8.1 GB, GPU 약 75분(하드 85분) | **스크립트 · R80 dry-run 이 커밋** |
| K2 | potterhan V1 Fast-DetectGPT · rank 특징(24열)을 PB-115 GLM 머리에 더함 | +0.001 × 0.1 = +0.0001 | Kaggle T4×2(GLM GGUF). train 쪽 4열 토큰 텐서(lp · ent · m2 · rank)가 없음(teddy 흔적은 특징 CSV뿐) → train 2,699행 GLM 재읽기 약 1.5h | **안 지음**: PC로 안 되고, Qwen 쪽 같은 꼴(H10 rank · 엔트로피 · 놀람 통계 −0.0041)이 닫힘 |

### K1 — Claude 5태그 class LM(PC)
- **가설 한 줄**: sanpier C17_2 꼴 태그 LM을 Claude 다섯으로 학습하면, 그 54 → 70열 머리가 Cq의 Claude 무리 안 오류 107행(BA 몫 0.040, H54 K0 표에서 셋째로 큼)의 일부를 고친다.
- **외부 가중치**:
  - 시작 어댑터는 `sanpier/ntl-classlm-gpt4` 판 1입니다. 올린 사람은 sanpier(Saner Turhaner)이고, 라이선스는 H12 design 표 기준 Apache 2.0입니다(메타에는 "other"). sha256은 `5920b178…f6e171`이며 PC에 있고 스크립트가 확인합니다.
  - 베이스는 `Qwen/Qwen3-4B-Base`(Apache-2.0, HF main)입니다. PC에서 지웠던 것을 다시 받습니다.
- **데이터**: `analysis_v20/H20_sibclm/rows_gem.py --classes claude`(v20-H20의 결과 전 규칙 그대로)로 고릅니다. 출력은 `out/v21/H67/ds/rows_gem.parquet`(sha256 `66f48eb3…3cbbd`, 20,445행 = 학습 19,945 + dev 500)이고, 수는 `rows_gem.json`에 있습니다.
  - 출처는 Open Pool 판 20(245,586 assert) Claude 행과 adisak Claude 행입니다.
  - KB 규칙 뒤 프록시 행(7,131)과 train prompt · 글에 cos ≥ 0.3인 행(923)은 뺐습니다.
  - **대회 train 글은 0행**입니다. 그래서 train 2,699행 읽기는 정직 OOF입니다.
- **학습**: H12 `sibtrain.py`를 그대로 씁니다(Qwen3-4B-Base fp16 + LoRA r16 · scale 2.0 · 252 투영, 후보 안 판별 CE, 태그 `Model: <class>\n`, 토큰 288).
  - sanpier 어댑터에서 이어 학습합니다. lr 1e-4, micro 1 × accum 8, epochs 0.10(약 1,995글, 249 step)입니다.
  - 마감은 GPU 시작 + 55분이고, ckpt는 50 step마다 남깁니다(다시 띄우면 재개).
  - 같은 예산 대조군은 따로 두지 않습니다. 비교 기준은 A의 같은 모듈 꼴(GPT 칸: head 단독 4-way 0.672 → 18-way +0.0067)과 Cq입니다.
- **중간 점검 5번**: dev 150글(Claude 5-way BA · CE)을 step 0 · 25 · 50 · 75 · 100 %에서 잽니다(`curve.json`).
- **읽기**: H12 `sibscore.py`로 train 2,699행 × 5태그를 읽어 `train_feats.npz`(12 × 5 + 10 = 70열)를 만듭니다. 약 16분(추정, H13 2태그 373 s × 2.5)입니다.
- **판정**(`judge_h67.py`, 결과 전 고정): v20-H20 `judge_h20.run`의 CLM 결정 꼴을 그대로 씁니다.
  - 결정 규칙: Cq argmax가 Claude인 행만 argmax_k(Cq[Claude] + W · log p_head)로 다시 고르고, 무리는 바꾸지 않습니다. 바뀐 비율이 0.25를 넘는 fold는 건너뜁니다.
  - head: 정답이 Claude인 행으로 맞추며, B0 fold 밖 맞춤 · C는 묶음 CV로 고릅니다.
  - 바탕만 **Cq**로 바꿉니다. W는 **0.5로 고정**합니다(공개 값, R52).
  - 주 줄은 5 fold 교차 맞춤 2,699행입니다.
  - **PASS** = Δ ≥ 2SD(√(f/2699) × 2) ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침
  - **BUNDLE** = Δ > 0 ∧ 아래 끝 > −0.002
  - **FAIL** = 그 밖
  - **GATE-FAIL** = head 단독 Claude 5-way BA < 0.40
  - **UNDECIDED(budget)** = 곡선 마지막 1/4 dev 오름 ≥ 0.03이면서 판정이 FAIL · BUNDLE일 때
  - 참고 줄(판정 안 씀): W 1.0, fold 0 P0 줄, Cq Claude 안 5-way BA.
  - selftest(`logs/judge_selftest.log`)는 PASS입니다: Cq 0.7302 재현, w 0 → Δ 0, 균등 head → Δ 0, 정답 누설 head → Δ +0.0271(고침 73 / 망침 0). Cq Claude 안 5-way BA는 **0.8103**입니다.
- **p가 낮은 까닭(결과 전 적어 둠)**:
  1. Cq Claude 안 5-way BA가 0.81로 높습니다. Gemini는 A 0.69에 head 0.555로 FAIL했고, GPT 공개 head는 0.672입니다.
  2. H13 · v20-H20에서 공개 생성 글(dev 0.92)과 공식 글 사이에 어긋남이 있었습니다.
  3. Claude 오류의 큰 몫(fable-5 → GLM 34행)은 무리 밖이라, 이 규칙으로는 못 고칩니다.
- **PASS 뒤(아직 안 지음)**: A `clm_member.py`에 Claude 어댑터 · head 칸을 더합니다(R51 같은 꼴). 4B 읽기 × Claude로 답한 약 800행은 T4에서 약 5분(추정)이고, V1 덮개 영향은 작습니다(R43 장부는 그때 적음).
- **GPU 시간**: smoke ≤ 3분, 학습 ≤ 55분(마감), 읽기 약 16분 → 약 75분입니다. 하드는 85분(< 승인 1.5h)입니다. 2h GPU 기다림은 GPU 시간에 넣지 않습니다.
- **받기**: Qwen3-4B-Base 8.1 GB(PC). 지금 PC df 70 %(246 GB 중 162 GB) → 약 73 % 예상, 75 % 가드.
- **삭제(판정 입력 뒤)**:
  - PC: `out/v21/H67/sib/ckpt.pt`(스크립트가 지움), `out/v21/H67/smoke`(스크립트), FAIL이면 `out/v21/H67/sib/adapter.safetensors`(132 MB).
  - 서버: `out/v21/H67/dry`, `out/v21/H67/selftest`.
  - 남김: `train_feats.npz` · `curve.json` · `meta.json` · 로그. PC 베이스 Qwen3-4B-Base(8 GB)는 다음 PC 카드가 정해질 때까지 남깁니다(S1 결정).

## 3. 순서
1. 이 design을 커밋합니다(해시는 result.md에 적음).
2. R80 CPU dry-run 로그(`logs/dryrun_pc67.log`)를 붙여 커밋합니다.
3. 서버에서 PC로 rows parquet를 push하고, S1 dispatch에 status(띄우기 명령 · 끝 표시)를 보냅니다.
4. 결과가 오면 `judge_h67.py`로 판정 입력을 만들고 result.md · worker_done을 냅니다.
