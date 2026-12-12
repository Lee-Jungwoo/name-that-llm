# v21-H19 result(빌드): Av734rcc = Av734p20 + 무리 안 head 한 단계(v21-H17 K1, W 0.25) — 커밋 COMPLETE, 제출 대기(S1)

판정 제안: **빌드 PASS → R67 LB 탐침 1회 준비 끝**. LB 판정은 design 1장(결과 전 1eabc0a): ≥ 0.736 채택 · > 0.734면 v22 교체 제안 · 0.733 ~ 0.735 묶음 · ≤ 0.732 닫음.
- design `1eabc0a` → 덧붙임 `88cc1fe`(check 전, R55 P3 adisak 코드 일치 문턱 1e-6 → 1e-5). 빌드 `91a43f8`, b `0546af3`, c `e05b484`.
- **제출 요청서: `analysis_v21/H19_resid_cell/req/submit_av734rcc.json`**(커널 `blkbeansoymilk/ntl-v21-h19-av734rcc` v1, validate 0, s1_decision true).

## 1. 노트북 (Av734p20 대비)
- infer.py `write_pred`: 최종 test 묶음 `Gte` → `/kaggle/temp/h19_gte.npy`(try, 라벨 안 바꿈).
- 새 셀 A(pool assert 셀 뒤, 셀 9): 채점 런에서 `h19core.py bg`를 nice 19 · 1스레드 백그라운드로 띄움(test 문체 48 · 토크나이저 42 · adisak head 확률). FAST는 train 2,699행을 가짜 test로 앞쪽 실행.
- 새 셀 B(후처리 셀 뒤, 셀 36): OUT 라벨 무리 안 `log P_final + 0.25·(log p_rt + log p_adk)`(Gemini adk 없음), V1 사후 행 보호, 무리 바뀜 > 25 %면 그 무리 건너뜀, bg 60초 · `NB_T0 + 8.93h` · 무엇이든 실패면 라벨 그대로.
- kernel-metadata: dataset_sources + `blkbeansoymilk/ntl-v21-h19-resid-ds`. **c만** ipynb `metadata.kaggle`을 iq45 꼴(T4 블록만, docker 핀 · A dataSources 뺌)으로.
- 데이터셋 `blkbeansoymilk/ntl-v21-h19-resid-ds`(비공개, CC BY 4.0, 20파일 102 MB, 12-13 02:53 ready): h19core.py · h19_iof.py(analysis_intra_org/features.py) · h10tok.py · h19_heads.npz/json(adisak head 어휘 · idf · SGD 계수, train head LR 수치, C 모두 0.01) · h19_ref.npz · 토크나이저 6개(v12-H10 sha256) · tiktoken 0.14.0 · regex 휠(x86_64 cp310 ~ 313). 외부 자료: adisak `name-that-llm-generated-passages-18-models`(CC BY 4.0), 우리 사본 out/v20/H18/ds/rows_h18_adisak.parquet sha256는 h19_heads.json `adisak.sha256`. 학습된 남의 가중치 없음.

## 2. 커밋 전 점검 (check_h19.py, 로그 logs/check_h19.log · check_h19.json) — PASS
| 점검 | 숫자 | 문턱 | |
|---|---|---|---|
| P1 셀 코드 대리(B0 A 근사, 5 fold, W 0.25, m 3) | **Δ +0.0115 [+0.0048, +0.0185]**, 고침 66 / 망침 35, 2 SD 0.0074 | +0.0115 ± 0.001 | PASS |
| P2 무리별 바뀜(A 무리 답 행 중) | GPT 8.1 % · Claude 3.4 % · Gemini 2.3 % · GLM 13.7 % | 2 ~ 15 % | PASS |
| P3 수동 = sklearn | adisak 1.47e-6(sklearn float32 경로) · LR 0.0, 특징 H17 · v12와 max|Δ| 0 | 1e-5 · 1e-6 | PASS |
| P4 bg 4,000행 서버 1스레드 | 93.7 s(문체 51.8 · 토큰 14.6 · adisak 22.3), 출력 = 참조(0) · 휠 길(aarch64 같은 판) 60행 = 참조 | ≤ 300 s | PASS |
| F 셀 B 가짜 실행(400행) | 적용 25행 바뀜(= decide 직접), npz 없음 → 바이트 같음, 시간 가드 → 바이트 같음, 결정 0.32 s | | PASS |
| N · M · R | 셀 41 → 43(9 · 36 새 셀), 다른 차이 infer.py 하나, pool assert 그대로; 메타 차이 id · title · code_file · dataset_sources; expq validate 0 | | PASS |

## 3. Kaggle 커밋
- av734rc(02:54) · av734rcb(03:04): ipynb 메타 = Av734p20 그대로(docker 31523 핀 · A dataSources)에 새 데이터셋 하나를 더하자 **각각 10분 · 41분 QUEUED** → S1이 지움(R45).
- **av734rcc(c, 03:45 push) → COMPLETE 5분 19초**: `inputs checked: 36 absent: []`, `rows: [245586]`, `H19 dataset: … pinned files match: True`, `H19 features: n 2699 sty 36.5s tok 8.5s adk 11.0s tiktoken from image`, `H19 bg on 2,699 fake-test texts: 61.5s (one thread)`, 참조와 max|Δ| 문체 0 · 토큰 3.6e-15 · adisak ≤ 7e-16, `H19 selftest ok`. submission.parquet 3행(보이는 test) · variant-proof.json 받음(out/v21/H19/kernel_out_Av734rcc).
- 배운 것(추정): A 메타의 docker 핀 · dataSources에 kernel-metadata 입력을 더하면 QUEUED가 길어짐 → 입력을 바꾼 A 사본은 c 꼴 메타로.
- 시간 장부: 채점 런 test 약 4,000행이면 bg ≈ 90 s(Kaggle 1스레드, GPU 단계와 겹쳐 돎), 셀 B ≈ 1 s → V1 · 셀 37 마감에 영향 없음(추정).

## 4. 자원 · 삭제
- 서버 CPU 약 25분(nice 10, ≤ 2스레드), Kaggle T4 커밋 1회 5분, 데이터셋 102 MB, 제출 0.
- 삭제함: scratchpad pylib 55 MB · pylib_tok 44 MB · 휠 9.8 MB · P4 산출 17 MB. 남김: out/v21/H19/ds(데이터셋 원본 102 MB), kernel_out_Av734rcc 256 KB. Kaggle 쪽 av734rc · av734rcb는 S1이 지움.
