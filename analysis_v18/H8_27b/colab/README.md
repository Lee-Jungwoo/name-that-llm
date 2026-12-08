# 실험 v18-H8 Colab 실행 절차 (S4용)

H11 Colab 도구(`analysis_v15/H11_14b_lr1e4_50/colab/`)를 `make_colab.py`로 옮긴 것입니다. **절차(1~7)는 H11 README와 같고** 경로·이름만 다릅니다:
`out/v15/H11` → `out/v18/H8`, 세션 `ntl-v15h11` → `ntl-v18h8`, 파일 접두 `ntl_lora_v15h11_` → `ntl_lora_v18h8_`, `h11_gpu_main.json` → `h8x_gpu_main.json`, 학습 사본 `train_h8x_run.py`(md5 188aa236…), 도구 폴더 `analysis_v18/H8_27b/colab/`. 요청서 `../req/s4_request_main.md`.

H11과 다른 점(design.md 2~5장):
- **몸통**: `vm_get_base.py`가 공식 `Qwen/Qwen3.8-27B`(rev 37561816) 조각 1~9번과 16번(norm, 12-08 고침; 10개 31.8GB)만 받고 sha256 대조 → `prep_text_ckpt.py`로 앞 32층 텍스트 몸통 `/content/models/Qwen3.8-27B-text32`(약 25GB)를 만들고 원본 조각을 지웁니다. 정상 줄: `T0 몸통 Qwen/Qwen3.8-27B revision 37561816…: 조각 10개 sha256 같음, 앞 32층 텍스트 몸통 … 만듦`. VM 준비 약 0.4시간(추정).
- **설치**: `vm_setup.py`가 transformers ≥ 5.24, flash-linear-attention, causal-conv1d를 깝니다. `H8x 빠른 길 fla …` 줄이 없으면(설치 실패) 요청자에게 알려 주세요(학습은 torch 대체 길로 느리게 돌고, 탐침 예상이 14.0h를 넘으면 BUDGET STOP).
- **T2**: `T2 … 몸통 Qwen3_5TextModel / layer_types 32개 / model_type qwen3_5_text / hidden 5120 / 원래 층 64 / 남긴 층 32 / Linear4bit 0 / LoRA 층 104 / 학습 파라미터 20,611,090 / 누락 키 0 / 남는 키 0 … -> True`
- **예상 메모리**: 탐침 P3(8 x 1, checkpointing 켬) 약 30GiB, P5~P7(끔)은 OOM 예상(정상).
- **곡선**: 50% 점 `H8x R1′ 50% 출구 …`, 62.5% 점 `H8 곡선 점검 점 5/8 … 0.5307 …`. 둘 중 하나라도 `멈춤`이면 `== H8 CURVE STOP ==`(이어 하지 않음).
- **GPU 합 16시간**(코드 14.0h). A100만.
