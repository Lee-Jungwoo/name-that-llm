"""v15-R10 공통 상수와 실행 사본에 넣는 작은 함수의 소스 (make_r10_run.py, prep_r10.py, smoke_cpu.py가 함께 씀)."""
TAG = "v15r10_qemb8b"
HF_REPO, HF_REV = "Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
# Hugging Face API(models/Qwen/Qwen3-Embedding-8B?blobs=true, 12-05)가 적은 LFS sha256. design 2절
BASE_SHA = {
    "model-00001-of-00004.safetensors": "99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451",
    "model-00002-of-00004.safetensors": "dff635b0f6dbbaad2a2d633ef037ec0a39bc165cc1806c712fbd6fcbcb4526c0",
    "model-00003-of-00004.safetensors": "30b1d4c53d84eb018f642cad7b373f0aabf79699872d8702c1f38577c0a59a2f",
    "model-00004-of-00004.safetensors": "36cbc9c60375693629f25743c1e77ebb1724af58e671b2376463193c7fd21ef6",
}
BASE_MD5 = {"config.json": "d15508f5236bc6c634e1b79d6449115f", "tokenizer.json": "6e52ac11b8f0b50381116624e3927fdd"}
# 비교 대상 Qwen/Qwen3-8B-Base (revision 49e3418f)의 토크나이저. 서버 점검에서만 씀(out/v15/R10/tok/base)
REF_TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}
EMB_TOK_MD5 = {"tokenizer.json": "6e52ac11b8f0b50381116624e3927fdd", "tokenizer_config.json": "a62b77921d7c8977bcf6f3bb2e2e971f"}
PROBE_MD5 = "5139f6ab6583592ec85252278bc67b74"  # out/v12/H6/stage1/probe.json (P2: 마이크로 배치 1 x 누적 8, checkpointing 끔)
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"   # data/open-pool/ntl_open_pool.parquet
REF_FOLD0_HASH = "57470f0cb9dc"                 # v12-H6 K2 원 로그(out/v12/H6/stage2/h6_stage2_gpu0.log): Stage 2 fold 0 seed 42 배치 순서 해시
# 같은 예산 비교값 (analysis_v15/budget_ladder.md 1절, 실험 12-H6)
BASE_FOLD0_BA, BASE_S1_FOLD0_BA = 0.5630, 0.5259
BASE_S1_CURVE = [0.2759, 0.2889, 0.2870, 0.3963, 0.4111, 0.4667, 0.4889, 0.4981, 0.5296, 0.5259]  # 10% ~ 100%, v12-H6 result.md 6절

# 실행 사본의 LoRA 셀 끝에 붙는 소스. prep_r10.py도 같은 문자열을 exec해서 기대값을 만듭니다.
TOK_HASH_SRC = '''
def r10_tok_hash(ids_list, starts):
    """실행 사본 전용(v15-R10) T5: tokenize_all이 낸 토큰 id 배열과 풀링 시작 자리 전체의 md5. 토크나이저가 달라도 입력이 같은지 봅니다."""
    import hashlib
    h = hashlib.md5()
    for a, s in zip(ids_list, starts):
        h.update(np.asarray(a, dtype=np.int32).tobytes() + b"|" + str(int(s)).encode() + b";")
    return h.hexdigest()


def r10_rows_md5(texts):
    """실행 사본 전용(v15-R10) T3: 지문 md5를 차례로 이은 문자열의 md5 (v12-H6 K1의 stage1_rows.npz md5 열과 같은 순서)."""
    import hashlib
    return hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in texts).encode()).hexdigest()
'''
