"""v21-H59 model table (one source of truth for r76_head.py, r76_tensors.py, nll_h59.py, run_pc59.sh).
All six are Qwen3.5-9B (same base), GGUF Q4_K_M, Apache-2.0 (HF cardData, read 2026-12-13).
key: (gguf repo, gguf revision sha, gguf file, source HF repo, source revision sha, teacher)"""
M = {
    'base':   ('mradermacher/Qwen3.5-9B-GGUF', '664ad08c870c0a6e80798eb4a98e2335ec6e93b4', 'Qwen3.5-9B.Q4_K_M.gguf',
               'Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', '-'),
    'opus':   ('mradermacher/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF', '71f3b25259b0c824f902ad73c0336cd5d597cc09',
               'Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2.Q4_K_M.gguf',
               'Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2', '8723c3cbcf3d1971b99c23f38de5b3e824030dac', 'Claude-Opus-4.6'),
    'glm':    ('mradermacher/Qwen3.5-9B-GLM5.1-Distill-v1-GGUF', '8ad6a9f5c864f89cf6221db6e56380d77c8ec7ad', 'Qwen3.5-9B-GLM5.1-Distill-v1.Q4_K_M.gguf',
               'Jackrong/Qwen3.5-9B-GLM5.1-Distill-v1', '6fb13974a79dcc657a70779eaece841cabb82fee', 'GLM-5.1'),
    'kimi':   ('mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF', '5172f92801f0bec7be7a7c309c4acc2331190004', 'Qwen3.5-9B-Kimi-k3-Distilled.Q4_K_M.gguf',
               'khazarai/Qwen3.5-9B-Kimi-k3-Distilled', '3a8cc8a0406d74c8dbf6daadd5f96bb21168e5c7', 'Kimi-K3'),
    'dsv4f':  ('mradermacher/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF', 'c3874432532dc93e85fab9951c8287317bf5a98c', 'Qwen3.5-9B-DeepSeek-V4-Flash.Q4_K_M.gguf',
               'Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash', '94b7d9e325bcbeca54e325f8521f76b14b6d6267', 'DeepSeek-V4-Flash'),
    'gemini': ('Jackrong/Qwen3.5-9B-Gemini-3.1-Pro-Reasoning-Distill-GGUF', '2dccc7346779a83c37696f2a6337ca4a5dd89b34', 'Qwen3.5-9B.Q4_K_M.gguf',
               'Jackrong/Qwen3.5-9B-Gemini-3.1-Pro-Reasoning-Distill', '29d1636fc20c9a8599161fc008a7dbdd701be147', 'Gemini-3.1-Pro'),
}
ORDER = ['base', 'opus', 'glm', 'kimi', 'dsv4f', 'gemini']


def url(k, start=None):
    r, rev, f = M[k][:3]
    return f'https://huggingface.co/{r}/resolve/{rev}/{f}'


SHA = {'base': '9fa52e37c8293ee02cf277634f8d3a392dc3239b8ccef2315b4c8c9ef223e7fb',
       'opus': '7d58c74a9e962f749bab2ce8073fc385f4a24381b5439bba2bdfc081e4908213',
       'glm': 'e6e6f76a2045ce05b2c519e9c3f7adcae83bfe389a4c762a344ad9bf6f706cfb',
       'kimi': 'ff0649d92045b564daf4e0b9b0e6b21c6b83b2b1b59448554cf778ad206695f7',
       'dsv4f': 'c26538583668e5d950cedc5b952e186ef8d42c85101d70defc692fc14e8cf011',
       'gemini': '71b7a83558ea6032ac53a30675441b49a55d54127f552dccdfe4343c868ced77'}   # HF LFS sha256 (API, 2026-12-13)
RUN_ORDER = ['opus', 'glm', 'kimi', 'base', 'gemini', 'dsv4f']   # PC priority: R1d-01 core three first, then base (ΔNLL), then R3d-03 extras

if __name__ == '__main__':   # bash helper: 'python models_h59.py KEY' -> repo rev file sha
    import sys
    k = sys.argv[1]; print(M[k][0], M[k][1], M[k][2], SHA[k])
