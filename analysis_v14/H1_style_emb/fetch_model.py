"""실험 14-H1 모델 받기 (design.md 2장, 점검 F1). torch venv(huggingface_hub 있음)로 실행합니다.

StyleDistance/styledistance를 리비전 고정으로, 설계 2장의 파일(가중치·설정·README)만 out/v14/H1/styledistance/에 받습니다.
인증 토큰은 쓰지 않습니다(token=False). trust_remote_code는 어디에서도 쓰지 않습니다(이 스크립트는 모델을 읽지도 않음).
F1: config.json에 auto_map 없음, architectures == ["RobertaModel"], 1_Pooling/config.json pooling_mode_mean_tokens true,
    받은 폴더에 .py·.bin·.pkl 없음, 받은 리비전 = 고정 리비전. model.safetensors sha256과 README의 license 줄을 적습니다.

사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H1_style_emb/fetch_model.py
"""
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

ROOT = Path(__file__).resolve().parents[2]
REPO = "StyleDistance/styledistance"
REV = "b7df5f0b0480773c097ba3121d83ca32b71015ca"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.json", "merges.txt", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json", "README.md"]
DST = ROOT / "out/v14/H1/styledistance"
DONE, FAIL = "### H1 모델 받기 끝", "### H1 모델 받기 실패"


def log(*a):
    print(*a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download
    log(f"== 모델 받기: {REPO} @ {REV} -> {DST.relative_to(ROOT)} (huggingface_hub {huggingface_hub.__version__}, token=False)")
    log(f"  allow_patterns {FILES}")
    path = snapshot_download(REPO, revision=REV, allow_patterns=FILES, local_dir=str(DST), token=False)
    log(f"  snapshot_download 반환 경로 {path} ({time.time() - t0:.1f}초)")

    info = HfApi().model_info(REPO, revision=REV, files_metadata=True, token=False)
    rev_ok = info.sha == REV
    log(f"  model_info(revision 고정).sha {info.sha} = 고정 리비전 {tf(rev_ok)}")
    lfs = {s.rfilename: (s.lfs.sha256 if getattr(s, "lfs", None) else None) for s in info.siblings}
    log(f"  저장소의 파일 목록 (참고): {sorted(lfs)}")

    # F1 점검
    ok = rev_ok
    got = sorted(str(p.relative_to(DST)) for p in DST.rglob("*") if p.is_file() and ".cache" not in p.parts)
    miss = [f for f in FILES if f not in got]
    extra = [f for f in got if f not in FILES]
    log(f"  받은 파일 {len(got)}개: {got}")
    log(f"  빠진 파일 {miss}, 목록 밖 파일 {extra}")
    ok &= not miss and not extra
    bad = sorted(str(p.relative_to(DST)) for p in DST.rglob("*") if p.is_file() and p.suffix in (".py", ".bin", ".pkl", ".pickle"))
    log(f"  .py·.bin·.pkl 파일 (.cache 포함 전체 폴더): {bad} -> {'없음' if not bad else '있음'}")
    ok &= not bad
    cfg = json.loads((DST / "config.json").read_text(encoding="utf-8"))
    am = "auto_map" in cfg
    arch = cfg.get("architectures")
    log(f"  config.json: auto_map 있음 {tf(am)}, architectures {arch}, model_type {cfg.get('model_type')}, "
        f"hidden_size {cfg.get('hidden_size')}, max_position_embeddings {cfg.get('max_position_embeddings')}")
    ok &= (not am) and arch == ["RobertaModel"]
    pool = json.loads((DST / "1_Pooling/config.json").read_text(encoding="utf-8"))
    log(f"  1_Pooling/config.json: {pool}")
    mean_only = pool.get("pooling_mode_mean_tokens") is True and not any(
        v is True for k, v in pool.items() if k.startswith("pooling_mode") and k != "pooling_mode_mean_tokens")
    ok &= mean_only
    sbc = json.loads((DST / "sentence_bert_config.json").read_text(encoding="utf-8"))
    mods = json.loads((DST / "modules.json").read_text(encoding="utf-8"))
    log(f"  sentence_bert_config.json: {sbc} | modules.json 종류: {[m.get('type') for m in mods]}")
    norm_mod = any("Normalize" in str(m.get("type")) for m in mods)
    log(f"  modules.json에 Normalize 층 {tf(norm_mod)} (설계 3.2: 정규화하지 않은 평균을 저장, 3.3에서 L2 정규화)")
    h = sha256(DST / "model.safetensors")
    lfs_ok = lfs.get("model.safetensors") == h
    log(f"  model.safetensors sha256 {h} ({(DST / 'model.safetensors').stat().st_size} 바이트) | "
        f"저장소 LFS sha256과 같음 {tf(lfs_ok)}")
    ok &= lfs_ok
    readme = (DST / "README.md").read_text(encoding="utf-8")
    lic = [l.strip() for l in readme.splitlines() if l.strip().lower().startswith("license")]
    log(f"  README license 줄: {lic}")
    ok &= any(l.replace(" ", "").lower() == "license:mit" for l in lic)
    tc = json.loads((DST / "tokenizer_config.json").read_text(encoding="utf-8"))
    log(f"  tokenizer_config.json: tokenizer_class {tc.get('tokenizer_class')}, model_max_length {tc.get('model_max_length')}, "
        f"auto_map 있음 {tf('auto_map' in tc)}")
    ok &= "auto_map" not in tc
    log(f"  F1 -> {'맞음' if ok else '틀림'}")
    if not ok:
        log(f"{FAIL}: F1 어긋남")
        sys.exit(2)
    log(f"{DONE} ({time.time() - t0:.1f}초)")


def tf(v):
    return "참" if v else "거짓"


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
