"""v20-H6: scan.json(코드·메타데이터) + web_versions.json(커널 best LB·판 목록)을 합쳐 sources_table.md를 쓴다.

사용: .venv/bin/python -I analysis_v20/H6_pubscan/make_table.py out/v20/H6 analysis_v20/H6_pubscan/sources_table.md
"""
import json
import sys
from pathlib import Path

# 0.730 줄기(lightningv08 V22 / mathleteutd V8 / kozykappa) 대비 바뀐 것 한 줄 — 노트북 첫 셀·마크다운을 읽고 손으로 적음
CHANGE = {
    "flexonafft/ntl-when-the-ensemble-disagrees": "Exp 89: GLM 우도 조정 크기를 우도 머리 확신도로 0.85~1.15배(결정 층)",
    "aikhmelnytskyy/0-730-glm-queue-ramp-tiebreak-cl6-cl5": "V8 스택 그대로 + 작은 판독기 cl6(Llama-3.2-3B)·cl5(4개) 형제 동률 깨기(차 < 0.3, 우리 p ≥ 0.7, 0.3 cl6 + 0.7 cl5), 입력 +3(49)",
    "yiyanghhh/ntl-0-730-tiebreak-cl6-cl5-guarded": "위 tie-break 사본 + 가드",
    "yiyanghhh/ntl-0-730-v26-guarded": "lightningv08 최신판(V22 + GPT 형제 보정, Qwen 동의 조건) 사본",
    "yiyanghhh/ntl-0730-stack": "lightningv08 최신판 사본",
    "orel1986/auto-name-that-0-730-qwen3-8-27b-20261209": "lightningv08 최신판 사본",
    "afantihust/ntl-0730-canonical-fork": "lightningv08 최신판 사본",
    "mobeenfatimah/0-730-qwen3-8-27b-pb115-54-feature-glm-vote": "lightningv08 V22 계열 사본",
    "zhurunda/name-that-llm-k26-public-0730": "lightningv08 V22 계열 사본",
    "leoprovorov/better-call-pool-0-730-pinned": "V22 바이트 사본 + Open Pool 판 20 고정(비공개 사본), GLM 조각 jinghengwu — 우리 Av20c와 같은 생각",
    "dennis6886/name-that-llm-glm-review-and-sibling-odds": "V22 ±2.5 가지 + 형제 margin 문턱을 GLM 지지 1.00 / 아니면 0.65(결정 층)",
    "ozertuu/0-730-residual-sibling-gating-pb115-hybrid": "v114~117: PB-115 C 0.020·LGB5·alpha 0.50→0.62·mw 1.2·Sinkhorn 0.35(머리·결정 층)",
    "souvikdbiswas/ntl-0731-pb115-byod": "ozertuu v114 사본(BYOD 이미지)",
    "souvikdbiswas/ntl-0731-pb115-gated": "ozertuu v114 사본",
    "souvikdbiswas/ntl-probe-t3": "ozertuu v114 사본(탐침)",
    "huanansu/ntl-oz": "ozertuu v114 사본",
    "masumhuq/ntl-consensus-fork-1207": "ozertuu v114 사본",
    "bigbag1983/ntl-0730-forkc": "ozertuu v110 사본(셋째 추첨)",
    "bigbag1983/ntl-0730-forkd": "lightningv08 계열 사본",
    "frogness/ntl-731-upgrade-fork": "V8 + Guarded Bagged PB-115 + tanh/4 램프 감쇠 + 5-ban 따옴표 마스크(제목 0.731+)",
    "zhurunda/name-that-llm-k27-public-0731": "frogness 0.731+ 사본",
    "darkspaceqyf/ntl-0731": "frogness 0.731+ 사본",
    "souvikdbiswas/ntl-0731-sota-cv": "frogness 0.731+ 사본",
    "zhurunda/name-that-llm-k28-public-0730": "mathleteutd V8 깨끗한 재현 + 동반 5-fold OOF 데이터셋",
    "elvisgem/ntl-0731-repro": "V8 + 형제 odds 문턱 0.8 → 0.6",
    "xiaohuab/ntl-0734x-compw0": "V8 + 둘째 타이포그래피(따옴표) 마스크(결정 층)",
    "haomingyang0629/ntl-0731-quotemask-20261207": "V8 + 따옴표 마스크(옛 판, 12-08 뒤 새 판 없음)",
    "kouxiang/ntl-r51-flexonafft-oof-calib-fork": "flexonafft Exp 82: 공개 L24 OOF로 맞춘 LR 보정 40% 섞기(결정 층), 입력 47",
    "ghazarosbarseghyan91/ntl-0730-queue-ramp": "연구 노트 + 바닥판 v3 = kozykappa 0.731exp 바이트 사본(LB 0.729); v4·v5 다른 0.731 제목 사본 0.723·0.721",
    "ye070301/name-that-llm-w14-v16-glm-coverage-60": "V1 GLM 덮개 상한 55% → 60%",
    "ye070301/name-that-llm-w13-pb115-lineup-v7": "Stage-3 같은 프롬프트 묶음 안 헝가리안 유일 라벨 배정(TF-IDF 유사도 ≥ 0.92, 6~18 묶음)",
    "arbaazk/name-that-llm-apex-sota-705-grandmaster-ensemble": "hcluo8888 동의 가드 램프 + 프롬프트 밖 스타일 거부, 자체 학습 입력 3개(49)",
    "mzishran/name-that-llm-the-actual-challenger": "V5.1 프롬프트 사이 구절 증거(결정 층), 입력 43",
    "dhananjayk2609/name-that-llm-style-fingerprints-llm-ensemble": "스타일 지문 설명 + part B = 공개 스택 그대로 실행(v27 V22 0.728, v32 frogness)",
    "ramprasadatluri/name-that-llm-multi-backbone-hybrid-ensemble": "native-first Stage 1 + CPU 스타일 LGBM + PB-115 + 이웃 충돌(제목 목표 0.731+)",
    "asteriospanoras/0-728-which-llms-look-alike-error-map-and-ideas": "오류 지도 + areebbb 0.730 lineup 코드 그대로",
    "takahirookayama/ntl-0721-prefixc": "0.716~0.721 계열 연구(prefixC)",
    "navigator63/ntl-repro730-pack": "0.730 + V1 --pack(우리 A′와 같은 생각, 커널 best 0.725)",
    "huanansu/ntl-mix20": "V8 대조(입력만 바꿈) 변형", "huanansu/ntl-sink28": "V8 Sinkhorn 0.28", "huanansu/ntl-sink32": "V8 Sinkhorn 0.32",
    "huanansu/ntl-sink35": "V8 Sinkhorn 0.35", "huanansu/ntl-xspaced": "V8 대조 변형", "huanansu/ntl-dennis": "V8 + dennis 형제 odds 변형",
    "xiewenwei29/name-that-llm-w13-margin-veto": "kozykappa 줄기 사본 + margin veto 연구", "xiewenwei29/name-that-llm-w14-public-code": "kozykappa 줄기 사본",
    "navigator63/ntl-qwen38-27b-reader-evidence": "27B Run 6A-closest fold0 어댑터 하나만(혼자 LB 0.648, fold0 정직 BA 0.711)",
    "navigator63/ntl-qwen38-27b-fold0-oof": "위 어댑터로 fold0 540행 OOF 로짓 내기",
    "navigator63/ntl-openpool-v20-effect": "CPU 탐침: 풀 판 19 vs 20 TF-IDF SVC",
    "navigator63/ntl-kimi-ystsuji-probe": "CPU 탐침: ystsuji 행이 Kimi만 돕나",
    "ozertuu/llm-dual-embedding-lora-qwen3-8-27b-gsq": "0.684 옛 계열 재실행(입력 33)",
    "arbaazk/name-that-llm-qwen3-embed-8b-trainer": "Qwen3-Embedding-8B 2단 QLoRA 학습(7.2h): plain OOF 0.5246, k18 결합 0.6290",
    "arbaazk/name-that-llm-q14-two-stage-qlora-v2": "Qwen3-14B-Base 2단 NF4 QLoRA 이어 학습(10.6h): plain OOF 0.5601, k18 결합 0.6602",
    "aikhmelnytskyy/name-that-llm-cl5-selected-tpu-public": "cl5 작은 판독기 5개 TPU 5-fold 학습",
    "aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public": "cl6 Llama-3.2-3B LoRA24 TPU 5-fold 학습(OOF 0.593)",
    "aikhmelnytskyy/name-that-llm-build-pool-publicv2": "공개 데이터로 풀 짓기(CPU)",
    "qiuzilang/67canteen": "Qwen3.8-27B 52층 FullTwin 학습 전용(6.5h)", "huang70/67canteen": "위와 같은 계열 학습(6.1h)",
    "serzhharutyunyan777/name-that-llm-starter-notebook": "옛 Apex 계열 시작 노트북(입력 38)",
}
FAMILY = [
    (("zangty/ntl724a", "jessiemccree/ntl724a"), "0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank)"),
    (("andreshzapke/",), "자체 Qwen3 LoRA·스타일 연구(0.43 줄)"),
    (("hansleestahl/",), "CPU 게이트 판(0.35 줄)"),
    (("souvikdbiswas/ntl-probe-img",), "이미지 탐침(입력 0)"),
]


def change(ref):
    if ref in CHANGE:
        return CHANGE[ref]
    for pre, txt in FAMILY:
        if ref.startswith(pre):
            return txt
    return "0.730 줄기 아님(자체·연습)"


def main(h6, out):
    h6 = Path(h6)
    S = {r["ref"]: r for r in json.loads((h6 / "scan.json").read_text())}
    W = json.loads((h6 / "web_versions.json").read_text())
    rows = []
    for ref, w in W.items():
        s = S[ref]
        nv = w["new_versions"]
        run_h = max([x["run_s"] or 0 for x in nv] + [0]) / 3600
        claim = []
        if s.get("title_scores"):
            claim.append("제목 " + "/".join(sorted(set(s["title_scores"]))))
        import re
        fm = re.findall(r"0\.7[0-9]{2}\+?", s.get("first_md", "")[:400])
        if fm:
            claim.append("첫 셀 " + "/".join(dict.fromkeys(fm)))
        rows.append((w["best"] or 0, ref, w, s, run_h, "; ".join(claim) or "—"))
    rows.sort(key=lambda r: (-r[0], r[1]))
    L = ["| # | 노트북 (올린 이/slug) | 최신 판 | 12-08 06시 뒤 판(완료) | 라이선스 | 주장 점수(제목·첫 셀) | 근거: Kaggle 커널 best LB | 0.730 줄기 대비 바뀐 것 | 입력 수 | 커밋 실행 최대(h) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for i, (b, ref, w, s, rh, claim) in enumerate(rows, 1):
        nv = w["new_versions"]
        ok = sum(1 for x in nv if x["status"] == "COMPLETE")
        best = f"{w['best']:.3f}" if w["best"] else "없음(제출 연결 없음)"
        acc = "TPU" if s.get("tpu") else ("GPU" if s.get("gpu") else "CPU")
        L.append(f"| {i} | `{ref}` | v{w['latest_v']} | {len(nv)} ({ok}) | Apache 2.0 | {claim} | {best} | {change(ref)} | {s['n_inputs']} | {rh:.2f} {acc} |")
    Path(out).write_text("\n".join(L) + "\n")
    print(len(rows), "rows ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
