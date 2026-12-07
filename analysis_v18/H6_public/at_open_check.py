"""v18-H6 00:00 직후 push 전 점검 (design 6.1-1·2). 노트북 코드와 메타데이터만 다시 받는다(가중치 받지 않음).

1) 원본 판(lightningv08 버전 22, kozykappa 버전 25)을 다시 받아 make_record.json의 sha256과 대조
2) kernel_A·kernel_Ap·kernel_B 메타데이터의 입력이 모두 아직 열려 있는지(dataset 파일 수 > 0, kernel 출력 상태 COMPLETE, model 인스턴스 조회)
3) GO / NO-GO 한 줄: A가 NO-GO면 A′, 둘 다면 C(design 5장)

사용: .venv/bin/python analysis_v18/H6_public/at_open_check.py   (출력은 out/v18/H6/at_open/<시각>/, 로그는 화면)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "out/v18/H6/at_open"
KG = str(ROOT / ".venv/bin/kaggle")
SRC = {"A": "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote/22", "Ap": "kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue/25",
       "B": "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote/22"}


def main():
    api = KaggleApi()
    api.authenticate()
    import time
    out = OUT / time.strftime("%Y%m%d-%H%M%S")   # 부를 때마다 새로 받음
    out.mkdir(parents=True, exist_ok=True)
    verdict = {}
    seen = {}
    for v, ref in SRC.items():
        rec = json.loads((HERE / f"kernel_{v}/make_record.json").read_text())
        d = out / ref.replace("/", "_")
        if not d.exists():
            d.mkdir(parents=True)
            r = subprocess.run([KG, "kernels", "pull", ref, "-p", str(d), "-m"], capture_output=True, text=True)
            print(f"[{v}] pull {ref}: {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}")
        nb = [p for p in d.glob("*.ipynb")]
        sha = hashlib.sha256(nb[0].read_bytes()).hexdigest() if nb else None
        same = sha == rec["src_ipynb_sha256"]
        print(f"[{v}] 원본 sha256 {str(sha)[:16]} vs 만든 때 {rec['src_ipynb_sha256'][:16]} -> {'같음' if same else '다름(make_kernel.py로 다시 만들고 check_kernel.py)'}")
        meta = json.loads((HERE / f"kernel_{v}/kernel-metadata.json").read_text())
        missing = []
        for k in ("dataset_sources", "kernel_sources", "model_sources"):
            for s in meta.get(k, []):
                if s in seen:
                    if not seen[s]:
                        missing.append(s)
                    continue
                okk = False
                try:
                    if k == "dataset_sources":
                        okk = len(getattr(api.dataset_list_files(s, page_size=5), "files", []) or []) > 0
                    elif k == "kernel_sources":
                        okk = "COMPLETE" in str(getattr(api.kernels_status(s), "status", ""))
                    else:
                        api.model_instance_get(s.rsplit("/", 1)[0])
                        okk = True
                except Exception as e:  # noqa: BLE001
                    print(f"   조회 실패 {s}: {repr(e)[:120]}")
                seen[s] = okk
                if not okk:
                    missing.append(s)
        verdict[v] = dict(same_src=same, missing=missing, go=not missing)
        print(f"[{v}] 입력 {sum(len(meta.get(k, [])) for k in ('dataset_sources', 'kernel_sources', 'model_sources'))}개 중 빠짐 {len(missing)}: {missing}")
    (out / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
    pick = "A" if verdict["A"]["go"] else ("Ap" if verdict["Ap"]["go"] else "C")
    print(f"== AT OPEN: A {'GO' if verdict['A']['go'] else 'NO-GO'}, A′ {'GO' if verdict['Ap']['go'] else 'NO-GO'}, B {'GO' if verdict['B']['go'] else 'NO-GO'} → 첫 push {pick} ==")
    sys.exit(0)


if __name__ == "__main__":
    main()
