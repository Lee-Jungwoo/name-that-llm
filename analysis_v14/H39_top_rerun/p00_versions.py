"""v14-H39: Kaggle 커널의 지금 버전 번호와 마지막 실행 시각을 읽는다(가벼운 API 호출만).

사용: .venv/bin/python analysis_v14/H39_top_rerun/p00_versions.py <ref 목록 파일> <출력 tsv>
"""
import sys

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest


def main():
    refs = [l.strip() for l in open(sys.argv[1]) if l.strip() and '/' in l]
    api = KaggleApi()
    api.authenticate()
    rows = []
    with api.build_kaggle_client() as kc:
        for ref in refs:
            user, slug = ref.split('/', 1)
            req = ApiGetKernelRequest()
            req.user_name = user
            req.kernel_slug = slug
            try:
                md = kc.kernels.kernels_api_client.get_kernel(req).metadata
                rows.append(f"{ref}\t{md.current_version_number}\t{md.last_run_time}\t{md.is_private}")
            except Exception as e:  # noqa: BLE001
                rows.append(f"{ref}\tERR\t{type(e).__name__}: {str(e)[:120]}\t")
    with open(sys.argv[2], 'w') as f:
        f.write("ref\tcurrent_version\tlast_run_time\tis_private\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == '__main__':
    main()
