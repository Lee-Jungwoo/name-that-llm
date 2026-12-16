"""v23-H4: version list (number, creation date) for each dataset of kalidenaiarys v5 / dennis6886 v42 (Kaggle API, read-only)."""
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
api = KaggleApi(); api.authenticate()
for ref in sys.argv[1:]:
    o, s = ref.split("/")
    with api.build_kaggle_client() as k:
        r = ApiGetDatasetRequest(); r.owner_slug = o; r.dataset_slug = s
        d = k.datasets.dataset_api_client.get_dataset(r)
    vs = sorted(d.versions, key=lambda v: -v.version_number)
    print(ref, "| current", d.current_version_number, "| dataset id", d.id, "|", "; ".join(f"v{v.version_number} {str(v.creation_date)[:16]}" for v in vs[:4]))
