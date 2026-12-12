"""v21-H41: run kirilltym check_glm.py unchanged, but with LightGBM n_jobs forced to 1 (server is shared; n_jobs=4 thrashed).
Usage (cwd = nbfiles): PYTHONPATH=<lightgbm dir> nice -n 10 python ../run_check_glm.py <check_glm args>"""
import runpy
import sys

import lightgbm as lgb

_fit = lgb.LGBMClassifier.fit


def _one(self, *a, **k):
    self.n_jobs = 1
    return _fit(self, *a, **k)


lgb.LGBMClassifier.fit = _one
sys.argv[0] = "check_glm.py"
runpy.run_path("check_glm.py", run_name="__main__")
