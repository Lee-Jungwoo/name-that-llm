# ours v21-H56: from kirilltym V27 (Apache-2.0); every change is marked "ours v21-H56".
"""Apply a single optional vote only after its IDs, labels and scope are verified."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

import kimi_plan as plan

END_HOURS = 8.8  # ours v21-H56: A's V1 deadline


def apply_vote(path, frame, labels, scores, locked, previous, reference):
    """Check both the request and reply. A changed row must be in the planned queue."""
    q, paired = plan.candidates(scores, labels, previous, locked, reference)
    with np.load(path, allow_pickle=False) as z:
        idx = z["rows"]
        if (
            idx.dtype.kind not in "iu"
            or idx.ndim != 1
            or len(idx) == 0
            or np.any(idx < 0)
            or np.any(idx >= len(frame))
            or z["ids"].tolist() != frame.id.iloc[idx].tolist()
            or z["labels"].tolist() != list(labels)
            or not np.isin(idx, q).all()
        ):
            raise ValueError("Kimi row or label alignment failed")
        compare = z["contrast"]
        if compare.dtype != bool or compare.shape != (len(idx),) or np.any(compare & ~paired[idx]):
            raise ValueError("Unmatched Kimi contrast")
        pred = plan.update(
            frame, labels, scores, previous, locked, idx, z["probe"], z["shift"], compare
        )
    changed = pred != previous
    if np.any(changed & locked):
        raise ValueError("A protected decision was changed")
    return pred, dict(read=len(idx), paired=int(compare.sum()), changed=int(changed.sum()))


def run(
    test,
    output,
    labels,
    base,
    refined,
    posterior,
    started,
    validate,
    root=Path("/kaggle/input"),
    scratch=Path("/kaggle/temp"),
):
    """A failed, skipped or late process always leaves the previous file in place."""
    report = {"status": "skipped"}
    start = time.monotonic()
    try:
        # ours v21-H56: end with A's V1 window, so the four-tag reader starts no later than in A.
        seconds = started + END_HOURS * 3600 - time.time()
        if seconds < plan.PROBE_SECONDS:
            raise TimeoutError("Insufficient time for Kimi")
        plan.verify_inputs(root)
        frame = pd.read_csv(test, dtype={"id": str})
        frame["text"] = frame.text.fillna("").astype(str)
        baseline = validate(output)
        if baseline.id.tolist() != frame.id.tolist():
            raise ValueError("Test order changed")
        current = np.array([labels.index(n) for n in baseline.model])
        scores, locked = plan.decision_scores(refined, base, labels, posterior)
        cache = scratch / "v1-work/kimi_reference.npz"
        ref = plan.load_reference(cache, frame)
        queue, _ = plan.candidates(scores, labels, current, locked, ref)
        if len(queue) < 24:
            raise ValueError("Too few close calls for a Kimi pass")
        # Bound the optional reader independently of the rest of the pipeline.
        stop = start + min(5_000, seconds)
        with TemporaryDirectory(dir=scratch, prefix="kimi-") as wd:
            tmp = Path(wd)
            source = tmp / "plan.npz"
            result = tmp / "result.npz"
            np.savez(
                source,
                ids=frame.id.to_numpy(dtype=str),
                labels=np.asarray(labels, dtype=str),
                scores=scores,
                current=current,
                locked=locked,
            )
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("kimi_worker.py")),
                "--test",
                str(test),
                "--request",
                str(source),
                "--reference",
                str(cache),
                "--output",
                str(result),
                "--deadline",
                str(stop),
                "--root",
                str(root),
            ]
            subprocess.run(
                cmd,
                check=True,
                timeout=max(1.0, stop - time.monotonic()),
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                ),
            )
            chosen, counts = apply_vote(result, frame, labels, scores, locked, current, ref)
            candidate = baseline.copy()
            candidate["model"] = np.asarray(labels)[chosen]
            file = Path(output).with_name(".kimi_candidate.parquet")
            try:
                candidate.to_parquet(file, index=False)
                verified = validate(file)
                if (
                    verified.model.tolist() != candidate.model.tolist()
                    or verified.id.tolist() != frame.id.tolist()
                ):
                    raise ValueError("Kimi candidate changed on readback")
                os.replace(file, output)
            finally:
                file.unlink(missing_ok=True)
            report.update(status="applied", **counts)
    except Exception as exc:
        report["reason"] = repr(exc)[:260]
    report["seconds"] = round(time.monotonic() - start, 1)
    print("Kimi", report, flush=True)
    return report