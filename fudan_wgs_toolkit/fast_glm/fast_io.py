"""Gene result tables, receipt hashes and atomic JSON publication."""

import os, csv, gzip, json, hashlib
from pathlib import Path
import numpy as np


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_genes(root, block, m, answer, raw=None, *, skipped=()):
    arr, names, extra, paired = answer
    missing = set(skipped)
    if missing != set(np.flatnonzero(np.isnan(arr).all(axis=(1, 2)))) or any(
        not np.isfinite(row).all() for i, row in enumerate(arr) if i not in missing
    ):
        raise ValueError("gene probabilities and skipped mask indices disagree")
    sub = [f + "-Disruptive" for f in names[: 4 if m.binary else 12 : 2]]
    columns = getattr(block, "annotation_names", ()) if raw is not None else ()
    more = [f + "-" + c for f in names[: 4 if m.binary else 12 : 2] for c in columns]
    if raw is not None:
        for j, values in zip(block.jobs, raw, strict=True):
            width = len(sub) + (0 if j["kind"] == "coding" else len(more))
            if values.shape != (m.t, width):
                raise ValueError("annotation output does not match the mask and channel names")
    data = []
    n = 0
    for i, j in enumerate(block.jobs):
        a, b = j["start"], j["stop"]
        data.append(
            [
                j["id"],
                j["kind"],
                j["gene_name"],
                j["category"],
                int(block.chromosome),
                b - a,
                2.0 * m.n * float(block.maf[a:b].sum()),
            ]
        )
    with gzip.open(root / "genes.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "trait_index",
                "job_id",
                "kind",
                "Gene name",
                "Category",
                "Chr",
                "#SNV",
                "cMAC",
                *names,
                *sub,
                *more,
            ]
        )
        for t in range(m.t):
            for i, meta in enumerate(data):
                if i in missing:
                    w.writerow([t, *meta, *(["NA"] * (len(names) + len(sub) + len(more)))])
                    continue
                z = extra[i][t].tolist() if i in extra else [""] * len(sub)
                annotations = [""] * len(more)
                if more and block.jobs[i]["kind"] != "coding":
                    annotations = raw[i][t].reshape(len(sub), -1)[:, 1:].ravel().tolist()
                    n += len(annotations)
                w.writerow([t, *meta, *arr[i, t].tolist(), *z, *annotations])
                n += len(names) + (len(sub) if i in extra else 0)
    counts = dict(
        genes=len(block.jobs),
        pvalues=n,
        omnibus=m.t * (len(block.jobs) - len(missing)),
        paired_missense=paired,
        missense=len(extra),
    )
    if missing:
        counts.update(skipped_omnibus=m.t * len(missing), skipped_indices=sorted(missing))
    return counts


def write_json(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, p)
