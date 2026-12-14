"""Optional site exclusions, indexed by the immutable physical genotype row."""
import hashlib
import io
from pathlib import Path

import numpy as np


def excluded_rows(spec, size):
    path = Path(spec["file"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("excluded variant rows checksum mismatch")
    rows = np.load(io.BytesIO(data), allow_pickle=False)
    if (not isinstance(rows, np.ndarray) or rows.dtype != np.dtype("<i8") or rows.ndim != 1
            or (rows.size and (rows[0] < 0 or rows[-1] >= size or np.any(rows[1:] <= rows[:-1])))):
        raise ValueError("excluded variant rows must be sorted unique in-range int64 indices")
    return rows


def exclusion_binding(root, entry):
    """Check that a caller-supplied exclusion list belongs to this container."""
    from .phewas_cache import _cache_path
    import json
    spec = entry["excluded_variant_rows"]
    path = Path(entry["container_directory"]) / "manifest.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["genotype_manifest_sha256"]:
        raise ValueError("excluded variant rows refer to another genotype container")
    bound = dict(file=str(_cache_path(root, spec["file"])), sha256=spec["sha256"],
                 genotype_manifest_sha256=spec["genotype_manifest_sha256"])
    excluded_rows(bound, json.loads(raw)["m"])
    return bound


def filtered_labels(labels, spec):
    # Keep the provider-owned QC vector immutable and share a single copy.
    if spec is None:
        return labels
    rows = excluded_rows(spec, len(labels))
    if not len(rows):
        return labels
    values = np.asarray(labels).copy()
    values[rows] = "FAIL"
    values.setflags(write=False)
    return values
