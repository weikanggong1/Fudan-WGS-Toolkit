"""Align tabular traits to each chromosome before fitting independent GLMs."""

import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ..identity import validate_sample_pairs
from ..rint import rank_inverse_normal_tensor
from .fast_engine import fit, require


def _read(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    require(
        header[:2] == ["FID", "IID"] and len(set(header)) == len(header) and all(header),
        "CSV needs FID,IID and distinct named columns",
    )
    na = {name: ["", "NA", "NaN", "nan", ".", "N/A"] for name in header[2:]}
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
        na_values=na,
        dtype={k: str if k in header[:2] else np.float64 for k in header},
    )
    require(list(df.columns) == header and isinstance(df.index, pd.RangeIndex), "malformed CSV")
    validate_sample_pairs(df[["FID", "IID"]].to_numpy(dtype=str), where="CSV sample pairs")
    df = df.set_index(["FID", "IID"], verify_integrity=True)
    require(not np.isinf(df.to_numpy(dtype=np.float64)).any(), "infinite input value")
    return df


def inputs(paths, columns, covariates_by_trait):
    cov = _read(paths["covariates"])
    traits = {}
    for family in ("continuous", "binary"):
        if family not in paths:
            continue
        frame = _read(paths[family])
        selected = columns[family]
        if selected is not None:
            require(
                len(selected) > 0
                and len(set(selected)) == len(selected)
                and set(selected) <= set(frame),
                "expected unique phenotype column names",
            )
            frame = frame[list(selected)]
        require(len(frame.columns) > 0, "empty phenotype table")
        if family == "binary":
            for name in frame:
                require(
                    frame[name].dropna().isin([0, 1]).all(), "binary labels must be 0, 1 or missing"
                )
        traits[family] = frame
    names = set().union(*(set(frame.columns) for frame in traits.values()))
    require(set(covariates_by_trait) <= names, "unknown phenotype in covariate mapping")
    for setting in covariates_by_trait.values():
        require(
            isinstance(setting, (list, tuple))
            and len(setting) == len(set(setting))
            and set(setting) <= set(cov),
            "invalid covariate list",
        )
    return cov, traits


def models(pairs, tables, settings, device):
    """Return sorted row groups and reusable model batches with explicit trait axes."""
    cov, traits = tables
    axis = pd.MultiIndex.from_arrays(pairs.T, names=["FID", "IID"])
    cp = cov.index.get_indexer(axis)
    grouped = {}
    cuts = settings["covariates_by_trait"]
    for family, frame in traits.items():
        tp = frame.index.get_indexer(axis)
        shared = np.flatnonzero((cp >= 0) & (tp >= 0))
        require(
            len(shared) > 0,
            "no common FID/IID pairs between chromosome, phenotype and covariate files",
        )
        designs = {}
        for name in frame:
            cols = tuple(cuts.get(name, cov.columns))
            designs.setdefault(cols, []).append(name)
        for cols, names in designs.items():
            data = cov[list(cols)].to_numpy(dtype=np.float64)
            eligible = shared[np.isfinite(data[cp[shared]]).all(axis=1)]
            require(len(eligible) > 2, "insufficient complete covariate rows")
            available = family == "continuous" and settings["continuous_missing"] == "drop"
            partitions = {}
            for name in names:
                key = (
                    np.packbits(np.isfinite(frame[name].to_numpy()[tp[eligible]])).tobytes()
                    if available
                    else b""
                )
                partitions.setdefault(key, []).append(name)
            for key, subset in partitions.items():
                rows = (
                    eligible[
                        np.unpackbits(np.frombuffer(key, dtype="u1"), count=len(eligible)).astype(
                            bool
                        )
                    ]
                    if key
                    else eligible
                )
                require(len(rows) > 2, "too few observed phenotypes")
                x, design = _design(data[cp[rows]], cols)
                require(len(rows) > x.shape[1] + 1, "insufficient residual degrees of freedom")
                batch = settings[family + "_batch"]
                if settings["analysis"] != "gene":
                    batch = min(batch, 32)
                group = grouped.setdefault(rows.tobytes(), (rows, []))[1]
                axis_hash = hashlib.sha256(np.ascontiguousarray(pairs[rows]).tobytes()).hexdigest()
                for start in range(0, len(subset), batch):
                    labels = subset[start : start + batch]
                    y = frame[labels].to_numpy()[tp[rows]].copy(order="F")
                    counts = np.isnan(y).sum(0)
                    if family == "binary":
                        y[np.isnan(y)] = 0
                    else:
                        X = torch.as_tensor(x, dtype=torch.float64, device=device)
                        for k in range(len(labels)):
                            miss = np.isnan(y[:, k])
                            require(not miss.all(), "phenotype has no observed samples")
                            if miss.any():
                                y[miss, k] = y[~miss, k].mean()
                            y[:, k] = (
                                continuous_paper_transform(y[:, k], X, device=device)[0]
                                .cpu()
                                .numpy()
                            )
                    model = fit(x, y, family)
                    info = dict(
                        family=family,
                        traits=labels,
                        indices=[frame.columns.get_loc(name) for name in labels],
                        n=len(rows),
                        sample_axis_sha256=axis_hash,
                        source_n=len(pairs),
                        matched_n=len(shared),
                        imputed=counts.tolist(),
                        design=design,
                        fit=model.audit,
                    )
                    group.append(SimpleNamespace(model=model, axis=info, family=family))
    return list(grouped.values())


def _design(raw, names):
    """Add intercept, standardize numerical fixed effects and drop redundancies.

    Standardization preserves the exact fixed-effect span. Removing a constant
    sex column in a sex-specific trait preserves that span rather than excluding
    the entire phenotype. Retained/dropped columns and transformations are saved.
    """
    raw = np.asarray(raw, dtype=np.float64)
    center, scale = raw.mean(0), raw.std(0)
    candidates = np.column_stack(
        (np.ones(len(raw)), (raw - center) / np.where(scale > 0, scale, 1))
    )
    labels = ["Intercept", *names]
    retained, orthogonal = [], []
    for index in range(candidates.shape[1]):
        value = candidates[:, index].copy()
        original = np.linalg.norm(value)
        for vector in orthogonal:
            value -= vector * np.dot(vector, value)
        # A second pass avoids false admission of a nearly redundant column.
        for vector in orthogonal:
            value -= vector * np.dot(vector, value)
        norm = np.linalg.norm(value)
        if original and norm > original * 1e-10:
            retained.append(index)
            orthogonal.append(value / norm)
    return candidates[:, retained], dict(
        covariate_names=[labels[i] for i in retained],
        dropped_covariate_names=[labels[i] for i in range(len(labels)) if i not in retained],
        raw_covariate_names=list(names),
        center=center.tolist(),
        scale=scale.tolist(),
    )


def continuous_paper_transform(phenotype, covariates, *, device="cpu"):
    """OLS residual -> average-tie Blom RINT -> original phenotype sample SD.

    The Gaussian null contains the same fixed covariates. Use FP64 for ranking.
    """
    y = torch.as_tensor(phenotype, dtype=torch.float64, device=device)
    x = torch.as_tensor(covariates, dtype=torch.float64, device=device)
    if (
        y.ndim != 1
        or len(y) < 3
        or x.ndim != 2
        or x.shape[0] != len(y)
        or x.shape[1] < 1
        or x.shape[1] >= len(y)
        or not bool(torch.isfinite(y).all())
        or not bool(torch.isfinite(x).all())
        or int(torch.linalg.matrix_rank(x)) != x.shape[1]
    ):
        raise ValueError("paper transform requires finite aligned full-rank covariates")
    sd = y.std(correction=1)
    if not bool(torch.isfinite(sd)) or float(sd) <= 0:
        raise ValueError("continuous phenotype has zero variance")
    coefficients = torch.linalg.lstsq(x, y, driver="gels").solution
    residual = y - x @ coefficients
    if float(residual.std(correction=1)) <= torch.finfo(y.dtype).eps * max(1.0, float(sd)):
        raise ValueError("continuous phenotype has zero residual variance")
    transformed = rank_inverse_normal_tensor(residual, device=device) * sd
    return transformed, dict(
        transform="OLS_residual_RINT_original_sd",
        rint_offset=0.375,
        sd_correction=1,
        original_sd=float(sd),
    )
