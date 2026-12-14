"""Local haplotype dependence for simulated, common biallelic SNVs.

The model uses anonymous transition counts. It never needs a donor haplotype.
Each linked site is conditioned on its nearest preceding eligible neighbour,
not on an entire chromosome. Rare and low-call sites use independent phase.
"""
from __future__ import annotations

import numpy as np

_GAP = np.array([.025, .10, .22, .5, 1., 2.])
_D = np.array([-1., -.9, -.7, -.4, -.15, 0., .15, .4, .7, .9, 1.])
_SUBSTITUTIONS = np.array([a + "," + b for a in "ACGT" for b in "ACGT" if a != b])
# Generic test parameters only. An explicit aggregate profile supersedes them.
_UNCALIBRATED = np.array([.27, .08, .06, .13, .17, .20, .09])


def normalize_linkage(value):
    """Validate the distance × frequency-gap × signed dependence histogram."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"transitions", "snv_counts", "non_snv"}:
        raise ValueError("invalid linkage calibration keys")
    for name, shape in (("transitions", (3, 7, 11)), ("snv_counts", (12,))):
        values = np.asarray(value[name])
        if (values.shape != shape or values.dtype.kind not in "iu" or
                np.any(values < 0) or np.any(values > 2**40) or
                not (values.reshape(shape[0] if name == "transitions" else 1, -1).sum(1) > 0).all()):
            raise ValueError("invalid linkage counts for " + name)
    if type(value["non_snv"]) is not int or not 0 <= value["non_snv"] <= 2**40:
        raise ValueError("invalid non_snv count")
    return dict(transitions=np.asarray(value["transitions"]).tolist(),
                snv_counts=np.asarray(value["snv_counts"]).tolist(), non_snv=value["non_snv"])


def alleles(rows, seed, chromosome, calibration, assigned):
    """Generate keyed substitutions, keeping mask-specific indels separate."""
    salt = np.random.SeedSequence(int(seed), spawn_key=(941, int(chromosome)))
    u = np.asarray(rows, dtype=np.uint64) + salt.generate_state(1, dtype=np.uint64)[0]
    u = (u ^ (u >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    u = (u ^ (u >> 27)) * np.uint64(0x94d049bb133111eb)
    u = ((u ^ (u >> 31)) >> 11) * (1. / 2**53)
    if calibration is None:
        weights = np.array([1, 3, 1, 1, 1, 3, 3, 1, 1, 1, 3, 1], dtype=float)
        non_snv = .1
    else:
        weights = np.array(calibration["snv_counts"], dtype=float)
        non_snv = calibration["non_snv"] / (calibration["non_snv"] + weights.sum())
    limit = np.where(np.asarray(rows) < assigned, 1., 1.-non_snv)
    cdf = np.cumsum(weights) / weights.sum()
    index = np.searchsorted(cdf, u/limit, side="right")
    result = _SUBSTITUTIONS[np.minimum(11, index)].astype(object)
    # Anonymous non-SNVs are short length-changing placeholders only.
    result[index == 12] = "A,AT"
    return result


def _band(distance):
    return 0 if distance <= 100 else (1 if distance <= 500 else 2)


def _log_odds(p):
    return np.log(p / (1-p))


def _take(pool, count, rng):
    if count == len(pool):
        return pool
    if not count:
        return pool[:0]
    return pool[rng.choice(len(pool), size=count, replace=False)]


class LocalLinkage:
    """First-order phase sampler with exact marginal counts and bounded memory."""

    def __init__(self, n, seed, chromosome, missingness, calibration=None):
        self.n = n
        self.missingness = missingness
        self.previous = None
        self.links = 0
        self.order_rng = np.random.default_rng(np.random.SeedSequence(
            int(seed), spawn_key=(945, int(chromosome))))
        self.table = None if calibration is None else np.asarray(calibration["transitions"], float)
        if self.table is None:
            gap_weights = np.tile(_UNCALIBRATED, (3, 1))
        else:
            gap_weights = self.table.sum(axis=2)
        self.gap_cdf = np.cumsum(gap_weights, axis=1) / gap_weights.sum(axis=1, keepdims=True)

    def arrange(self, positions, eligible, an, mac, bins):
        """Permute complete (AN, MAC, bin) tuples only within eligible SNVs.

        Draw adjacent frequency gaps before phase. This allows very high LD
        without violating the frequency-dependent bound on haplotype overlap.
        Work is capped at 512 candidates per search, even in common-only tests.
        """
        rows = np.flatnonzero(eligible)
        rng = self.order_rng
        for start in range(0, len(rows), 512):
            part = rows[start:start+512]
            if len(part) < 2:
                continue
            odds = _log_odds(mac[part] / an[part])
            unused = np.ones(len(part), dtype=bool)
            order = np.empty(len(part), dtype=np.int64)
            order[0] = rng.integers(len(part))
            unused[order[0]] = False
            for j in range(1, len(part)):
                distance = int(positions[part[j]] - positions[part[j-1]])
                choices = np.flatnonzero(unused)
                if distance > 50000:
                    k = rng.choice(choices)
                else:
                    band = _band(distance)
                    g = int(np.searchsorted(self.gap_cdf[band], rng.random(), side="right"))
                    left, right = (0. if g == 0 else _GAP[g-1]), (3. if g == 6 else _GAP[g])
                    desired = rng.uniform(left, right)
                    gap = np.abs(odds[choices]-odds[order[j-1]])
                    k = choices[np.argmin(np.abs(gap-desired))]
                order[j] = k
                unused[k] = False
            for values in (an, mac, bins):
                values[part] = values[part[order]]

    def _dependence(self, distance, gap, rng):
        if self.table is None:
            # Test-only prior, deliberately not labelled a population fit.
            d = 1. if gap <= .05 or rng.random() < .45 else -1.
            d *= rng.uniform(.85, 1.)
        else:
            row = self.table[_band(distance), np.searchsorted(_GAP, gap)]
            if row.sum() == 0:
                row = self.table[_band(distance)].sum(axis=0)
            d = _D[np.searchsorted(np.cumsum(row), rng.random()*row.sum(), side="right")]
        return float(d) * np.exp(-max(0, distance-2500)/10000)

    def draw(self, position, an, mac, eligible, rng):
        """Return sparse sample indices and dosage states, including missing calls."""
        n = self.n
        missing = self.missingness.draw(n-an//2, rng)
        if mac == 0:
            return np.sort(missing), np.full(len(missing), 3, dtype=np.uint8)
        previous = self.previous
        if eligible and previous is not None and 0 < position-previous[0] <= 50000:
            # 0/1 labels are alleles on the two synthetic haplotypes per person.
            # Mask the currently uncalled individuals before drawing overlap.
            labels = previous[1].copy()
            labels.reshape(n, 2)[missing] = 2
            ones = np.flatnonzero(labels == 1)
            zeros = np.flatnonzero(labels == 0)
            gap = abs(_log_odds(mac/an)-_log_odds(previous[2]))
            d = self._dependence(position-previous[0], gap, rng)
            independent = mac*len(ones)/an
            bound = min(mac, len(ones)) if d >= 0 else max(0, mac-len(zeros))
            overlap = round(independent+abs(d)*(bound-independent))
            hap = np.concatenate((_take(ones, overlap, rng), _take(zeros, mac-overlap, rng)))
            self.links += 1
        else:
            hap = rng.choice(an, size=mac, replace=False)
            if missing.size:
                omitted = np.sort(missing)-np.arange(missing.size)
                hap += 2*np.searchsorted(omitted, hap//2, side="right")
        if eligible:
            labels = np.zeros(2*n, dtype=np.uint8)
            labels[hap] = 1
            if missing.size:
                labels.reshape(n, 2)[missing] = rng.random((len(missing), 2)) < mac/an
            self.previous = (position, labels, mac/an)
        indices, dosage = np.unique(hap//2, return_counts=True)
        if not missing.size:
            return indices, dosage.astype(np.uint8)
        indices = np.concatenate((indices, missing))
        values = np.concatenate((dosage.astype(np.uint8), np.full(len(missing), 3, dtype=np.uint8)))
        order = np.argsort(indices)
        return indices[order], values[order]
