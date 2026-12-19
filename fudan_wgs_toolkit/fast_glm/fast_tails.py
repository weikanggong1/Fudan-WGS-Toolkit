"""FP64 STAAR score-tail probabilities, Cauchy combinations and mask merges.

The shared SKAT solver takes a complete spectrum per weight and a distinct
residual variance per trait. The formulas follow STAAR 0.9.9 (4bbf77b).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, gammaincc

FIELDS = ("SKAT(1,25)", "STAAR-S(1,25)", "SKAT(1,1)", "STAAR-S(1,1)",
          "Burden(1,25)", "STAAR-B(1,25)", "Burden(1,1)", "STAAR-B(1,1)",
          "ACAT-V(1,25)", "STAAR-A(1,25)", "ACAT-V(1,1)", "STAAR-A(1,1)",
          "ACAT-O", "STAAR-O")
BINARY_FIELDS = FIELDS[4:8] + ("STAAR-B",)
CENTRAL = 1e-3


def _score_cauchy(p):
    # The internal native CCT uses the reciprocal approximation only < 1e-16.
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(p < 1e-16, (1./np.pi)/p, np.tan((.5-p)*np.pi))


def _sf_cauchy(t):
    # Stable even if 1 - cdf(t) would round to zero.
    return np.arctan2(1., t)/np.pi


def cct(p, *, binary=False):
    """R-level equal-weight combination reduced over the final axis."""
    p = np.asarray(p, dtype=np.float64)
    if binary:
        active = np.isfinite(p) & (p < 1)
        p = np.where(active, p, .5)
        valid = np.any(active & (p > 0), axis=-1)
        value = _sf_cauchy(_score_cauchy(p).sum(axis=-1) /
                           np.maximum(active.sum(axis=-1), 1))
        return np.where(valid, value, 1.)
    if np.any(~np.isfinite(p) | (p < 0.) | (p > 1.)):
        raise ValueError("nonfinite or invalid continuous p-value")
    zeros = (p == 0).any(axis=-1)
    ones = (p == 1).any(axis=-1)
    if np.any(zeros & ones):
        raise ValueError("both zero and one in CCT")
    return np.where(ones, 1., np.where(zeros, 0., _sf_cauchy(_score_cauchy(p).mean(axis=-1))))


def binary_combine(P):
    """Build Burden, unannotated STAAR-B weights and their joint omnibus."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 2 or np.any((P < 0) | (P > 1)):
        raise ValueError("expected T by 2 binary raw burden probabilities")
    out = np.empty((len(P), 5))
    out[:, 0:4:2] = P
    out[:, 1:4:2] = np.where((P > 0) & (P < 1), P, 1.)
    out[:, 4] = cct(P, binary=True)
    return out


def _missense(base, disruptive, binary):
    out = np.array(base, copy=True, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != (5 if binary else 14):
        raise ValueError("unexpected missense table shape")
    if disruptive is None:
        return out
    other = np.asarray(disruptive, dtype=np.float64)
    if other.shape != out.shape:
        raise ValueError("disruptive and parent masks must have the same traits")
    k = 4 if binary else 12
    a, b = out[:, :k:2], other[:, :k:2]
    out[:, 1:k:2] = cct(np.stack((a, b), axis=-1), binary=binary)
    out[:, -1] = cct(np.concatenate((a,b), axis=1), binary=binary)
    # ACAT-O stays the base mask's own six-primitives omnibus.
    return out


def missense(base, disruptive):
    return _missense(base, disruptive, False)


def binary_missense(base, disruptive):
    return _missense(base, disruptive, True)


def imhof_center(eigenvalues, q):
    """Invert the weighted chi-square characteristic function near its mean.

    Rotate the positive integration ray down by pi/6 without crossing the
    imaginary-axis branch points. The origin's pole contributes -1/6.
    For z=t*lambda/||lambda||, the modulus of each denominator squared is
    1-2z+4z². This rotation damps the integrand even for one or two weights.
    Integration inputs are the same complete thresholded spectrum as SKAT.
    """
    a = np.asarray(eigenvalues, dtype=np.float64)
    a = a[a > 0]
    if not len(a) or q <= 0:
        raise ValueError("positive spectrum and statistic required")
    if len(a) == 1:
        return float(2*ndtr(-math.sqrt(q/a[0]))), 0.
    norm = math.sqrt(float(a @ a))
    a = a/norm
    q = float(q/norm)
    delta = q-float(a.sum())
    if abs(delta) > .4:
        raise ArithmeticError("inversion requested outside the central band")
    rt = math.sqrt(3.)
    def integrand(u):
        if u == 0:
            return -.5*rt*delta
        z = u*a
        scale = -.5*u*q - .25*np.log1p(z*(4.*z-2.)).sum()
        phase = .5*(np.arctan2(rt*z, 1.-z).sum()-rt*u*q)
        return math.sin(phase)*math.exp(scale)/u
    # For x >= 1, d(log modulus)/dx <= -.5*(delta + 1).
    # Indeed sum a_i*(z+2z²)/(1-2z+4z²) >= 1/2 by sum a_i²=1.
    end = 128.
    val, err = quad(integrand, 0., end, epsabs=1e-11, epsrel=1e-11, limit=150)
    z = a*end
    bound = (math.exp(-.5*end*q-.25*np.log1p(z*(4.*z-2.)).sum())
             / (.5*(1+delta)*end))
    result = 1./3 + val/math.pi
    error = (err+bound)/math.pi
    if not 0 < result < 1 or not error < 1e-8:
        raise ArithmeticError("central quadratic-form integration failed")
    return result, error


def _skat(q, eig, phi, mode, audit):
    # q is T by W. Repeat unscaled spectra once per trait. Thresholding
    # in original (phi-scaled) units can drop a different set in each trait.
    traits, weights = q.shape
    spec = phi[:,None,None]*eig[None,:,:]
    spec[spec < 1e-8] = 0.
    a = spec.reshape(traits*weights, -1)
    scale = a.max(axis=1)
    if np.any(scale <= 0):
        raise ArithmeticError("no positive eigenvalues after STAAR cutoff")
    a /= scale[:,None]
    target = q.ravel()/scale
    zero = target <= 0.
    mean = a.sum(axis=1)
    target = np.where(zero, mean, target)
    lo = np.where(target > mean, -.01, -a.shape[1]/(2.*target))
    hi = np.full_like(lo, .499995)
    # Preserve the original 1e-8 bracket and final midpoint for all noncentral
    # statistics, including cases with a much longer negative bracket.
    x = np.zeros_like(target)
    active = ~zero
    tmp = np.empty_like(a)
    for _ in range(128):
        if not active.any():
            break
        x = np.where(active, .5*(lo+hi), x)
        np.multiply(a, (-2.*x)[:,None], out=tmp)
        tmp += 1.
        np.divide(a, tmp, out=tmp)
        gap = tmp.sum(axis=1)-target
        hi = np.where(active & (gap > 0), x, hi)
        lo = np.where(active & (gap < 0), x, lo)
        active &= (gap != 0.) & (hi-lo > 1e-8)
    else:
        raise ArithmeticError("saddlepoint bracket failed to converge")
    near = (~zero) & (np.abs(x) <= CENTRAL)
    central = near if mode == "stable" else np.zeros_like(near)
    moment = (~zero) & ~central & (np.abs(x) < 1e-4)
    regular = ~(zero | central | moment)
    out = np.ones_like(x)
    if regular.any():
        # tmp holds lambda/(1-2*x*lambda) at the retained midpoint.
        k2 = 2.*np.einsum("ij,ij->i",tmp,tmp)
        np.multiply(a, (-2.*x)[:,None], out=tmp)
        if mode == "reference":
            tmp += 1.
            np.log(tmp,out=tmp)
        else:
            np.log1p(tmp,out=tmp)
        sq = (2.*x*target+tmp.sum(axis=1))[regular]
        if np.any(sq <= 0):
            raise ArithmeticError("invalid signed saddlepoint root")
        w = np.copysign(np.sqrt(sq), x[regular])
        v = x[regular]*np.sqrt(k2[regular])
        out[regular] = ndtr(-w-np.log(v/w)/w)
    if moment.any():
        # Native fallback uses unthresholded Covw traces. Reusing eigenvalues
        # also recovers trace(Cov^4) without squaring large dense matrices.
        j = np.flatnonzero(moment)
        raw = eig[j%weights]*phi[j//weights,None]
        s2 = (raw**2).sum(axis=1)
        df4 = s2**2/(raw**4).sum(axis=1)
        stat = (q.ravel()[j]-raw.sum(axis=1))*np.sqrt(df4/s2)+df4
        out[j] = gammaincc(.5*df4,.5*np.maximum(stat,0.))
    max_error = 0.
    for j in np.flatnonzero(central):
        out[j], err = imhof_center(a[j],target[j])
        max_error = max(max_error,err)
    if audit is not None:
        for key,mask in (("saddle",regular),("moment",moment),("imhof",central),("q_zero",zero)):
            audit[key] = audit.get(key,0) + int(mask.sum())
        audit["max_imhof_error"] = max(audit.get("max_imhof_error",0.),max_error)
        audit["near"] = audit.get("near",0) + int(near.sum())
    return out.reshape(traits,weights)
