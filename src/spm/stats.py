"""Statistical verification, representation similarity, and provenance metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class TOSTResult:
    """Two one-sided equivalence test result (Lakens, 2017)."""

    mean_diff: float
    margin: float
    p_lower: float
    p_upper: float
    p_tost: float
    ci90_low: float
    ci90_high: float
    equivalent: bool


@dataclass(frozen=True)
class PermutationResult:
    """Label-permutation test result for probe accuracy."""

    observed_accuracy: float
    chance_mean: float
    p_value: float
    n_permutations: int


@dataclass(frozen=True)
class ProfileDivergenceResult:
    """Comparison between two layer-wise recoverability profiles."""

    spearman_r: float
    js_divergence: float
    slope_diff: float


def compute_empirical_pmi(
    ids: npt.NDArray[np.int64],
    tok_a: int,
    tok_b: int,
) -> float | None:
    """Compute sequence-level PMI(tok_a, tok_b) in nats, or None on zero count."""
    has_a = np.any(ids == tok_a, axis=1)
    has_b = np.any(ids == tok_b, axis=1)
    p_a = float(has_a.mean())
    p_b = float(has_b.mean())
    p_ab = float(np.logical_and(has_a, has_b).mean())
    if p_a <= 0.0 or p_b <= 0.0 or p_ab <= 0.0:
        return None
    return float(np.log(p_ab / (p_a * p_b)))


def tost_equivalence_test(
    diff_samples: npt.ArrayLike,
    margin: float,
    alpha: float = 0.05,
) -> TOSTResult:
    """Run paired/one-sample TOST equivalence test on difference values."""
    arr = np.asarray(diff_samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("diff_samples must be a 1D array with at least 2 observations")
    if margin <= 0.0:
        raise ValueError(f"margin must be > 0.0, got {margin}")
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0.0, 0.5), got {alpha}")

    n = arr.size
    mean_diff = float(arr.mean())
    std_diff = float(arr.std(ddof=1))
    se = std_diff / np.sqrt(n)
    df = n - 1

    if se == 0.0:
        is_eq = abs(mean_diff) < margin
        p_val = 0.0 if is_eq else 1.0
        return TOSTResult(
            mean_diff=mean_diff,
            margin=margin,
            p_lower=p_val,
            p_upper=p_val,
            p_tost=p_val,
            ci90_low=mean_diff,
            ci90_high=mean_diff,
            equivalent=is_eq,
        )

    t_lower = (mean_diff - (-margin)) / se
    t_upper = (mean_diff - margin) / se
    p_lower = float(stats.t.sf(t_lower, df=df))
    p_upper = float(stats.t.cdf(t_upper, df=df))
    p_tost = max(p_lower, p_upper)

    t_crit = float(stats.t.ppf(1.0 - alpha, df=df))
    ci90_low = mean_diff - t_crit * se
    ci90_high = mean_diff + t_crit * se

    return TOSTResult(
        mean_diff=mean_diff,
        margin=margin,
        p_lower=p_lower,
        p_upper=p_upper,
        p_tost=p_tost,
        ci90_low=float(ci90_low),
        ci90_high=float(ci90_high),
        equivalent=bool(p_tost < alpha),
    )


def benjamini_hochberg_fdr(
    p_values: npt.ArrayLike,
    alpha: float = 0.05,
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Apply Benjamini-Hochberg FDR correction across a family of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a non-empty 1D array")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must lie in [0.0, 1.0]")

    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    scaled = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = q_sorted
    rejected = q_values < alpha
    return q_values, rejected


def permutation_test_accuracy(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    n_permutations: int = 1000,
    seed: int = 0,
) -> PermutationResult:
    """Compute one-sided permutation p-value for classification accuracy."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.size != yp.size or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")

    observed = float((yt == yp).mean())
    rng = np.random.default_rng(seed)
    ge_count = 0
    perm_accs = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        perm = rng.permutation(yt)
        acc = float((perm == yp).mean())
        perm_accs[i] = acc
        if acc >= observed:
            ge_count += 1

    p_value = float((ge_count + 1) / (n_permutations + 1))
    return PermutationResult(
        observed_accuracy=observed,
        chance_mean=float(perm_accs.mean()),
        p_value=p_value,
        n_permutations=n_permutations,
    )


def selectivity_score(true_acc: float, control_acc: float) -> float:
    """Return Hewitt and Liang (2019) probe selectivity."""
    return float(true_acc - control_acc)


def linear_cka(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Compute linear Centered Kernel Alignment (Kornblith et al., 2019)."""
    xm = np.asarray(x, dtype=np.float64)
    ym = np.asarray(y, dtype=np.float64)
    if xm.ndim != 2 or ym.ndim != 2 or xm.shape[0] != ym.shape[0]:
        raise ValueError("x and y must be 2D matrices with the same number of rows")
    if xm.shape[0] < 2:
        raise ValueError("at least 2 samples are required for CKA")

    xc = xm - xm.mean(axis=0, keepdims=True)
    yc = ym - ym.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(xc.T @ yc, ord="fro") ** 2
    norm_x = np.linalg.norm(xc.T @ xc, ord="fro")
    norm_y = np.linalg.norm(yc.T @ yc, ord="fro")
    denom = norm_x * norm_y
    if denom == 0.0:
        raise ValueError("CKA is undefined for constant activation matrices")
    return float(np.clip(cross / denom, 0.0, 1.0))


def _cosine_rdm_upper(m: FloatArray) -> FloatArray:
    """Return upper triangle of pairwise cosine dissimilarity matrix."""
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("RSA is undefined when any row vector has zero norm")
    unit = m / norms
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    rdm = 1.0 - sim
    tri = np.triu_indices(m.shape[0], k=1)
    return rdm[tri]


def rsa_spearman(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Compute Spearman RSA between pairwise cosine RDMs (Kriegeskorte et al., 2008)."""
    xm = np.asarray(x, dtype=np.float64)
    ym = np.asarray(y, dtype=np.float64)
    if xm.ndim != 2 or ym.ndim != 2 or xm.shape[0] != ym.shape[0] or xm.shape[0] < 3:
        raise ValueError("x and y must be 2D matrices with equal row count >= 3")
    rdm_x = _cosine_rdm_upper(xm)
    rdm_y = _cosine_rdm_upper(ym)
    corr = float(stats.spearmanr(rdm_x, rdm_y).statistic)
    return 0.0 if np.isnan(corr) else corr


def procrustes_residual(
    anchor_x: npt.ArrayLike,
    anchor_y: npt.ArrayLike,
    fit_x: npt.ArrayLike,
    fit_y: npt.ArrayLike,
) -> float:
    """Fit orthogonal Procrustes rotation on non-anchors and return anchor residual."""
    ax = np.asarray(anchor_x, dtype=np.float64)
    ay = np.asarray(anchor_y, dtype=np.float64)
    fx = np.asarray(fit_x, dtype=np.float64)
    fy = np.asarray(fit_y, dtype=np.float64)
    if fx.ndim != 2 or fy.ndim != 2 or fx.shape != fy.shape:
        raise ValueError("fit_x and fit_y must be 2D matrices with matching shape")
    if ax.ndim != 2 or ay.ndim != 2 or ax.shape != ay.shape or ax.shape[1] != fx.shape[1]:
        raise ValueError("anchor_x and anchor_y must match each other and feature width")

    mu_x = fx.mean(axis=0, keepdims=True)
    mu_y = fy.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd((fx - mu_x).T @ (fy - mu_y), full_matrices=False)
    rotation = u @ vt
    aligned_ax = (ax - mu_x) @ rotation
    target_ay = ay - mu_y
    return float(np.linalg.norm(aligned_ax - target_ay, axis=1).mean())


def profile_divergence(
    profile_a: npt.ArrayLike,
    profile_b: npt.ArrayLike,
) -> ProfileDivergenceResult:
    """Compare two per-layer recoverability curves via Spearman, JS, and slope diff."""
    pa = np.asarray(profile_a, dtype=np.float64)
    pb = np.asarray(profile_b, dtype=np.float64)
    if pa.ndim != 1 or pb.ndim != 1 or pa.size != pb.size or pa.size < 2:
        raise ValueError("profiles must be 1D arrays of equal length >= 2")

    corr = float(stats.spearmanr(pa, pb).statistic) if pa.size >= 3 else float("nan")
    if np.isnan(corr):
        corr = 0.0

    # Shift to non-negative mass before Jensen-Shannon divergence
    eps = 1e-12
    qa = np.clip(pa, 0.0, None) + eps
    qb = np.clip(pb, 0.0, None) + eps
    qa /= qa.sum()
    qb /= qb.sum()
    m = 0.5 * (qa + qb)
    js = float(0.5 * (stats.entropy(qa, m, base=2) + stats.entropy(qb, m, base=2)))

    x = np.linspace(0.0, 1.0, pa.size)
    slope_a = float(np.polyfit(x, pa, 1)[0])
    slope_b = float(np.polyfit(x, pb, 1)[0])
    return ProfileDivergenceResult(
        spearman_r=corr,
        js_divergence=js,
        slope_diff=slope_a - slope_b,
    )
