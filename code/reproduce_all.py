#!/usr/bin/env python3
"""
reproduce_all.py  --  Reproduce all findings from Paper 1 (Geometry of the
Fingerprint Space) using only pre-extracted data.  No model required.

Usage:
    python reproduce_all.py
"""

import os
import json
import itertools

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "../../data",
)


def load_data():
    """Load axis vectors, concept vectors, and domain metadata."""
    ax = np.load(os.path.join(DATA_DIR, "axis_vectors.npz"))
    cv = np.load(os.path.join(DATA_DIR, "concept_vectors.npz"))
    with open(os.path.join(DATA_DIR, "domains.json")) as f:
        domains = json.load(f)

    axis_keys = ax["keys"]          # (n_axes,)
    axis_vecs = ax["vectors"]       # (n_axes, d)
    concepts = cv["concepts"]       # (n_concepts,)
    concept_vecs = cv["vectors"]    # (n_concepts, d)

    return axis_keys, axis_vecs, concepts, concept_vecs, domains


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def cosine_sim(a, b):
    """Cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)


def cross_projection_rho(F, i, j):
    """Spearman rho between fingerprint columns i and j (cross-projection)."""
    r, p = stats.spearmanr(F[:, i], F[:, j])
    return r, p


def banner(title):
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


# ---------------------------------------------------------------------------
# Finding 1:  Non-linear geometry-behavior relationship
# ---------------------------------------------------------------------------

def finding_1(axis_vecs, F, rng):
    banner("Finding 1: Non-linear geometry-behavior relationship")

    n_axes = axis_vecs.shape[0]
    n_pairs = min(2000, n_axes * (n_axes - 1) // 2)
    all_pairs = list(itertools.combinations(range(n_axes), 2))
    sampled = rng.choice(len(all_pairs), size=n_pairs, replace=False)

    cosines = np.empty(n_pairs)
    rhos = np.empty(n_pairs)

    # Normalise axis vectors once
    norms = np.linalg.norm(axis_vecs, axis=1, keepdims=True) + 1e-12
    ax_normed = axis_vecs / norms

    for idx, s in enumerate(sampled):
        i, j = all_pairs[s]
        cosines[idx] = np.dot(ax_normed[i], ax_normed[j])
        r, _ = stats.spearmanr(F[:, i], F[:, j])
        rhos[idx] = r

    abs_cos = np.abs(cosines)
    abs_rho = np.abs(rhos)

    # Overall Spearman between |cos| and |rho|
    r_overall, p_overall = stats.spearmanr(abs_cos, abs_rho)
    print(f"\n  Spearman(|cosine|, |cross-proj rho|) = {r_overall:.4f}  (p = {p_overall:.2e})")

    # Fit polynomial models: linear, quadratic, cubic
    print("\n  Polynomial R^2 (|cosine| -> |rho|):")
    for deg, label in [(1, "linear"), (2, "quadratic"), (3, "cubic")]:
        coeffs = np.polyfit(abs_cos, abs_rho, deg)
        pred = np.polyval(coeffs, abs_cos)
        ss_res = np.sum((abs_rho - pred) ** 2)
        ss_tot = np.sum((abs_rho - abs_rho.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot
        print(f"    {label:12s}  R^2 = {r2:.4f}")

    # High-cos pairs that have *low* cross-proj rho (divergence example)
    high_cos_mask = abs_cos > 0.8
    if high_cos_mask.sum() > 0:
        mean_rho_high = abs_rho[high_cos_mask].mean()
        print(f"\n  Mean |rho| for pairs with |cos| > 0.8: {mean_rho_high:.4f}  (n={high_cos_mask.sum()})")

    low_cos_mask = abs_cos < 0.1
    if low_cos_mask.sum() > 0:
        mean_rho_low = abs_rho[low_cos_mask].mean()
        print(f"  Mean |rho| for pairs with |cos| < 0.1: {mean_rho_low:.4f}  (n={low_cos_mask.sum()})")


# ---------------------------------------------------------------------------
# Finding 2:  Orthogonal entanglement
# ---------------------------------------------------------------------------

def finding_2(axis_vecs, F):
    banner("Finding 2: Orthogonal entanglement")

    n_axes = axis_vecs.shape[0]
    norms = np.linalg.norm(axis_vecs, axis=1, keepdims=True) + 1e-12
    ax_normed = axis_vecs / norms
    cos_matrix = ax_normed @ ax_normed.T

    ortho_pairs = []
    for i in range(n_axes):
        for j in range(i + 1, n_axes):
            if abs(cos_matrix[i, j]) < 0.05:
                ortho_pairs.append((i, j))

    print(f"\n  Orthogonal pairs (|cos| < 0.05): {len(ortho_pairs)}")

    if len(ortho_pairs) == 0:
        print("  No orthogonal pairs found; skipping.")
        return

    entangled = 0
    for i, j in ortho_pairs:
        r, p = stats.spearmanr(F[:, i], F[:, j])
        if abs(r) > 0.3 and p < 0.05:
            entangled += 1

    rate = entangled / len(ortho_pairs) if ortho_pairs else 0.0
    print(f"  Entangled (|rho| > 0.3 & p < 0.05): {entangled}  ({rate:.1%})")

    # Null expectation: if projections were independent, what fraction would
    # pass both thresholds by chance?  Conservative upper bound ~ 0.05.
    result = stats.binomtest(entangled, len(ortho_pairs), 0.05, alternative="greater")
    print(f"  Binomial test vs 5% null: p = {result.pvalue:.2e}")
    ci = result.proportion_ci(confidence_level=0.95)
    print(f"  95% CI for entanglement rate: [{ci.low:.4f}, {ci.high:.4f}]")


# ---------------------------------------------------------------------------
# Finding 3:  Effective dimensionality
# ---------------------------------------------------------------------------

def finding_3(F):
    banner("Finding 3: Effective dimensionality")

    # --- Centered ---
    F_centered = F - F.mean(axis=0, keepdims=True)
    _, s_c, _ = np.linalg.svd(F_centered, full_matrices=False)
    var_c = s_c ** 2
    cumvar_c = np.cumsum(var_c) / var_c.sum()

    rank90_c = int(np.searchsorted(cumvar_c, 0.90)) + 1
    rank95_c = int(np.searchsorted(cumvar_c, 0.95)) + 1
    rank99_c = int(np.searchsorted(cumvar_c, 0.99)) + 1

    print(f"\n  Centered fingerprint matrix ({F.shape[0]} concepts x {F.shape[1]} axes)")
    print(f"    Rank at 90% variance: {rank90_c}")
    print(f"    Rank at 95% variance: {rank95_c}")
    print(f"    Rank at 99% variance: {rank99_c}")

    # --- Uncentered ---
    _, s_u, _ = np.linalg.svd(F, full_matrices=False)
    var_u = s_u ** 2
    cumvar_u = np.cumsum(var_u) / var_u.sum()

    rank90_u = int(np.searchsorted(cumvar_u, 0.90)) + 1
    rank95_u = int(np.searchsorted(cumvar_u, 0.95)) + 1
    rank99_u = int(np.searchsorted(cumvar_u, 0.99)) + 1

    print(f"\n  Uncentered fingerprint matrix")
    print(f"    Rank at 90% variance: {rank90_u}")
    print(f"    Rank at 95% variance: {rank95_u}")
    print(f"    Rank at 99% variance: {rank99_u}")

    # --- Bootstrap CI for 95% rank (centered) ---
    n_boot = 500
    rng = np.random.default_rng(42)
    boot_ranks = np.empty(n_boot, dtype=int)
    n_concepts = F.shape[0]

    for b in range(n_boot):
        idx = rng.choice(n_concepts, size=n_concepts, replace=True)
        Fb = F[idx] - F[idx].mean(axis=0, keepdims=True)
        _, sb, _ = np.linalg.svd(Fb, full_matrices=False)
        vb = sb ** 2
        cvb = np.cumsum(vb) / vb.sum()
        boot_ranks[b] = int(np.searchsorted(cvb, 0.95)) + 1

    lo, hi = np.percentile(boot_ranks, [2.5, 97.5])
    print(f"\n  Bootstrap 95% CI for centered 95%-variance rank: [{lo:.0f}, {hi:.0f}]")
    print(f"    (median = {np.median(boot_ranks):.0f}, mean = {boot_ranks.mean():.1f})")


# ---------------------------------------------------------------------------
# Finding 4:  Category-dependent entanglement
# ---------------------------------------------------------------------------

def finding_4(axis_keys, axis_vecs, F, domains):
    banner("Finding 4: Category-dependent entanglement")

    # Build axis_key -> category mapping
    key_to_cat = {}
    for d in domains:
        key_to_cat[d["key"]] = d["category"]

    axis_key_list = list(axis_keys)
    n_axes = len(axis_key_list)

    # Compute cross-projection rho for all pairs (or a large sample)
    norms = np.linalg.norm(axis_vecs, axis=1, keepdims=True) + 1e-12
    ax_normed = axis_vecs / norms

    within_rhos = []
    cross_rhos = []

    all_pairs = list(itertools.combinations(range(n_axes), 2))

    # If there are too many pairs, sample
    rng = np.random.default_rng(123)
    max_pairs = 5000
    if len(all_pairs) > max_pairs:
        sample_idx = rng.choice(len(all_pairs), size=max_pairs, replace=False)
        pairs_to_test = [all_pairs[s] for s in sample_idx]
    else:
        pairs_to_test = all_pairs

    for i, j in pairs_to_test:
        key_i = axis_key_list[i]
        key_j = axis_key_list[j]
        cat_i = key_to_cat.get(key_i)
        cat_j = key_to_cat.get(key_j)
        if cat_i is None or cat_j is None:
            continue
        r, p = stats.spearmanr(F[:, i], F[:, j])
        if cat_i == cat_j:
            within_rhos.append(abs(r))
        else:
            cross_rhos.append(abs(r))

    within_rhos = np.array(within_rhos)
    cross_rhos = np.array(cross_rhos)

    print(f"\n  Within-category pairs tested: {len(within_rhos)}")
    print(f"  Cross-category pairs tested:  {len(cross_rhos)}")

    if len(within_rhos) > 0 and len(cross_rhos) > 0:
        print(f"\n  Mean |rho| within-category:  {within_rhos.mean():.4f}  (std {within_rhos.std():.4f})")
        print(f"  Mean |rho| cross-category:   {cross_rhos.mean():.4f}  (std {cross_rhos.std():.4f})")

        # Entanglement rates (|rho| > 0.3)
        within_ent = (within_rhos > 0.3).mean()
        cross_ent = (cross_rhos > 0.3).mean()
        print(f"\n  Entanglement rate (|rho| > 0.3):")
        print(f"    Within-category: {within_ent:.1%}")
        print(f"    Cross-category:  {cross_ent:.1%}")

        # Welch's t-test
        t_stat, p_val = stats.ttest_ind(within_rhos, cross_rhos, equal_var=False)
        print(f"\n  Welch's t-test (within vs cross |rho|):")
        print(f"    t = {t_stat:.4f},  p = {p_val:.2e}")

        # Cohen's d
        pooled_std = np.sqrt(
            (within_rhos.std() ** 2 + cross_rhos.std() ** 2) / 2
        )
        d = (within_rhos.mean() - cross_rhos.mean()) / (pooled_std + 1e-12)
        print(f"    Cohen's d = {d:.4f}")
    else:
        print("  Insufficient data to compare within vs cross category.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data from:", os.path.abspath(DATA_DIR))
    axis_keys, axis_vecs, concepts, concept_vecs, domains = load_data()
    print(f"  Axes:     {len(axis_keys)}")
    print(f"  Concepts: {len(concepts)}")
    print(f"  Domains:  {len(domains)}")

    # Fingerprint matrix: F[c, a] = concept_vecs[c] . axis_vecs[a]
    F = concept_vecs @ axis_vecs.T
    print(f"  Fingerprint matrix F: {F.shape}")

    rng = np.random.default_rng(2024)

    finding_1(axis_vecs, F, rng)
    finding_2(axis_vecs, F)
    finding_3(F)
    finding_4(axis_keys, axis_vecs, F, domains)

    banner("Done")
    print("  All findings reproduced successfully.\n")


if __name__ == "__main__":
    main()
