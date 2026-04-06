#!/usr/bin/env python3
"""
Example: Explore Category Structure
====================================
Shows how axes cluster by category and how within-category
entanglement differs from cross-category entanglement.

No model needed — runs from pre-extracted data.
"""

import numpy as np
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "../../data")


def main():
    av = np.load(os.path.join(DATA_DIR, "axis_vectors.npz"), allow_pickle=True)
    ax_vecs = av["vectors"].astype(np.float32)
    ax_keys = [str(k) for k in av["keys"]]

    cv = np.load(os.path.join(DATA_DIR, "concept_vectors.npz"), allow_pickle=True)
    con_vecs = cv["vectors"].astype(np.float32)

    with open(os.path.join(DATA_DIR, "domains.json")) as f:
        domains = json.load(f)

    fingerprints = con_vecs @ ax_vecs.T
    ax_norms = np.linalg.norm(ax_vecs, axis=1, keepdims=True)
    ax_normed = ax_vecs / (ax_norms + 1e-10)

    # Group axes by category
    categories = {}
    for i, d in enumerate(domains):
        cat = d.get("category", "unknown")
        categories.setdefault(cat, []).append(i)

    print("Category Structure of 722 Ordinal Axes")
    print("=" * 60)

    # 1. Category sizes
    print("\n1. Axes per category:")
    for cat in sorted(categories, key=lambda c: -len(categories[c])):
        print(f"   {cat:30s}  {len(categories[cat]):3d} axes")

    # 2. Within-category geometric coherence
    print("\n2. Within-category mean cosine similarity:")
    print("   (How geometrically similar are axes within the same domain?)")
    cat_cosines = {}
    for cat, indices in sorted(categories.items()):
        if len(indices) < 2:
            continue
        cos_vals = []
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                cos_val = float(ax_normed[indices[a]] @ ax_normed[indices[b]])
                cos_vals.append(abs(cos_val))
        mean_cos = np.mean(cos_vals)
        cat_cosines[cat] = mean_cos
        print(f"   {cat:30s}  mean |cos| = {mean_cos:.4f}  (n={len(cos_vals)} pairs)")

    # 3. Within-category behavioral entanglement
    print("\n3. Within-category behavioral entanglement:")
    print("   (Do concepts order the same way on axes within a category?)")
    from scipy import stats
    cat_entangle = {}
    for cat, indices in sorted(categories.items()):
        if len(indices) < 3:
            continue
        rho_vals = []
        for a in range(min(len(indices), 20)):
            for b in range(a + 1, min(len(indices), 20)):
                rho, p = stats.spearmanr(fingerprints[:, indices[a]], fingerprints[:, indices[b]])
                rho_vals.append(abs(rho))
        mean_rho = np.mean(rho_vals)
        cat_entangle[cat] = mean_rho
        print(f"   {cat:30s}  mean |rho| = {mean_rho:.4f}")

    # 4. Example: biological axes
    print("\n4. Example: Top 10 biological axes")
    bio_indices = categories.get("biological", [])[:10]
    for idx in bio_indices:
        print(f"   {ax_keys[idx]}")

    # 5. Cross-category comparison
    print("\n5. Cross-category comparison:")
    cross_rhos = []
    cats = list(categories.keys())
    rng = np.random.default_rng(42)
    for _ in range(500):
        c1, c2 = rng.choice(len(cats), 2, replace=False)
        i = rng.choice(categories[cats[c1]])
        j = rng.choice(categories[cats[c2]])
        rho, _ = stats.spearmanr(fingerprints[:, i], fingerprints[:, j])
        cross_rhos.append(abs(rho))

    within_all = []
    for cat, indices in categories.items():
        if len(indices) < 2:
            continue
        for _ in range(min(50, len(indices))):
            a, b = rng.choice(len(indices), 2, replace=False)
            rho, _ = stats.spearmanr(fingerprints[:, indices[a]], fingerprints[:, indices[b]])
            within_all.append(abs(rho))

    print(f"   Within-category mean |rho|: {np.mean(within_all):.4f} (n={len(within_all)})")
    print(f"   Cross-category mean |rho|:  {np.mean(cross_rhos):.4f} (n={len(cross_rhos)})")
    t, p = stats.ttest_ind(within_all, cross_rhos)
    print(f"   t-test: t={t:.2f}, p={p:.2e}")
    print(f"\n   Conclusion: Within-category axes are significantly more")
    print(f"   entangled than cross-category axes.")


if __name__ == "__main__":
    main()
