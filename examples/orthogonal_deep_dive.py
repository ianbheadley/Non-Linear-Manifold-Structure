#!/usr/bin/env python3
"""
Example: Deep Dive into Orthogonal Entanglement
=================================================
Examines specific orthogonal axis pairs that are behaviorally
entangled — the most surprising finding in the paper.

No model needed.
"""

import numpy as np
import json
import os
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "../../data")


def main():
    av = np.load(os.path.join(DATA_DIR, "axis_vectors.npz"), allow_pickle=True)
    ax_vecs = av["vectors"].astype(np.float32)
    ax_keys = [str(k) for k in av["keys"]]

    cv = np.load(os.path.join(DATA_DIR, "concept_vectors.npz"), allow_pickle=True)
    con_vecs = cv["vectors"].astype(np.float32)
    con_keys = [str(k) for k in cv["concepts"]]

    with open(os.path.join(DATA_DIR, "domains.json")) as f:
        domains = json.load(f)

    fingerprints = con_vecs @ ax_vecs.T
    ax_norms = np.linalg.norm(ax_vecs, axis=1, keepdims=True)
    ax_normed = ax_vecs / (ax_norms + 1e-10)

    key_to_cat = {d["key"]: d.get("category", "?") for d in domains}

    print("Deep Dive: Orthogonal Entanglement")
    print("=" * 70)
    print("\nThese are axis pairs that are geometrically PERPENDICULAR")
    print("(cos ≈ 0) but produce CORRELATED concept orderings (|rho| > 0.5).")
    print("This should not happen if geometry = behavior.\n")

    # Find the most entangled orthogonal pairs
    entangled = []
    n_axes = len(ax_keys)
    for i in range(n_axes):
        for j in range(i + 1, min(i + 200, n_axes)):  # sample nearby pairs
            cos_ij = float(ax_normed[i] @ ax_normed[j])
            if abs(cos_ij) < 0.05:
                rho, p = stats.spearmanr(fingerprints[:, i], fingerprints[:, j])
                if abs(rho) > 0.4 and p < 0.001:
                    entangled.append((i, j, cos_ij, rho, p))

    entangled.sort(key=lambda x: -abs(x[3]))
    print(f"Found {len(entangled)} strongly entangled orthogonal pairs\n")

    for rank, (i, j, cos_ij, rho, p) in enumerate(entangled[:10]):
        cat_i = key_to_cat.get(ax_keys[i], "?")
        cat_j = key_to_cat.get(ax_keys[j], "?")
        print(f"  Pair {rank+1}:")
        print(f"    Axis A: {ax_keys[i]} ({cat_i})")
        print(f"    Axis B: {ax_keys[j]} ({cat_j})")
        print(f"    cos(A, B) = {cos_ij:.4f}  (orthogonal)")
        print(f"    Spearman rho = {rho:+.4f}  (p = {p:.2e})")

        # Show top concepts that drive the correlation
        scores_a = fingerprints[:, i]
        scores_b = fingerprints[:, j]
        # Concepts where both axes agree (both high or both low)
        agreement = scores_a * scores_b
        top_agree = np.argsort(agreement)[::-1][:5]
        print(f"    Top agreeing concepts:")
        for idx in top_agree:
            print(f"      {str(con_keys[idx]):20s}  A={scores_a[idx]:+.3f}  B={scores_b[idx]:+.3f}")
        print()

    print("Why this matters:")
    print("-" * 50)
    print("If axis geometry determined behavior, orthogonal axes")
    print("would produce UNCORRELATED concept orderings. The fact")
    print("that they don't means the projection operation (concept")
    print("dot axis) creates structure not present in the axis")
    print("vectors themselves. The fingerprint carries information")
    print("beyond what vector angles encode.")


if __name__ == "__main__":
    main()
