#!/usr/bin/env python3
"""
interactive_explorer.py  --  A simple REPL for exploring the fingerprint space.

Commands:
    info <concept>           Top 10 axes and 5 nearest neighbors
    compare <a> <b> <axis>   Ordinal comparison of two concepts on an axis
    axes <query>             Search axis names
    concepts <query>         Search concept names
    similar <concept> [k]    Nearest neighbors (default k=10)
    svd                      Dimensionality analysis
    quit / exit              Exit the REPL

Usage:
    python interactive_explorer.py
"""

import os
import json
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "../../data",
)


def load_data():
    ax = np.load(os.path.join(DATA_DIR, "axis_vectors.npz"))
    cv = np.load(os.path.join(DATA_DIR, "concept_vectors.npz"))

    axis_keys = list(ax["keys"])
    axis_vecs = ax["vectors"]
    concepts = list(cv["concepts"])
    concept_vecs = cv["vectors"]

    return axis_keys, axis_vecs, concepts, concept_vecs


# ---------------------------------------------------------------------------
# Precomputed state
# ---------------------------------------------------------------------------
class Explorer:
    def __init__(self):
        print("Loading data...")
        self.axis_keys, self.axis_vecs, self.concepts, self.concept_vecs = load_data()

        # Fingerprint matrix: F[c, a] = concept_vecs[c] . axis_vecs[a]
        self.F = self.concept_vecs @ self.axis_vecs.T
        print(f"  {len(self.concepts)} concepts x {len(self.axis_keys)} axes")

        # Normalised concept vectors for similarity search
        norms = np.linalg.norm(self.concept_vecs, axis=1, keepdims=True) + 1e-12
        self.concept_normed = self.concept_vecs / norms

        # Build lookup dicts (lowercase -> index)
        self.concept_idx = {c.lower(): i for i, c in enumerate(self.concepts)}
        self.axis_idx = {a.lower(): i for i, a in enumerate(self.axis_keys)}

    # ------------------------------------------------------------------
    def find_concept(self, name):
        """Find concept index by exact or substring match."""
        low = name.lower()
        if low in self.concept_idx:
            return self.concept_idx[low]
        # Try substring
        matches = [(i, c) for c, i in self.concept_idx.items() if low in c]
        if len(matches) == 1:
            return matches[0][0]
        if len(matches) > 1:
            print(f"  Ambiguous -- matches: {', '.join(m[1] for m in matches[:15])}")
            return None
        print(f"  Concept '{name}' not found.")
        return None

    def find_axis(self, name):
        """Find axis index by exact or substring match."""
        low = name.lower()
        if low in self.axis_idx:
            return self.axis_idx[low]
        matches = [(i, a) for a, i in self.axis_idx.items() if low in a]
        if len(matches) == 1:
            return matches[0][0]
        if len(matches) > 1:
            print(f"  Ambiguous -- matches: {', '.join(m[1] for m in matches[:15])}")
            return None
        print(f"  Axis '{name}' not found.")
        return None

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def cmd_info(self, concept_name):
        """Show top 10 axes and 5 nearest neighbors for a concept."""
        idx = self.find_concept(concept_name)
        if idx is None:
            return
        name = self.concepts[idx]
        fp = self.F[idx]  # fingerprint row

        print(f"\n  Concept: {name}")
        print(f"  Vector norm: {np.linalg.norm(self.concept_vecs[idx]):.4f}")

        # Top 10 axes by absolute projection
        order = np.argsort(-np.abs(fp))
        print(f"\n  Top 10 axes (by |projection|):")
        for rank, ai in enumerate(order[:10]):
            print(f"    {rank+1:2d}. {self.axis_keys[ai]:36s}  {fp[ai]:+.4f}")

        # 5 nearest neighbors in concept-vector space
        sims = self.concept_normed @ self.concept_normed[idx]
        sims[idx] = -2  # exclude self
        nn = np.argsort(-sims)[:5]
        print(f"\n  5 nearest neighbors (cosine):")
        for rank, ni in enumerate(nn):
            print(f"    {rank+1}. {self.concepts[ni]:36s}  cos={sims[ni]:.4f}")
        print()

    def cmd_compare(self, a_name, b_name, axis_name):
        """Ordinal comparison of two concepts on a given axis."""
        ai = self.find_concept(a_name)
        bi = self.find_concept(b_name)
        xi = self.find_axis(axis_name)
        if ai is None or bi is None or xi is None:
            return

        va = self.F[ai, xi]
        vb = self.F[bi, xi]
        a_label = self.concepts[ai]
        b_label = self.concepts[bi]
        axis_label = self.axis_keys[xi]

        print(f"\n  Axis: {axis_label}")
        print(f"    {a_label:30s}  projection = {va:+.4f}")
        print(f"    {b_label:30s}  projection = {vb:+.4f}")
        diff = va - vb
        if abs(diff) < 1e-6:
            print(f"    Result: effectively equal (diff = {diff:+.6f})")
        else:
            higher = a_label if diff > 0 else b_label
            print(f"    Result: {higher} is higher on this axis (diff = {diff:+.4f})")
        print()

    def cmd_axes(self, query):
        """Search axis names by substring."""
        low = query.lower()
        matches = [(i, self.axis_keys[i]) for i in range(len(self.axis_keys))
                    if low in self.axis_keys[i].lower()]
        if not matches:
            print(f"  No axes matching '{query}'.")
            return
        print(f"\n  Axes matching '{query}' ({len(matches)} found):")
        for i, name in matches[:30]:
            print(f"    [{i:3d}] {name}")
        if len(matches) > 30:
            print(f"    ... and {len(matches) - 30} more")
        print()

    def cmd_concepts(self, query):
        """Search concept names by substring."""
        low = query.lower()
        matches = [(i, self.concepts[i]) for i in range(len(self.concepts))
                    if low in self.concepts[i].lower()]
        if not matches:
            print(f"  No concepts matching '{query}'.")
            return
        print(f"\n  Concepts matching '{query}' ({len(matches)} found):")
        for i, name in matches[:30]:
            print(f"    [{i:3d}] {name}")
        if len(matches) > 30:
            print(f"    ... and {len(matches) - 30} more")
        print()

    def cmd_similar(self, concept_name, k=10):
        """Show k nearest neighbors for a concept."""
        idx = self.find_concept(concept_name)
        if idx is None:
            return
        sims = self.concept_normed @ self.concept_normed[idx]
        sims[idx] = -2
        nn = np.argsort(-sims)[:k]
        print(f"\n  {k} nearest neighbors of '{self.concepts[idx]}':")
        for rank, ni in enumerate(nn):
            print(f"    {rank+1:3d}. {self.concepts[ni]:36s}  cos={sims[ni]:.4f}")
        print()

    def cmd_svd(self):
        """Show dimensionality analysis of the fingerprint matrix."""
        F_centered = self.F - self.F.mean(axis=0, keepdims=True)
        _, s, _ = np.linalg.svd(F_centered, full_matrices=False)
        var = s ** 2
        cumvar = np.cumsum(var) / var.sum()

        rank90 = int(np.searchsorted(cumvar, 0.90)) + 1
        rank95 = int(np.searchsorted(cumvar, 0.95)) + 1
        rank99 = int(np.searchsorted(cumvar, 0.99)) + 1

        print(f"\n  SVD of mean-centered fingerprint matrix ({self.F.shape[0]} x {self.F.shape[1]})")
        print(f"    Rank at 90% variance: {rank90}")
        print(f"    Rank at 95% variance: {rank95}")
        print(f"    Rank at 99% variance: {rank99}")
        print(f"\n  Top 10 singular values:")
        for i in range(min(10, len(s))):
            print(f"    {i+1:3d}. sigma={s[i]:.4f}  var_explained={var[i]/var.sum():.4f}  cumulative={cumvar[i]:.4f}")
        print()

    # ------------------------------------------------------------------
    # REPL
    # ------------------------------------------------------------------

    def run(self):
        print("\nInteractive Fingerprint Explorer")
        print("Commands: info, compare, axes, concepts, similar, svd, quit")
        print("-" * 60)

        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if not line:
                continue

            parts = line.split()
            cmd = parts[0].lower()

            if cmd in ("quit", "exit", "q"):
                print("Bye.")
                break
            elif cmd == "info":
                if len(parts) < 2:
                    print("  Usage: info <concept>")
                else:
                    self.cmd_info(" ".join(parts[1:]))
            elif cmd == "compare":
                if len(parts) < 4:
                    print("  Usage: compare <concept_a> <concept_b> <axis>")
                else:
                    self.cmd_compare(parts[1], parts[2], " ".join(parts[3:]))
            elif cmd == "axes":
                if len(parts) < 2:
                    print("  Usage: axes <query>")
                else:
                    self.cmd_axes(" ".join(parts[1:]))
            elif cmd == "concepts":
                if len(parts) < 2:
                    print("  Usage: concepts <query>")
                else:
                    self.cmd_concepts(" ".join(parts[1:]))
            elif cmd == "similar":
                if len(parts) < 2:
                    print("  Usage: similar <concept> [k]")
                else:
                    k = 10
                    # Check if last arg is an integer
                    try:
                        k = int(parts[-1])
                        concept_name = " ".join(parts[1:-1])
                    except ValueError:
                        concept_name = " ".join(parts[1:])
                    if not concept_name:
                        print("  Usage: similar <concept> [k]")
                    else:
                        self.cmd_similar(concept_name, k)
            elif cmd == "svd":
                self.cmd_svd()
            else:
                print(f"  Unknown command: {cmd}")
                print("  Commands: info, compare, axes, concepts, similar, svd, quit")


def main():
    explorer = Explorer()
    explorer.run()


if __name__ == "__main__":
    main()
