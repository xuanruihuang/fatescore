"""The deposited cells of one STARsolo run of 147_ctm_splice_quant.sh: spliced, unspliced and ambiguous
counts (STARsolo Velocyto) and gene counts (STARsolo Gene) of exactly the cells of the library's GEO matrix
(added 2026-12-04; user: "可以补").

The run counts every barcode of the 10x whitelist; this keeps the barcodes of the authors' filtered matrix,
in its order, and checks the gene counts against the authors' own (Cell Ranger, same genome and genes):
per-cell totals and per-gene totals on the shared genes.

Writes <out.npz>: barcodes (as in the GEO matrix, with the -1 suffix), gene_ids and gene_names (STARsolo's
feature order), spliced, unspliced, ambiguous, gene (cells x genes, CSR int32), qc (JSON).

Usage: 147a_solo_extract.py <Solo.out dir> <GEO filtered_feature_bc_matrix.h5> <out.npz>
"""
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

SOLO, H5, OUT = sys.argv[1:4]
with h5py.File(H5) as h:
    m = h["matrix"]
    bc = [b.decode() for b in m["barcodes"][:]]
    gid = [x.decode() for x in m["features/id"][:]]
    shape = tuple(int(x) for x in m["shape"][:])
    G = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=shape)   # genes x cells
core = [b.rsplit("-", 1)[0] for b in bc]


def read_mtx(path, col_of, ncell, nfeat, ncols=3):
    """A features x barcodes MatrixMarket file; keeps the barcodes in col_of (1-based barcode -> cell)."""
    with open(path) as f:
        for line in f:
            if not line.startswith("%"):
                break
        dims = [int(x) for x in line.split()]
        skip = 0
    with open(path) as f:
        for line in f:
            skip += 1
            if not line.startswith("%"):
                break
    assert dims[0] == nfeat, (path, dims, nfeat)
    keys = np.zeros(dims[1] + 1, np.int64) - 1
    for b, c in col_of.items():
        keys[b] = c
    out = [[] for _ in range(ncols - 2)]
    rows, cols = [], []
    for ch in pd.read_csv(path, sep=" ", header=None, skiprows=skip, chunksize=20_000_000, dtype=np.int64):
        v = ch.values
        c = keys[v[:, 1]]
        k = c >= 0
        rows.append(c[k]); cols.append(v[k, 0] - 1)
        for j in range(ncols - 2):
            out[j].append(v[k, 2 + j])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return [sp.csr_matrix((np.concatenate(o).astype(np.int32), (rows, cols)), shape=(ncell, nfeat)) for o in out]


def feats(d):
    F = pd.read_csv(os.path.join(d, "features.tsv"), sep="\t", header=None)
    return F[0].tolist(), F[1].tolist()


qc = {}
gdir = os.path.join(SOLO, "Gene", "raw")
vdir = os.path.join(SOLO, "Velocyto", "raw")
B = pd.read_csv(os.path.join(gdir, "barcodes.tsv"), header=None)[0].tolist()
pos = {b: i + 1 for i, b in enumerate(B)}
col_of = {pos[b]: i for i, b in enumerate(core) if b in pos}
qc["cells"] = len(core)
qc["cells_in_whitelist"] = len(col_of)
sid, sname = feats(gdir)
gene = read_mtx(os.path.join(gdir, "matrix.mtx"), col_of, len(core), len(sid))[0]
assert feats(vdir)[0] == sid
assert pd.read_csv(os.path.join(vdir, "barcodes.tsv"), header=None)[0].tolist() == B
if os.path.exists(os.path.join(vdir, "spliced.mtx")):
    S = read_mtx(os.path.join(vdir, "spliced.mtx"), col_of, len(core), len(sid))[0]
    U = read_mtx(os.path.join(vdir, "unspliced.mtx"), col_of, len(core), len(sid))[0]
    A = read_mtx(os.path.join(vdir, "ambiguous.mtx"), col_of, len(core), len(sid))[0]
else:                                       # older layout: one file, columns spliced, unspliced, ambiguous
    S, U, A = read_mtx(os.path.join(vdir, "matrix.mtx"), col_of, len(core), len(sid), ncols=5)

# against the authors' matrix on the shared genes
gi = {g: i for i, g in enumerate(gid)}
shared = [(j, gi[g]) for j, g in enumerate(sid) if g in gi]
js, gs = np.array([a for a, _ in shared]), np.array([b for _, b in shared])
mine = np.asarray(gene[:, js].sum(1)).ravel()
theirs = np.asarray(G[gs].sum(0)).ravel()
ok = (mine > 0) & (theirs > 0)
qc["genes_star"] = len(sid)
qc["genes_geo"] = len(gid)
qc["genes_shared"] = len(shared)
qc["geo_genes_not_in_star"] = [g for g in gid if g not in set(sid)]
qc["cell_total_ratio_median"] = float(np.median(mine[ok] / theirs[ok]))
qc["cell_total_log_r"] = float(np.corrcoef(np.log(mine[ok]), np.log(theirs[ok]))[0, 1])
qc["cells_without_counts"] = int((mine == 0).sum())
gm = np.asarray(gene[:, js].sum(0)).ravel()
gt = np.asarray(G[gs].sum(1)).ravel()
k = (gm > 0) | (gt > 0)
qc["gene_total_log_r"] = float(np.corrcoef(np.log1p(gm[k]), np.log1p(gt[k]))[0, 1])
s, u, a = int(S.sum()), int(U.sum()), int(A.sum())
qc["velocyto_share"] = dict(spliced=s / (s + u + a), unspliced=u / (s + u + a), ambiguous=a / (s + u + a))
qc["velocyto_over_gene"] = (s + u + a) / max(int(gene.sum()), 1)
np.savez_compressed(OUT, barcodes=np.array(bc), gene_ids=np.array(sid), gene_names=np.array(sname),
                    spliced_data=S.data, spliced_indices=S.indices, spliced_indptr=S.indptr,
                    unspliced_data=U.data, unspliced_indices=U.indices, unspliced_indptr=U.indptr,
                    ambiguous_data=A.data, ambiguous_indices=A.indices, ambiguous_indptr=A.indptr,
                    gene_data=gene.data, gene_indices=gene.indices, gene_indptr=gene.indptr,
                    shape=np.array(S.shape), qc=json.dumps(qc))
print(json.dumps({k: v for k, v in qc.items() if k != "geo_genes_not_in_star"}), "missing genes:",
      qc["geo_genes_not_in_star"])
