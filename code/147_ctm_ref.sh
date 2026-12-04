#!/bin/bash
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}   # repository root
# CellTag-multi splicing layer, step 1 of 147: the reference (added 2026-12-04). The deposited matrices' genome is
# celltag2.mm10.transgenes.3.0.1: 10x Genomics' mm10-3.0.0 reference (Ensembl 93 genes on GRCm38) with three
# transgenes added. Its genome FASTA and GTF are taken from 10x's own archive (streamed; the bundled STAR index
# is too old for STAR 2.7.11b and is not kept), the GTF is checked against the matrices' gene ids, and a STAR
# index is built in RAM disk.
set -u
R=${ROOT:-$ROOT}; E=${ALIGN_ENV:-$R/ext/env_align}/bin; W=${SHM:-/dev/shm/ctm_velo}
PY=${PY:-$R/env/bin/python}
mkdir -p $W/ref $W/tmp; cd $W/ref
t0=$(date +%s)
if [ ! -s genes.gtf ]; then
  rm -f genome.fa full.gtf
  curl -sS --retry 5 https://cf.10xgenomics.com/supp/cell-exp/refdata-cellranger-mm10-3.0.0.tar.gz \
    | tar xzf - --wildcards --strip-components=2 '*/fasta/genome.fa' '*/genes/genes.gtf'
fi
echo "ref: fasta $(stat -c %s genome.fa) bytes, gtf $(wc -l < genes.gtf) lines, $(( $(date +%s) - t0 )) s"
grep -c "^>" genome.fa
H5=$(ls $R/data/ctmulti/GSM6675617_*filtered_feature_bc_matrix.h5) $PY - <<'PY'
import h5py, os, re
with h5py.File(os.environ["H5"]) as h:
    g = h["matrix/features"]
    ids = [x.decode() for x in g["id"][:]]
    nm = [x.decode() for x in g["name"][:]]
gtf = set()
for line in open("genes.gtf"):
    m = re.search(r'gene_id "([^"]+)"', line)
    if m:
        gtf.add(m.group(1))
print("matrix features", len(ids), "; in the 10x GTF", sum(i in gtf for i in ids), "; GTF genes", len(gtf),
      "; matrix features not in the GTF:", [(i, n) for i, n in zip(ids, nm) if i not in gtf])
PY
t0=$(date +%s)
if [ ! -s $W/idx/SA ]; then
  rm -rf $W/idx $W/tmp/idx; mkdir -p $W/idx
  $E/STAR --runMode genomeGenerate --runThreadN 32 --genomeDir $W/idx --genomeFastaFiles genome.fa \
    --sjdbGTFfile genes.gtf --sjdbOverhang 100 --outFileNamePrefix $W/idx_ --outTmpDir $W/tmp/idx > $W/idx_stdout.txt 2>&1
  echo "index rc $?"
fi
echo "index: $(du -sh $W/idx | cut -f1), $(( $(date +%s) - t0 )) s"; tail -2 $W/idx_stdout.txt
echo "$(date) ref done"
