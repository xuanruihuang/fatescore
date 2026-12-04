#!/bin/bash
# Spliced and unspliced counts for the CellTag-multi RNA libraries (added 2026-12-04; user: "可以补").
# The deposited matrices (GEO GSE216521) carry no splicing layer, so the authors' raw reads (SRA, BioProject
# PRJNA894147: the 30 RNA libraries of the two data sets, listed in ctm_runs.tsv) are counted again:
#   reference  the matrices' own genome, celltag2.mm10.transgenes.3.0.1 = 10x mm10-3.0.0 (Ensembl 93, GRCm38
#              primary assembly) plus three transgenes; genome and GTF from 10x's mm10-3.0.0 archive (31,053 of
#              the matrices' 31,056 genes; the transgene sequences are not public); index built by ctm_ref.sh
#   reads      each run's .sra from NCBI's public mirror on AWS S3. The authors deposited Cell Ranger BAMs, so
#              each read is stored once with its alignment and with Cell Ranger's corrected cell barcode and
#              UMI (LINKAGE_GROUP "CB:...|UB:..."); vdb-dump reads both (the RefSeq chromosomes the alignments
#              refer to are fetched once into $SHM/sra), and 147b_dump.awk writes the reads of the authors'
#              cells as a cDNA FASTQ and a barcode FASTQ (16 bp barcode + 12 bp UMI)
#   counting   STARsolo 2.7.11b realigns the cDNA reads with Cell Ranger 4+ settings (--clipAdapterType
#              CellRanger4, --outFilterScoreMin 30, --soloUMIfiltering MultiGeneUMI_CR, --soloUMIdedup 1MM_CR),
#              whitelist = the library's cells (barcodes already corrected, exact match), features Gene and
#              Velocyto, no cell filter; 147a_solo_extract.py keeps the authors' cells in their order and
#              compares the gene counts with theirs
# Everything large lives in RAM disk ($SHM) and is deleted library by library; the next library downloads while
# the current one is counted, and decodes and maps while the two before it are in STARsolo's single-threaded
# counting step, which takes longer than decoding and mapping (scheduling only: each library's commands are the
# same). Output: $ROOT/out/ctm_velo/solo/<GSM>.npz and <GSM>_log.txt. Libraries that
# already have an npz are skipped, so the script resumes.
# Usage: 147_ctm_splice_quant.sh <runs.tsv>
set -u
ROOT=${ROOT:-$ROOT}
E=${ALIGN_ENV:-$ROOT/ext/env_align}/bin
PY=${PY:-$ROOT/env/bin/python}
W=${SHM:-/dev/shm/ctm_velo}
CODE=$(cd "$(dirname "$0")" && pwd)
RUNS=$1
OUTD=$ROOT/out/ctm_velo/solo
THREADS=${THREADS:-64}
NDUMP=${NDUMP:-24}
mkdir -p $W/sra $W/fq $W/tmp $OUTD
# downloads go through the compute server's local proxy (direct access to AWS is about 0.1 MB/s from there)
say () { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# dl <run> <nparts>: the .sra into $W/sra/<run>.sra in byte ranges that resume after a dropped connection; the
# size is checked against the server's Content-Length
dl () {
  local run=$1 n=$2 url=https://sra-pub-run-odp.s3.amazonaws.com/sra/$1/$1
  local len part i a b
  for i in 1 2 3 4 5 6; do   # total size from a one-byte range request, retried (a HEAD failed once through the proxy)
    len=$(curl -sS -m 60 -r 0-0 -D - -o /dev/null "$url" | awk -F/ 'tolower($0) ~ /^content-range/ {print $NF+0}' | tail -1)
    [ -n "$len" ] && [ "$len" -gt 0 ] && break; sleep 20
  done
  [ -n "$len" ] || { echo "dl $run: no length"; return 1; }
  if [ -s $W/sra/$run.sra ] && [ "$(stat -c %s $W/sra/$run.sra)" = "$len" ]; then return 0; fi
  part=$(( (len + n - 1) / n ))
  for i in $(seq 0 $((n - 1))); do
    a=$((i * part)); b=$((a + part - 1)); [ $b -ge $len ] && b=$((len - 1))
    (
      f=$W/sra/$run.p$i; touch $f; tries=0
      while [ "$(stat -c %s $f)" -lt $((b - a + 1)) ] && [ $tries -lt 200 ]; do
        curl -sS -m 3600 --speed-limit 50000 --speed-time 120 -r $((a + $(stat -c %s $f)))-$b "$url" >> $f || sleep 10
        tries=$((tries + 1))
      done
    ) &
  done
  wait
  : > $W/sra/$run.sra.tmp
  for i in $(seq 0 $((n - 1))); do cat $W/sra/$run.p$i >> $W/sra/$run.sra.tmp && rm $W/sra/$run.p$i; done
  if [ "$(stat -c %s $W/sra/$run.sra.tmp)" = "$len" ]; then mv $W/sra/$run.sra.tmp $W/sra/$run.sra
  else echo "dl $run: size mismatch"; return 1; fi
}

prep () {   # prep <run> <gsm>: decode the reads and start STARsolo in the background (pid in FINPID); returns
            # once STAR has mapped every read, so the FASTQs can go while it counts
  local run=$1 gsm=$2 t0 h5 lg=$OUTD/${2}_log.txt
  FINPID=""
  h5=$(ls $ROOT/data/ctmulti/${gsm}_*filtered_feature_bc_matrix.h5)
  : > $lg
  t0=$(date +%s)
  $PY -c "import h5py,sys; h=h5py.File(sys.argv[1]); print(chr(10).join(b.decode().rsplit('-',1)[0] for b in h['matrix/barcodes'][:]))" $h5 > $W/wl_$run.txt
  local nsp k a b u
  for u in $(cd $W/sra && timeout 300 $E/align-info $run.sra 2>/dev/null | grep -o 'remote::[^,]*' | sed 's/remote:://'); do
    [ -s $W/sra/$(basename $u) ] || curl -sS --retry 5 -m 900 -o $W/sra/$(basename $u) $u   # RefSeq chromosomes, once
  done
  nsp=$($E/vdb-dump -T SEQUENCE -C SPOT_COUNT -R 1 -f tab $W/sra/$run.sra)
  k=$(( (nsp + NDUMP - 1) / NDUMP ))
  local pids=""
  for i in $(seq 0 $((NDUMP - 1))); do
    a=$((i * k + 1)); b=$(( (i + 1) * k )); [ $b -gt $nsp ] && b=$nsp
    ( cd $W/sra && $E/vdb-dump -T SEQUENCE -C READ,LINKAGE_GROUP -f tab -R $a-$b $run.sra 2> $W/fq/${run}_$i.err | awk -v WL=$W/wl_$run.txt -v R1=$W/fq/${run}_$i.R1.fq -v R2=$W/fq/${run}_$i.R2.fq -v STATS=$W/fq/${run}_$i.stats -f $CODE/147b_dump.awk ) &
    pids="$pids $!"
  done
  wait $pids   # only the dump workers (the next library downloads and the previous ones count meanwhile)
  rm -f $W/sra/$run.sra
  echo "dump $(( $(date +%s) - t0 )) s: spots $nsp; $(cat $W/fq/${run}_*.stats | awk '{for(i=2;i<=NF;i+=2) s[$(i-1)]+=$i} END{for(k in s) printf "%s %d ", k, s[k]}'); errors: $(cat $W/fq/${run}_*.err | grep -v -c '^$')" >> $lg
  rm -rf $W/star_$run $W/tmp/star_$run; mkdir -p $W/star_$run
  ( star_count $run $gsm $h5 ) &
  FINPID=$!
  until grep -q "finished mapping" $W/star_$run/Log.out 2>/dev/null || ! kill -0 $FINPID 2>/dev/null; do sleep 10; done
  rm -f $W/fq/${run}_*.fq
}

star_count () {   # star_count <run> <gsm> <h5>: STARsolo, then keep the authors' cells; log in $OUTD/<gsm>_log.txt
  local run=$1 gsm=$2 h5=$3 lg=$OUTD/${2}_log.txt t0 rc cd bc
  cd=$(ls $W/fq/${run}_*.R2.fq | sort -V | paste -sd,); bc=$(ls $W/fq/${run}_*.R1.fq | sort -V | paste -sd,)
  t0=$(date +%s)
  $E/STAR --runThreadN $THREADS --genomeDir $W/idx --readFilesIn $cd $bc --soloType CB_UMI_Simple --soloCBwhitelist $W/wl_$run.txt --soloCBstart 1 --soloCBlen 16 --soloUMIstart 17 --soloUMIlen 12 --soloBarcodeReadLength 0 --soloStrand Forward --soloFeatures Gene Velocyto --soloCellFilter None --soloCBmatchWLtype Exact --soloUMIfiltering MultiGeneUMI_CR --soloUMIdedup 1MM_CR --clipAdapterType CellRanger4 --outFilterScoreMin 30 --outSAMtype None --outFileNamePrefix $W/star_$run/ --outTmpDir $W/tmp/star_$run > $W/star_$run/stdout.txt 2>&1
  rc=$?
  echo "STAR rc $rc, $(( $(date +%s) - t0 )) s" >> $lg
  grep -E "Number of input reads|Uniquely mapped reads %|% of reads mapped to multiple loci|% of reads unmapped: too short" $W/star_$run/Log.final.out >> $lg 2>/dev/null
  cat $W/star_$run/Solo.out/Gene/Summary.csv >> $lg 2>/dev/null
  rm -f $W/fq/${run}_*
  [ $rc -eq 0 ] || { say "$run STAR failed: $(tail -3 $W/star_$run/stdout.txt)"; return 1; }
  $PY -s $CODE/147a_solo_extract.py $W/star_$run/Solo.out $h5 $OUTD/$gsm.npz >> $lg 2>&1 || { say "$run extract failed: $(tail -3 $lg)"; return 1; }
  rm -rf $W/star_$run $W/tmp/star_$run $W/wl_$run.txt
  say "$run $gsm done: $(tail -1 $lg | cut -c1-400)"
}

pend=()
while read -r run gsm set; do [ -s $OUTD/$gsm.npz ] || pend+=("$run:$gsm"); done < $RUNS
say "${#pend[@]} libraries to count"
[ ${#pend[@]} -gt 0 ] || exit 0
run=${pend[0]%%:*}
( dl $run 6 > $W/dl_$run.txt 2>&1; echo "rc $?" >> $W/dl_$run.txt ) &
dlpid=$!
fin1=""; fin2=""
for i in "${!pend[@]}"; do
  run=${pend[$i]%%:*}; gsm=${pend[$i]##*:}
  t0=$(date +%s); wait $dlpid
  say "$run downloaded ($(stat -c %s $W/sra/$run.sra 2>/dev/null) bytes; waited $(( $(date +%s) - t0 )) s; $(paste -sd' ' $W/dl_$run.txt))"
  nxt=${pend[$((i + 1))]:-}
  if [ -n "$nxt" ]; then
    nrun=${nxt%%:*}
    ( dl $nrun 6 > $W/dl_$nrun.txt 2>&1; echo "rc $?" >> $W/dl_$nrun.txt ) &
    dlpid=$!
  fi
  if grep -q "rc 0" $W/dl_$run.txt; then
    prep $run $gsm
    [ -n "$fin2" ] && wait $fin2   # at most two libraries count while the next one decodes and maps
    fin2=$fin1; fin1=$FINPID
  else say "$run download failed; skipped"; fi
  df -h $W | tail -1
done
wait
say "all done"
