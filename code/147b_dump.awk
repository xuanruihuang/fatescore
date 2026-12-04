# 147_ctm_splice_quant.sh: one vdb-dump row per read (READ, LINKAGE_GROUP "CB:<16 bp>-1|UB:<12 bp>") to a
# cDNA FASTQ and a barcode FASTQ (cell barcode + UMI, the 10x read 1 layout), keeping only reads of the
# authors' cells (WL) that carry a corrected barcode and UMI; qualities are not used by STAR and are set to F
BEGIN { FS = "\t"; while ((getline l < WL) > 0) ok[l] = 1; q28 = "FFFFFFFFFFFFFFFFFFFFFFFFFFFF" }
{
  lg = $2
  if (substr(lg, 1, 3) != "CB:") { nocb++; next }
  cb = substr(lg, 4, 16)
  p = index(lg, "|UB:")
  if (!p) { noub++; next }
  ub = substr(lg, p + 4, 12)
  if (length(ub) != 12) { noub++; next }
  if (!(cb in ok)) { notcell++; next }
  L = length($1)
  if (!(L in Q)) { s = ""; for (i = 0; i < L; i++) s = s "F"; Q[L] = s }
  n++
  print "@" n "\n" $1 "\n+\n" Q[L] > R2
  print "@" n "\n" cb ub "\n+\n" q28 > R1
}
END { printf "rows %d kept %d no_barcode %d no_umi %d not_a_cell %d\n", NR, n, nocb, noub, notcell > STATS }
