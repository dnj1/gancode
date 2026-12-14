import pysam, numpy as np, pandas as pd
FAR=np.array([-12,-11,-10,10,11,12])
_cache={}
def center_of(ctx,fa):
    if ctx in _cache: return _cache[ctx]
    s=fa.fetch(ctx); kmer=ctx.split("_")[-1]; i=s.find(kmer); c=i+3 if i>=0 else -1
    _cache[ctx]=c; return c
def scan(bam_path,label):
    fa=pysam.FastaFile("old_oligo_4096.fa")
    b=pysam.AlignmentFile(bam_path,"rb",check_sq=False)
    rows=[]
    for r in b.fetch(until_eof=True):
        if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_reverse: continue
        q=r.query_qualities
        if q is None: continue
        c=center_of(r.reference_name,fa)
        if c<0: continue
        d={rp:qp for qp,rp in r.get_aligned_pairs() if rp is not None}
        qp=d.get(c)
        far=[q[d[c+o]] for o in FAR if (c+o) in d and d[c+o] is not None]
        if len(far)<4: continue
        if qp is None: mism=1; qc=0.0
        else:
            s=r.query_sequence; mism=int(s[qp]!="G"); qc=float(q[qp])
        dip=qc-float(np.mean(far))
        rows.append((r.query_name,r.reference_name,label,mism,dip))
    return rows
rows=scan("new10gan_filtered.bam",1); print(f"GCV: {len(rows):,} rows",flush=True)
rows+=scan("new11con_filtered.bam",0); print(f"total: {len(rows):,} rows",flush=True)
df=pd.DataFrame(rows,columns=["read_id","context","label","mismatch","quality_dip"])
df.to_parquet("/oldhome/dana/detector_v2/oligo_quality_mismatch.parquet",index=False)
print(df.groupby("label")[["mismatch","quality_dip"]].mean().round(4).to_string())
