# Microbiome: Human Microbiome Project (HMQCP v35)

Code for the microbiome results: the Stage 1 audit, the Stage 2 origin analysis and the Stage 3
read-depth threshold experiments on the HMP 16S rRNA OTU table and its sample mapping file.

## Data

The data are not redistributed. Download the HMQCP v35 OTU table (`otu_table_psn_v35.txt.gz`) and
the mapping file (`v35_map_uniquebyPSN.txt.bz2`) from the HMP Data Analysis and Coordination
Center (<https://www.hmpdacc.org/HMQCP/>) and decompress them into `data/`.

## Analyses

```
python stage1_audit.py            --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
python stage2_origins.py          --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
python stage3_depth_thresholds.py --otu data/otu_table_psn_v35.txt --meta data/v35_map_uniquebyPSN.txt
```

Each script writes a Markdown report to `reports/`.

| Script | Content |
|---|---|
| `stage1_audit.py` | Conformance of identifiers, counts, vocabularies and taxonomy; linkage between OTU table and mapping file; visit and body-site coverage; read depth and sparsity; duplicates; quality flags |
| `stage2_origins.py` | M1 centre, body site and read depth; M2 dropout between visits; M3 community outliers by centre; M4 centre and visit |
| `stage3_depth_thresholds.py` | Minimum read-depth thresholds: centre and body-site composition of the retained samples, retention of paired subjects, and the between-visit change score of subjects sequenced at one or at two centres |
| `hmp_common.py` | Loading, linkage, Shannon diversity, Bray-Curtis dissimilarity, visit pairs |

## Definitions and parameters

| Quantity | Value | Where |
|---|---|---|
| Centre | `RUNCENTER`; samples with a combined label such as `BCM,BI` are left out of per-centre comparisons in Stage 2 and assigned to the first-listed centre in Stage 3 | `hmp_common.py` |
| Low read depth | fewer than 1,000 reads | `hmp_common.py` |
| Renamed phyla | Firmicutes, Bacteroidetes, Proteobacteria, Actinobacteria, Fusobacteria, Tenericutes (Oren and Garrity 2021) | `stage1_audit.py` |
| Returner | subject with at least one sequenced visit-2 sample | `stage2_origins.py` |
| Community outlier | Bray-Curtis distance to the mean profile of the body site in the top 5% for that site | `stage2_origins.py` |
| Visits at different centres (Stage 2) | the sets of `RUNCENTER` labels of a subject's visit-1 and visit-2 samples differ | `stage2_origins.py` |
| Depth thresholds | 1,000, 2,000, 3,000, 5,000, 7,500 and 10,000 reads (`--thresholds`) | `stage3_depth_thresholds.py` |
| Composition cohort | one sample per subject and body site, the first visit available | `stage3_depth_thresholds.py` |
| Body site retained | at least 20 samples | `stage3_depth_thresholds.py` |
| Pair | visit-1 and visit-2 sample of one subject at one body site; retained if both reach the threshold | `hmp_common.py` |
| Switcher | pair sequenced at two centres; in the change score, subject with such a pair at any body site | `stage3_depth_thresholds.py` |
| Change score | Bray-Curtis dissimilarity between visits, z-scored within body site (sites with at least 15 pairs), averaged over the subject's sites (at least 3); thresholds with at least 20 subjects are reported | `stage3_depth_thresholds.py` |
| Trend test | slope of the rank-biserial correlation over thresholds with at least 60 subjects, against nested random removal of the same number of subjects | `stage3_depth_thresholds.py` |
| Random removal | 1,000 permutations (`--n-perm`), seed 0 (`--seed`) | `stage3_depth_thresholds.py` |
| Rarefaction | both samples of a pair subsampled without replacement to the threshold, mean of 10 draws (`--n-rarefactions`) | `stage3_depth_thresholds.py` |

Requirements: `pandas`, `numpy`, `scipy`, `tabulate`.
