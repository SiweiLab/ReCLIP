# Peptide–MHC binding comparison with NetMHCpan

We compared ReCLIP with NetMHCpan 4.1b on six class I alleles held out from ReCLIP training. We removed test peptides present in any of the published NetMHCpan 4.1 binding affinity (BA) or eluted ligand (EL) training partitions, regardless of allele. This removed 10,514 of 80,886 records. Both methods were evaluated on the same 70,372 records, including 3,396 positives.

Run both commands from the repository root with NumPy installed.

## Rebuild the test index

Extract the [class I data](../../../data/README.md) and obtain the [published NetMHCpan 4.1 training partitions](https://services.healthtech.dtu.dk/suppl/immunology/NAR_NetMHCpan_NetMHCIIpan/). Point the second argument to the directory containing `c000_ba` through `c004_ba` and `c000_el` through `c004_el`.

```bash
python -m scripts.peptide.netmhcpan.overlap_filter \
  data/ClassI_Model NetMHCpan_train Results/netmhcpan/test_rows.csv.gz
```

The index records the allele, original zero-based row number (excluding the CSV header), binary label and retention flag for each test record.

## Recompute from predictions

Use the [ReCLIP class I pipeline](../ReCLIP/) and a separately installed [NetMHCpan 4.1b](https://services.healthtech.dtu.dk/services/NetMHCpan-4.1/). Save the paired predictions in `Results/netmhcpan/paired_scores.csv` with exactly one row per retained key and these columns.

| Column | Meaning |
| --- | --- |
| `allele`, `row_id` | Keys from the test index where `retained=1`, e.g. allele `HLA-A02:02`. Match by original record identity before assigning row IDs. |
| `reclip_score` | ReCLIP positive-class probability |
| `affinity_nm` | NetMHCpan BA output `Aff(nM)`. The evaluation uses −log10(affinity in nM) so higher scores indicate stronger binding. |

```bash
python -m scripts.peptide.netmhcpan.evaluate Results/netmhcpan/auroc_by_allele.csv \
  --index Results/netmhcpan/test_rows.csv.gz \
  --scores Results/netmhcpan/paired_scores.csv
```

The output contains per-allele counts, AUROCs, differences, confidence intervals and P values. Optionally add `--save-draws Results/netmhcpan/draws.csv` to save the observed AUROCs and the paired bootstrap draws.

Within each allele, the paired bootstrap samples rows with replacement within each label and retention group in original row order. Only retained rows enter the AUROCs. Each method receives the same weights. The 95% intervals are the 2.5th and 97.5th percentiles of the 200 draws. The two-sided normal test divides the observed AUROC difference (ReCLIP minus NetMHCpan) by the sample standard deviation of the paired differences. Holm adjustment covers all six alleles.
