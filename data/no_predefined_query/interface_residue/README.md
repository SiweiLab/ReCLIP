# Interface-residue benchmark data

[records.csv.gz](records.csv.gz) contains the 38,400 DIPS-Plus chain-pair records used to construct the folds. Each row contains a unique `pair_id`, PDB and complex identifiers, the two chain identifiers, lengths, amino acid sequences and binary label strings (`labels_a`, `labels_b`). Residues follow the coordinate order of the observed chains in the experimental complex. The *i*th character of each label string corresponds to the *i*th residue of that sequence. `random_ppi_10fold` is the record's held-out test fold (0 through 9).

The chain sequences and labels are derived from DIPS-Plus v1.1 by Alex Morehead, Chen Chen, Ada Sedova and Jianlin Cheng. This distribution converts the released positive residue pairs to binary labels on both chains and adds fold assignments. The source data are licensed under CC BY 4.0. [Dataset](https://doi.org/10.5281/zenodo.5134732) · [Dataset paper](https://doi.org/10.1038/s41597-023-02409-3) · [License](https://creativecommons.org/licenses/by/4.0/)

To rebuild the table, extract `final_raw_dips.tar.gz` from the linked release. Run the following commands from `scripts/no_predefined_query/interface_residue/` in an environment with NumPy, pandas and dill. The optional `--verify-geometry` check requires SciPy. The input files are Python pickles and should come from the trusted release.

```bash
python make_labels.py /path/to/final_raw_dips --assign-folds --output rebuilt_records.csv.gz
```

## Residue scores

The [scores](scores/) directory contains one NumPy archive per method. Each file preserves the original prediction precision. The two trained models have one out-of-fold prediction per record. The four pretrained models were evaluated without fitting on DIPS-Plus.

| Files | Records with predictions |
| --- | ---: |
| `reclip_mlp.npz`, `sppider_seq.npz`, `alphafold3.npz`, `msa_pairformer.npz` | 38,400 each |
| `plmda_ppi.npz` | 37,869 |
| `pplm_contact.npz` | 36,022 |

The scoring script selects the intersection of the six sets of record IDs. PPLM-Contact used a combined chain-length limit of 1,023 residues in this benchmark. All six methods cover the 36,022 records within that limit.

Each archive contains `pair_ids` and two concatenated arrays of per-residue scores, `scores_a` and `scores_b`. For record *i* on chain A, read `scores_a[offsets_a[i]:offsets_a[i+1]]`; chain B uses the corresponding B arrays. Join to the label table by `pair_id`. Load the archives with `numpy.load(path, allow_pickle=False)`.

For a single contact map, run `python contact_to_interface_score.py map.npy --length-a 120 --length-b 95 --output residue_scores.npz` from `scripts/no_predefined_query/interface_residue/`, substituting the actual chain lengths. For a full MSA Pairformer matrix in chain A then chain B order, also pass `--full-matrix`.

## Statistical inputs

[holm_companion_tests_cutoff_0_5.csv](holm_companion_tests_cutoff_0_5.csv) contains the eleven other raw, natural-log *P* values in the original twelve-test Holm family (six metrics across two splits). The script recomputes the random-PPI AUROC test from residue scores and combines it with those eleven values. The 0.5 cutoff applies to the thresholded metrics in that family. AUROC uses the continuous residue scores.

To verify the data files, run `sha256sum -c SHA256SUMS` in this directory.
