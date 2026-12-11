# Allosteric and active-site neighborhoods

Run from this directory (Python 3.10 or 3.11):

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1
python -B allosteric_analysis.py --output outputs
```

[The mapped sites](../../../data/biological_interpretation/allosteric_analysis/mapped_sites.csv.gz) contains the allosteric and active sites for the 416 [AlloBench](https://doi.org/10.1021/acsomega.5c01263) records included in this analysis in one-based UniProt coordinates. Allosteric sites were mapped from PDB coordinates using [SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/). For each query and attention head, [the selected residues](../../../data/biological_interpretation/allosteric_analysis/selections.csv.gz) gives the five highest-attention residues and five distinct random residues sampled from the same sequence window. The query itself was eligible.

A learned neighborhood or matched random residue set counts as one hit if it contains an active-site residue for an allosteric-site query, or vice versa, within the same record. For a query annotated as both, a hit in either or both directions counts once per record and head. In [the per-head results](../../../data/biological_interpretation/allosteric_analysis/allosteric_recovery_per_head.csv), `learned_neighborhood_hits` and `random_residue_set_hits` count queries with a hit for each attention head. Each hit frequency is the corresponding count divided by `query_count`. The command writes the per-head CSV and a `summary.json` with the pooled frequencies and the two-sided Wilcoxon signed-rank test on the 20 paired head-level frequencies to `outputs/`.
