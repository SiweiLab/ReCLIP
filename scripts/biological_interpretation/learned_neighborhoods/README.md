# Biological interpretation of learned neighborhoods

Run from this directory (Python 3.10 or 3.11):

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1
python -B neighborhood_statistics.py --output outputs
```

The [data directory](../../../data/biological_interpretation/learned_neighborhoods/) contains paired distances, ranked residues, matched domain selections, residue annotations and Cα distances. Sequence positions are one-based. Functional-site and domain annotations come from [UniProtKB](https://www.uniprot.org/) and [InterPro](https://www.ebi.ac.uk/interpro/). The data directory also contains the reference tables. The command writes recalculated tables to `outputs/`.

| Analysis | Statistic and control |
|---|---|
| Residue distances | Compare per-query mean distances for learned neighborhoods and random residues using a paired, two-sided Wilcoxon signed-rank test. Measure sequence and structural distance to the query and structural distance to the nearest annotated functional site. |
| Functional sites | Functional-site enrichment. Compare neighborhood residues with eligible background residues in the same sequence window, using a two-sided Fisher’s exact test. Positions selected by multiple heads count for each selection. For each annotation type, each eligible background position is counted once per query. |
| Domains | Domain co-localization. A learned neighborhood is co-localized if each of its five residues shares an annotated domain interval with the queried residue. Apply the same rule to the matched random residue set. The two fractions use the same denominator (`paired_neighborhoods`). Intervals are Wilson 95% CIs. Significance is assessed with a two-sided Fisher’s exact test. |
| Distance strata | Repeat enrichment and domain co-localization within each distance category. Enrichment uses **all** eligible positions in that category. For domain co-localization, draw as many distinct random positions as the head retained, from the same query window and category, excluding the query. |
| Amino-acid composition | Compare the learned residues with five distinct random positions per query and head from the same window, excluding the query (seed 20260411). Normalize each group by its own number of canonical residues. |

The stratified analysis uses three categories: **proximal in sequence** (≤10 amino acids), **distant in sequence but proximal in structure** (>10 amino acids and ≤10 Å), and **distant in both sequence and structure** (>10 amino acids and ≥20 Å). Sequence-distant positions without a qualifying structural distance are excluded. In enrichment tables, `modified` pools modified and lipid-modified residue counts. If a calculated P value underflows to zero, `p_value` is left blank and `p_bound` reports `<1e-200`.
