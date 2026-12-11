# Prediction without predefined query residues

These tasks start from protein pairs without predefined query residues.

- [Binary PPI prediction](binary_ppi/) predicts whether a pair interacts.
- [Partner-conditioned interface-residue prediction](interface_residue/) scores
  the residues on each chain for the specified partner.

The [shared evaluation dependencies](../common/requirements.txt) are sufficient
for binary PPI score evaluation. The interface-residue workflow lists its
[CPU scoring dependencies](interface_residue/requirements.txt) separately.
