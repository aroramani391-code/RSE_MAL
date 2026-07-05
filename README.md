# RSE-Mal

**Modality-Balanced Cross-Modal Fusion with Convex-Weighted Stacked Ensembles for Malware Family Classification**

Reference implementation for the RSE-Mal paper. The code reproduces the full
pipeline: dual-view (byte-image + tabular) feature construction, a four-layer
ViT and an MLP encoder, **Rolling-Query** cross-modal fusion with an
attention-imbalance rate and query rotation, an **SAE-V** sparse-autoencoder
module for alignment and sample screening, and a **convex-weighted stacked
ensemble** over heterogeneous base learners. It also reproduces the evaluation
protocol (10×3 repeated stratified cross-validation), the statistical tests
(McNemar with Holm correction, Friedman/Nemenyi), the ablation ladder, and the
modality-corruption sensitivity analysis.

Because the BIG 2015 corpus cannot be redistributed, the repository ships with a
faithful **synthetic-data demo** so the entire pipeline runs end-to-end with no
external data. Synthetic numbers verify that the machinery is correct; plug in
the real corpus to reproduce the paper's absolute accuracies.

---

## Method at a glance

```
 BIG 2015 sample (.bytes + .asm)
        │
   ┌────┴────┐
   ▼         ▼
byte-image   760 tabular
(224×224)    features
   │            │
ViT encoder  MLP encoder            (rse_mal/encoders.py)
   └────┬───────┘
        ▼
 Rolling-Query fusion   ── AIR > β → rotate query   (rse_mal/fusion.py)
        ▼
 SAE-V alignment + sample screening (τ, λ1, λ2)     (rse_mal/sae_v.py)
        ▼
 fused representation ─► softmax · GBT · RF · SVM    (rse_mal/ensemble.py)
        ▼
 convex-weighted stacking on the simplex (Eqs. 20-22)
        ▼
 nine-family prediction
```

The metaheuristic of earlier drafts is **replaced** by a convex program: the
final posterior is a convex combination of base-learner posteriors whose weights
minimise validation cross-entropy on the probability simplex. The solve is
deterministic (projected gradient descent), has no random seed, and no tunable
control parameters.

---

## Installation

```bash
git clone <your-fork-url> rse-mal
cd rse-mal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The torch-free **fast** path needs only `numpy`, `scipy`, `scikit-learn`,
`PyYAML` and `Pillow`. The **deep** path additionally needs `torch`;
`matplotlib` is optional (figures only).

---

## Quick start

Run the whole reproduction on synthetic data in seconds (no PyTorch required):

```bash
python scripts/run_reproduce.py --config configs/demo.yaml --mode fast \
    --scale 0.07 --folds 5 --repeats 3
```

This prints Table 6 (multiclass results), a bootstrap 95% CI, Table 8 (paired
McNemar tests), the Friedman/Nemenyi result, Table 9 (ablation), and the solved
convex weights.

Run the **faithful** neural pipeline (ViT + Rolling-Query + SAE-V) on synthetic
data:

```bash
python scripts/run_reproduce.py --mode deep --scale 0.06 --epochs 15
```

Reproduce on the **real** BIG 2015 corpus:

```bash
python scripts/run_reproduce.py --mode deep --data-root /path/to/BIG2015
```

Regenerate the figures:

```bash
python scripts/make_figures.py --mode fast --out figures/
```

---

## Using the real BIG 2015 data

1. Obtain the Microsoft Malware Classification Challenge (BIG 2015) corpus.
2. Arrange it as:

   ```
   BIG2015/
     train/<id>.bytes      # raw hex byte stream
     train/<id>.asm        # IDA-Pro disassembly
     trainLabels.csv       # id,Class  (Class in 1..9)
   ```

3. Implement `extract_tabular_features` in `rse_mal/data.py` with your
   opcode/API/header parser (the feature groups of Table 4 are documented in the
   function's docstring). Everything else — byte-image rendering, SHA-256 and
   import-hash de-duplication, the correlation filter, the cross-fold leakage
   guard — is already implemented and wired in.
4. Point `--data-root` (or `data.root` in the config) at the folder.

The byte-image renderer (Eqs. 1-3), the de-duplication controls (Section 4.1)
and the correlation filter (816 → 760 features, Table 4) are ready to use out of
the box.

---

## Repository layout and mapping to the paper

| File | Paper component |
| --- | --- |
| `configs/default.yaml` | All hyperparameters (Table 5), family counts (Table 3), baseline recipes (Table 11) |
| `configs/demo.yaml` | Lightweight overrides for fast torch-free runs |
| `rse_mal/data.py` | Byte-image rendering (Eqs. 1-3); SHA-256 + import-hash dedup and leakage guard (§4.1); correlation filter 816→760 (Table 4); real loader stub + synthetic generator |
| `rse_mal/encoders.py` | Four-layer ViT image encoder and three-layer MLP tabular encoder (§3.3) |
| `rse_mal/fusion.py` | Rolling-Query cross-modal fusion, attention-imbalance rate and query rotation (§3.4, Eqs. 7-13) |
| `rse_mal/sae_v.py` | SAE-V sparse autoencoder: cross-modal weighting (τ), alignment, sample screening (§3.5-3.6, Eqs. 14-19) |
| `rse_mal/deep_model.py` | End-to-end `RSEMalNet` + training loop with the total loss (Eq. 23) |
| `rse_mal/ensemble.py` | Heterogeneous base learners and **convex-weighted stacking** on the simplex (§3.7, Eqs. 20-22) |
| `rse_mal/metrics.py` | Accuracy, macro-F1 (Eq. 24), MCC (Eq. 25), log-loss (§4.3) |
| `rse_mal/cv.py` | 10×3 repeated stratified cross-validation (§4.3) |
| `rse_mal/stats.py` | McNemar + Holm (Eq. 26, Table 8), Friedman/Nemenyi, bootstrap CIs |
| `rse_mal/pipeline.py` | Orchestrates a fold: features → base learners → stacking; ablation variants (Table 9) |
| `scripts/run_reproduce.py` | Main entry point: prints Tables 6, 8, 9, the CI, and the convex weights |
| `scripts/make_figures.py` | Regenerates the per-fold (Fig. 8), ablation (Fig. 9) and AIR (Fig. 10) figures |

---

## Key hyperparameters (Table 5)

| Symbol | Meaning | Value |
| --- | --- | --- |
| `d` | shared embedding dimension | 256 |
| `τ` | SAE-V cross-modal selection threshold | 0.62 |
| `β` | AIR threshold for query rotation | 0.30 |
| `ρ` | query rotation gain | 2.0 |
| `λ1` | SAE-V sparsity coefficient | 5e-3 |
| `λ2` | SAE-V alignment coefficient | 0.10 |
| — | SAE-V dictionary expansion factor | 16 |
| — | optimizer / lr / batch | SGD / 1e-3 / 64 |

All of these live in `configs/default.yaml` and can be overridden on the command
line or with a custom config.

---

## What the synthetic demo does and does not show

The synthetic generator builds nine families with the paper's class imbalance
(Table 3, scaled down for speed). Each family has a distinct prototype in **both**
views, but a few class pairs are made confusable **within one modality only**, so
a single-modality model makes residual errors that fusion resolves. As a result
the demo reliably shows the qualitative story of the paper — **fusion clearly beats
either single modality, with highly significant McNemar and Friedman results**, and
the convex stacking improves probability calibration (lower log-loss).

It does **not** reproduce the paper's exact accuracies, and in the torch-free
`fast` mode RSE-Mal and early concatenation are essentially equivalent because
they use the same both-modality features; the advantage of Rolling-Query and
SAE-V over plain concatenation appears in `deep` mode on real data. Treat the
synthetic numbers as a correctness check on the machinery, not as results.

---

## Citation

If you use this code, please cite the RSE-Mal paper. A `CITATION.cff` /
BibTeX entry can be added here once the paper's publication details are final.

## License

Released under the MIT License (see `LICENSE`).
