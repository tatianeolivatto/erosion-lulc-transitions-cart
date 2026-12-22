# Land-cover transitions and linear erosion in urban areas: interpretable CART workflow

Code and data for the manuscript *Land-cover transitions within hydrological contributing areas and linear erosion in urban areas of São Paulo State, Brazil: an interpretable decision-tree approach* (Olivatto and Di Lollo; submitted).

The workflow asks two questions about linear erosion (rills and gullies) in urban and peri-urban areas:

1. Do land-cover **trajectories** (all transitions between two dates, whether or not the cover changed) discriminate erosion from non-erosion sites better than the land cover of the final date alone?
2. Which **spatial unit** is more suitable to summarise land cover: the **hydrological contributing area (HCA)** of the site or a **100 m buffer (B100)**?

For each site the share of each of 25 land-cover transition classes inside the unit is computed, and an interpretable Classification and Regression Tree (CART) is fitted, evaluated and compared.

## Repository structure

```
.
├── data/                 Two datasets (d_HCA.csv, d_B100.csv) and a data dictionary
├── src/
│   └── erosion_transition_cart.py   Complete analysis script
├── results/              Output of the script (tables, figures, run log)
├── notebooks/            Original exploratory notebooks (comments in Portuguese)
├── requirements.txt
├── CITATION.cff
└── LICENSE               MIT (code); data are CC BY 4.0, see data/README.md
```

## Quick start

```bash
git clone https://github.com/tatianeolivatto/REPOSITORY-NAME.git
cd REPOSITORY-NAME
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/erosion_transition_cart.py --hca data/d_HCA.csv --b100 data/d_B100.csv --out results
```

The run takes a few minutes on a laptop. All random procedures use fixed seeds, so the outputs should match the files in `results/` (small numerical differences can appear with other scikit-learn versions). Tested with Python 3.12, pandas 3.0, numpy 2.5, scipy 1.18, scikit-learn 1.9 and matplotlib 3.11.

## What the script does

1. **Data preparation.** Reads the two datasets, names the 25 transition classes (e.g., `FO_FO` = forest that stayed forest, `FA_NV` = agriculture converted to non-vegetated land) and divides each row by its total so the predictors are proportions that sum to 1.
2. **Exploratory analysis.** Descriptive statistics, Pearson and Spearman correlations with the response, Mann–Whitney U test, and correlations among predictors.
3. **Tuning and hold-out validation.** Stratified 80/20 split; randomized search (50 candidates, 5-fold cross-validation, recall as selection metric) on the 80% part; evaluation on the 20% hold-out set (confusion matrix, precision, recall, specificity, F1, ROC AUC).
4. **Interpretation.** Tree plots and Gini importance.
5. **Additional analyses.** Repeated stratified cross-validation (10 × 5 folds) comparing the 25-class transition model with a model that uses the final-date land cover only and with a model that uses the HCA size only; corrected resampled t-test; bootstrap of AUC differences; permutation importance; stability of the root split; and a paired comparison of class proportions between the HCA and the buffer at the same sites (`hca_vs_b100_context.csv`).

## Outputs and the manuscript

| File in `results/` | Content | Manuscript |
|---|---|---|
| `descriptive_*.csv`, `correlations_*.csv` | Descriptive statistics, Pearson, Spearman, Mann–Whitney p-values | Table 2, Section 3.1 |
| `validation_metrics_*.csv`, `best_params_*.csv` | Hold-out metrics and tuned hyperparameters | Table 3, Section 3.2 |
| `confusion_*.png`, `roc_*.png` | Confusion matrices and ROC curves | Fig. 7 |
| `tree_*.png`, `importance_*.png`, `gini_importance_*.csv` | Trees and variable importance | Figs. 8–9, Section 3.3 |
| `repeated_cv_table.csv`, `bootstrap_auc_differences.csv` | Cross-validated comparison of models | Table 4, Section 3.4 |
| `permutation_importance_*.csv`, `root_split_frequency_*.csv`, `hca_area_by_class.csv` | Importance and stability checks | Section 3.4 |
| `hca_vs_b100_context.csv` | Paired tests of class proportions, HCA versus buffer | Sections 3.1 and 4.2 |
| `run_log.txt` | Full console output of the run | – |

## Using the workflow in another region

The workflow does not depend on Brazilian data. You need:

| Input | Used here | Examples elsewhere |
|---|---|---|
| Linear erosion inventory (points) | IPT inventory, 2010 | Any georeferenced inventory |
| Digital elevation model | SRTM-derived DEM | SRTM, Copernicus GLO-30, national LiDAR |
| Multi-date land cover | MapBiomas Collection 9, 30 m | ESA CCI Land Cover, CORINE, NLCD, national maps |
| Urban areas | 2010 census sectors | Global Human Settlement Layer, national boundaries |

Steps: (i) sample non-erosion points in urban areas beyond an exclusion distance (2.5 km here) from the contributing areas of the erosion points; (ii) delineate the HCA of every point from the DEM (fill, flow direction, watershed) and a fixed-radius buffer; (iii) overlay each unit with a transition raster (initial class × 100 + final class, five aggregated classes) and tabulate the area of each class; (iv) save the result in the format of `data/d_HCA.csv` (see `data/README.md`) and run the script. If your legend or number of classes differs, edit the `CLASS_NAMES` dictionary at the top of the script.

The GIS steps (3.2 of the manuscript) were run in a desktop GIS and are not scripted here. The findings are for São Paulo State; the procedure, not the numerical results, is what is meant to transfer.

## Known limitations

Evaluation uses random, class-stratified splits (no spatial validation). The hyperparameters are tuned on the training part and the repeated cross-validation reuses these data, so its estimates are meant for comparing models, not as absolute performance. The inventory records erosion observed in 2010 without dating its formation. See the manuscript for details.

## Citation

Please cite the article and this repository (see `CITATION.cff`). A DOI will be added after archiving on Zenodo.

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0; please also acknowledge the original sources listed in `data/README.md`.

## Contact

Tatiane Ferreira Olivatto — tatianeolivatto@ufscar.br
Graduate Program in Urban Engineering, Federal University of São Carlos (UFSCar), Brazil.
