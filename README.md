# PolyMed: A Decentralized Digital Health Ecosystem

[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffdgth.2025.1685628-blue)](https://doi.org/10.3389/fdgth.2025.1685628)
[![Published](https://img.shields.io/badge/Published-Frontiers%20in%20Digital%20Health%202025-success)](https://doi.org/10.3389/fdgth.2025.1685628)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Official codebase for the paper **"Decentralized digital health ecosystems: a unified architecture for AI-enhanced medical record management"** (*Frontiers in Digital Health*, 2025).

The repository is organized into two components:
- `main.ipynb` - End-to-end Jupyter notebook implementing PhysioNet 2012 time-series feature engineering (`744` features across `37` parameters), Optuna hyperparameter optimization, and 10-fold cross-validation (`LightGBM` vs. `Logistic Regression`)
- `smart-contracts/` - Hub-and-spoke Solidity access-control, EHR pointer, governance, and staking contracts

---

## Component 1: AI Emergency Risk Classifier (`main.ipynb`)

Evaluated over `4,000` patient time-series records from the **PhysioNet 2012 Challenge** dataset (`744` multi-window statistical & slope features) using 10-fold cross-validation (`main.ipynb`, Cell 7):

| Model (10-Fold CV) | Mean Accuracy ($\pm$ SD) | Mean ROC-AUC ($\pm$ SD) | Emergency Recall | Emergency F1 |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (Proposed)** | **80.33% $\pm$ 1.56%** | **0.8543 $\pm$ 0.0099** | 70.04% $\pm$ 1.65% | **0.4972 $\pm$ 0.0202** |
| Logistic Regression (Baseline) | 65.45% $\pm$ 5.26% | 0.7389 $\pm$ 0.0230 | 70.93% $\pm$ 2.60% | 0.3660 $\pm$ 0.0369 |

- **Statistical Significance (`LightGBM` vs. `Logistic Regression` on 10-fold AUC):** Paired $t$-test $t = 16.2001$ ($p < 0.0001$), Wilcoxon signed-rank $W = 0.0000$ ($p = 0.0020$).
- Open `main.ipynb` in JupyterLab or Google Colab to inspect saved outputs and evaluation plots or re-run end-to-end.

---

## Component 2: Smart Contract Architecture (`smart-contracts/`)

Modular hub-and-spoke Solidity contracts managing registry, identity, encrypted EHR pointers, DAO governance, and financial primitives:

- `PolyMed.sol` - Main protocol registry contract
- `core/AuthSC.sol` - Identity and role verification via Soulbound Tokens (SBTs)
- `core/EHRDataSC.sol` - Encrypted EHR pointer registration and consent gating
- `core/AppointmentSC.sol`, `core/PrescriptionSC.sol`, `core/IoTDataSC.sol` - Care workflow modules
- `governance/PolyMedGovernor.sol`, `governance/PolyMedGovToken.sol` - Decentralized governance contracts
- `finance/DeFiLoanSC.sol` - Healthcare microloan and staking logic

---

## Citation

```bibtex
@article{kumar2025digitalhealth,
  title={Decentralized digital health ecosystems: a unified architecture for AI-enhanced medical record management},
  author={Harsha Kumar A. and Preetham Venkatram C. and Saran N. and Disha Daniel and Praveen Joe I. R.},
  journal={Frontiers in Digital Health},
  year={2025},
  doi={10.3389/fdgth.2025.1685628}
}
```

---

## License

Released under the [MIT License](./LICENSE).
