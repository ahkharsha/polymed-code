# PolyMed: A Decentralized Digital Health Ecosystem

[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffdgth.2025.1685628-blue)](https://doi.org/10.3389/fdgth.2025.1685628)
[![Published](https://img.shields.io/badge/Published-Frontiers%20in%20Digital%20Health%202025-success)](https://doi.org/10.3389/fdgth.2025.1685628)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Official codebase for the paper **"Decentralized digital health ecosystems: a unified architecture for AI-enhanced medical record management"** (*Frontiers in Digital Health*, 2025).

The repository is organized into two modular components:
- `ai-model/` - PhysioNet 2012 time-series feature engineering + Optuna-tuned LightGBM clinical emergency risk classifier
- `smart-contracts/` - Hub-and-spoke Solidity access-control, EHR pointer, governance, and staking contracts

---

## Abstract

Traditional Electronic Health Record (EHR) systems suffer from bottlenecks in security, interoperability, and patient data control. PolyMed pairs a decentralized identity and record-access architecture (Soulbound Tokens for clinician/patient verification and DAO governance) with an emergency risk classifier trained on PhysioNet 2012 clinical time series.

---

## Component 1: AI Emergency Risk Classifier (`ai-model/`)

The `ai-model/` directory transforms raw ICU physiological time-series records from the **PhysioNet 2012 Challenge** dataset into rich summary/trend tabular features and tunes a **LightGBM** classifier with **Optuna** (`n_trials=50`).

| Metric | Reported Value (`ai-model/train_model.py`) |
| :--- | :--- |
| **Test ROC-AUC** | 0.8686 |
| **Test Accuracy** | 87.25% |
| **Emergency F1-Score** | 0.53 |

### Running the AI Pipeline

```bash
cd ai-model
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
```

*Note: `train_model.py` downloads the PhysioNet 2012 archive automatically and runs feature engineering plus 50-trial Optuna hyperparameter optimization.*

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

This project is released under the [MIT License](./LICENSE).
