# PolyMed: A Decentralized Digital Health Ecosystem

This repository contains the source code for the PolyMed platform, a decentralized health ecosystem detailed in the paper "Decentralized Digital Health Ecosystems: A Unified Architecture for AI-Enhanced Medical Record Management."

The project is composed of two primary components, located in their respective folders: `ai-model` and `smart-contracts`.

## Abstract

Traditional Electronic Health Record (EHR) systems suffer from critical vulnerabilities in security, interoperability, and patient data control. This paper introduces PolyMed, a novel decentralized platform designed to address these challenges. It uses the Polygon blockchain for immutable record-keeping and a Decentralized Autonomous Organization (DAO) for transparent governance. The integrated AI model, leveraging a LightGBM classifier on a rich set of engineered features, achieves an Area Under the Curve (AUC) of 0.8686 and an accuracy of 87.25% in emergency detection, demonstrating high reliability on a clinically relevant and imbalanced dataset.

---

## Component 1: AI for Emergency Detection

### Overview
The `ai-model` directory contains the Python implementation of the AI-driven emergency detection module. The methodology involves exhaustive feature engineering to transform raw time-series data from the PhysioNet 2012 Challenge dataset into a tabular format, followed by training a highly-tuned LightGBM classifier using the Optuna framework for automated hyperparameter optimization.

### Final Performance
The model achieves a competitive result on this challenging dataset.

| Metric                | Score  |
| :-------------------- | :----- |
| **Final Test AUC** | 0.8686 |
| **Final Test Accuracy** | 87.25% |
| **Emergency F1-Score** | 0.53   |

### AI Module: Setup & Usage

**1. Navigate to the directory:**
```bash
cd ai-model
````

**2. Install dependencies:**
It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
pip install -r requirements.txt
```

**3. Run the Training Pipeline:**
The script is self-contained and will automatically download the dataset, perform all processing and training steps, and print a final report.

**Note**: This is a computationally intensive process. The feature engineering may take 15-30 minutes, and the hyperparameter tuning (`n_trials=50`) may take over an hour.

```bash
python train_model.py
```

-----

## Component 2: Core Smart Contract Architecture

### Overview

The `smart-contracts` directory contains the Solidity code for the key architectural components of the PolyMed on-chain system. These contracts represent the primary building blocks for managing identity, data, governance, and finance as detailed in the paper. They showcase the modular, hub-and-spoke design pattern and the key logic for each domain, serving as the foundation of the decentralized application.

### Key Contracts

  - **`PolyMed.sol`**: The main registry contract.
  - **`AuthSC.sol`**: Manages patient/doctor identity via Soulbound Tokens (SBTs).
  - **`EHRDataSC.sol`**: Handles logic for storing and retrieving pointers to encrypted EHRs.
  - **`PolyMedGovernor.sol`**: The core DAO contract for decentralized governance.
  - **`DeFiLoanSC.sol`**: Contains the logic for the DeFi microloan and staking platform.
  - *(Other contracts for appointments, prescriptions, and IoT data are also included.)*

<!-- end list -->
