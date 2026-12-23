# VANET Federated Attack Detection
## Member 2 – Data Preprocessing and Centralized Machine Learning

**Branch:** `feature/data-preprocessing-ml`  
**Dataset:** VeReMi Extension Dataset  
**Primary responsibilities:** Dataset exploration, preprocessing, feature engineering, centralized machine learning, feature selection, and model evaluation.

---

# 1. Overview

This document explains the work completed by Member 2 in the VANET Federated Attack Detection project.

The main objective is to prepare the VeReMi dataset and build centralized machine learning models that can distinguish between normal and malicious/faulty VANET messages.

The implementation consists of four major stages:

1. Dataset exploration and preprocessing.
2. Feature engineering and dataset preparation.
3. Centralized machine learning and feature selection.
4. Model evaluation and prediction.

The scripts are organized so that each task can be executed independently.

# 2. Project Folder Structure

The relevant project structure is:

```text
VANET-Federated-Attack-Detection/
│
├── centralized_ml/
│   ├── models/
│   │   ├── xgb_original.joblib
│   │   └── xgb_selected.joblib
│   │
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_analysis.py
│   └── predict.py
│
├── preprocessing/
│   ├── create_dev_sample.py
│   ├── data_analysis.py
│   ├── feature_extraction.py
│   └── prepare_dataset.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── requirements.txt
└── .gitignore
```

**Important:** The dataset and trained model files are excluded from Git through `.gitignore`. They must be made available separately when another team member needs them.

# 3. Environment Setup

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd VANET-Federated-Attack-Detection
```

### Step 2: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

### Step 3: Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
pip install -r requirements.txt
```

The implementation uses:

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Joblib

### Step 5: Add the dataset

Place the VeReMi CSV file in:

```text
data/raw/mixalldata_clean.csv
```

The dataset is not included in the Git repository.

# 4. Preprocessing Files

## 4.1 data_analysis.py

**Location:** `preprocessing/data_analysis.py`

### Purpose

This script performs initial exploration of the VeReMi dataset.

It helps understand:
- Number of rows and columns.
- Column names.
- Missing values.
- Duplicate records.
- Class distribution.
- Attack distribution.
- Unique sender information.

### Execute

```powershell
python preprocessing/data_analysis.py
```

### Dataset observations

The original dataset contains:

| Property | Value |
|---|---:|
| Rows | 3,194,808 |
| Columns | 20 |
| Unique senders | 24,663 |
| Unique senderPseudo values | 118,909 |
| Missing values | None |
| Exact duplicate rows | None |

The dataset contains normal, attack, and fault records.

## 4.2 create_dev_sample.py

**Location:** `preprocessing/create_dev_sample.py`

### Purpose

The original dataset is large. Training and experimenting directly on the entire dataset can take more time.

This script creates a smaller development dataset using stratified sampling.

Stratified sampling ensures that the sample approximately preserves the original class distribution.

### Execute

```powershell
python preprocessing/create_dev_sample.py
```

### Output

```text
data/processed/dev_sample.csv
```

Approximately 200,002 records are generated.

**Why use a development sample?**

It allows faster experimentation without repeatedly processing all 3.19 million records.

## 4.3 feature_extraction.py

**Location:** `preprocessing/feature_extraction.py`

### Purpose

This script creates additional features from the existing vehicle movement information.

Three features are generated.

**1. Speed magnitude**

```python
speed_magnitude = sqrt(spdx² + spdy²)
```

It represents the magnitude of the vehicle's velocity.

**2. Acceleration magnitude**

```python
acceleration_magnitude = sqrt(aclx² + acly²)
```

It represents the magnitude of vehicle acceleration.

**3. Heading magnitude**

```python
heading_magnitude = sqrt(hedx² + hedy²)
```

It represents the magnitude of the heading vector.

### Execute

```powershell
python preprocessing/feature_extraction.py
```

### Output

```text
data/processed/features.csv
```

Output shape:

```text
200002 rows × 23 columns
```

These engineered features provide additional movement-related information to the machine learning models.

## 4.4 prepare_dataset.py

**Location:** `preprocessing/prepare_dataset.py`

### Purpose

This script prepares the final binary classification dataset.

The original `Attack` column contains three categories:

- Normal
- Attack
- Fault

For binary classification, the labels are mapped as follows:

| Original label | Binary label |
|---|---:|
| Normal | 0 |
| Attack | 1 |
| Fault | 1 |

Therefore:

- 0 represents Normal.
- 1 represents Malicious (Attack or Fault).

The script also removes target-related columns to prevent data leakage.

The following columns are not used as model inputs:

- `Attack`
- `Attack_type`
- `class`

The `sender` and `senderPseudo` columns are also excluded from model inputs because they are identifiers.

### Execute

```powershell
python preprocessing/prepare_dataset.py
```

### Output

```text
data/processed/final_dataset.csv
```

Dataset shape:

```text
200002 rows × 21 columns
```

Class distribution:

| Class | Records | Percentage |
|---|---:|---:|
| Normal (0) | 118,977 | 59.49% |
| Malicious (1) | 81,025 | 40.51% |

# 5. Centralized Machine Learning

The centralized ML implementation contains four main scripts.

## 5.1 train.py

**Location:** `centralized_ml/train.py`

### Purpose

This script trains centralized machine learning models.

Two algorithms are supported:

1. Random Forest
2. XGBoost

It supports two dataset configurations:

- Original: 18 model input features.
- Selected: 11 model input features.

The identifier columns `sender` and `senderPseudo` are excluded.

### Available commands

**Train Random Forest using original features:**

```powershell
python centralized_ml/train.py --model rf --dataset original
```

**Train XGBoost using original features:**

```powershell
python centralized_ml/train.py --model xgb --dataset original
```

**Train XGBoost using selected features:**

```powershell
python centralized_ml/train.py --model xgb --dataset selected
```

### Model configurations

Random Forest:

- Number of estimators: 100
- Maximum depth: 15
- Class weighting: `{0: 1, 1: 2}`

XGBoost:

- Number of estimators: 200
- Maximum depth: 6
- Learning rate: 0.1
- Scale positive weight: Calculated from the training class distribution.
- Evaluation metric: Log loss.

The dataset is divided into 80% training and 20% testing using stratified splitting.

### Model output

Trained models are saved in:

```text
centralized_ml/models/
```

Examples:

```text
xgb_original.joblib
xgb_selected.joblib
```

The saved artifact contains:

- Trained model.
- Ordered list of model input features.

## 5.2 feature_analysis.py

**Location:** `centralized_ml/feature_analysis.py`

### Purpose

This script performs feature importance analysis and feature selection.

Feature importance identifies which input features are most useful to the trained XGBoost model.

Feature selection creates a smaller dataset containing the selected features.

### Available commands

**Calculate feature importance:**

```powershell
python centralized_ml/feature_analysis.py --task importance
```

**Perform feature selection:**

```powershell
python centralized_ml/feature_analysis.py --task selection
```

**Perform both operations:**

```powershell
python centralized_ml/feature_analysis.py --task both
```

### Feature importance results

The three highest-ranked features were:

| Feature | Importance |
|---|---:|
| speed_magnitude | 0.343798 |
| heading_magnitude | 0.265169 |
| acceleration_magnitude | 0.135269 |

These three features account for approximately 74.42% of the model's total split-based feature importance.

Feature importance indicates how the model uses features. It does not establish that those features independently cause an attack.

### Selected features

The following 11 features were selected:

```python
SELECTED_FEATURES = [
    "speed_magnitude",
    "heading_magnitude",
    "acceleration_magnitude",
    "posx",
    "posy",
    "hedx",
    "hedy",
    "spdy",
    "spdx",
    "aclx",
    "acly"
]
```

### Output

```text
data/processed/feature_importance.png
data/processed/selected_features.csv
```

The selected dataset contains:

```text
200002 rows × 12 columns
```

This includes 11 input features and one target column.

## 5.3 evaluate.py

**Location:** `centralized_ml/evaluate.py`

### Purpose

This script evaluates the trained model configurations using two evaluation strategies.

**1. Random split**

The dataset is divided randomly into training and testing partitions while preserving class proportions.

**2. Grouped split**

The dataset is divided using `senderPseudo` as the grouping variable.

This ensures that the same `senderPseudo` identifier does not appear in both training and testing partitions.

It provides a stricter evaluation than a random split for this grouping definition.

### Available commands

**Evaluate original features using random split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split random
```

**Evaluate selected features using random split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset selected --split random
```

**Evaluate original features using grouped split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split grouped
```

**Evaluate selected features using grouped split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset selected --split grouped
```

### Evaluation metrics

The script reports:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- False Positive Rate (FPR)
- False Negative Rate (FNR)

Definitions:

```text
FPR = FP / (FP + TN)

FNR = FN / (FN + TP)
```

A false positive means a normal message is incorrectly classified as malicious.

A false negative means a malicious message is incorrectly classified as normal.

## 5.4 predict.py

**Location:** `centralized_ml/predict.py`

### Purpose

This script provides a reusable prediction interface.

It loads the saved selected-feature XGBoost model and accepts an input record containing the 11 selected features.

It validates the input and returns:

- Predicted class.
- Predicted label.
- Malicious-class probability.

### Execute

```powershell
python centralized_ml/predict.py
```

### Example output

```text
{
    'prediction': 1,
    'label': 'Malicious',
    'malicious_probability': 0.9790081977844238
}
```

The sample input inside the script is illustrative. Its prediction is only a functionality test, not a real-world validation result.

### Reusing the prediction interface

The predictor can also be imported by another Python module:

```python
from centralized_ml.predict import VANETPredictor

predictor = VANETPredictor()

sample = {
    "speed_magnitude": 12.5,
    "heading_magnitude": 1.0,
    "acceleration_magnitude": 0.8,
    "posx": 100.0,
    "posy": 200.0,
    "hedx": 0.5,
    "hedy": 0.5,
    "spdy": 8.0,
    "spdx": 9.0,
    "aclx": 0.3,
    "acly": 0.4
}

result = predictor.predict(sample)

print(result)
```

The input must contain the same feature definitions and calculations used during training.

# 6. Execution Order – Complete Pipeline

For a fresh execution, follow this order:

### Step 1: Explore the dataset

```powershell
python preprocessing/data_analysis.py
```

### Step 2: Create development sample

```powershell
python preprocessing/create_dev_sample.py
```

### Step 3: Extract additional features

```powershell
python preprocessing/feature_extraction.py
```

### Step 4: Prepare binary classification dataset

```powershell
python preprocessing/prepare_dataset.py
```

### Step 5: Perform feature analysis and selection

```powershell
python centralized_ml/feature_analysis.py --task both
```

### Step 6: Train centralized XGBoost model

```powershell
python centralized_ml/train.py --model xgb --dataset original
```

### Step 7: Train selected-feature XGBoost model

```powershell
python centralized_ml/train.py --model xgb --dataset selected
```

### Step 8: Evaluate both models

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split random

python centralized_ml/evaluate.py --model xgb --dataset selected --split random

python centralized_ml/evaluate.py --model xgb --dataset original --split grouped

python centralized_ml/evaluate.py --model xgb --dataset selected --split grouped
```

### Step 9: Test prediction interface

```powershell
python centralized_ml/predict.py
```

**Note:** The model training and evaluation scripts train their own models. Running `evaluate.py` does not simply load the saved model artifacts from `train.py`.

# 7. Centralized Model Results

The following are the recorded results from the consolidated implementation.

## 7.1 Random split results

| Model | Features | Accuracy |
|---|---:|---:|
| XGBoost – Original | 18 | 81.47% |
| XGBoost – Selected | 11 | 81.59% |

The selected-feature model has a marginally higher accuracy while using fewer features.

This does not establish a statistically significant improvement.

## 7.2 Grouped split results

| Metric | Original | Selected |
|---|---:|---:|
| Accuracy | 80.68% | 80.75% |
| Malicious precision | 0.92 | 0.92 |
| Malicious recall | 0.57 | 0.57 |
| Malicious F1-score | 0.70 | 0.70 |
| False Positive Rate | 3.39% | 3.42% |
| False Negative Rate | 43.42% | 43.19% |

Both models show similar performance.

The grouped evaluation is important because it checks performance on `senderPseudo` identifiers not seen during training.

However, the interpretation as unseen-vehicle evaluation depends on confirming the meaning and relationship of `senderPseudo` to actual vehicle identities.

# 8. Important Considerations for Member 3 – Federated Learning

Member 2 provides the preprocessing pipeline, feature definitions, and centralized ML baseline.

Member 3 is responsible for federated learning clients and FedAvg.

There is an important model compatibility consideration.

**XGBoost and standard FedAvg**

Standard FedAvg aggregates compatible model parameters, commonly from neural networks.

XGBoost is a tree-based boosting algorithm. Its trees cannot simply be averaged using standard neural-network FedAvg.

Therefore, the team must coordinate the federated model architecture.

Possible approaches include:

1. Use a compatible neural-network model for federated clients and FedAvg.
2. Investigate a federated tree-learning approach if the team intends to retain tree-based models.

The centralized XGBoost results can still serve as a performance baseline.

## Information Member 3 needs

Member 3 should receive:

1. The binary target definition.
2. The selected 11-feature schema.
3. The exact feature engineering formulas.
4. The training and evaluation split methodology.
5. The centralized baseline results.
6. A copy of the dataset or an agreed method to generate client partitions.

**Important:** The `.joblib` model files are ignored by Git. They must be shared separately if Member 3 needs to run the existing prediction interface.

# 9. Limitations and Future Improvements

The current implementation is a development-stage centralized baseline.

Potential improvements include:

- Validate the meaning of `sender` and `senderPseudo`.
- Investigate temporal features such as message frequency and time differences.
- Validate heading magnitude and its usefulness.
- Evaluate on additional sender-grouped or scenario-based splits.
- Improve malicious-class recall and reduce false negatives.
- Validate the model on SUMO-generated mobility data.
- Coordinate a compatible model architecture for federated learning.

Temporal features should be generated only after sorting records by the correct sender identity and timestamp.

# 10. Member 2 Deliverables

| Deliverable | Status |
|---|---|
| VeReMi dataset exploration | Completed |
| Development sample creation | Completed |
| Feature engineering | Completed |
| Binary dataset preparation | Completed |
| Random Forest baseline | Completed |
| XGBoost baseline | Completed |
| Feature importance analysis | Completed |
| Feature selection | Completed |
| Random split evaluation | Completed |
| Grouped split evaluation | Completed |
| Reusable prediction interface | Completed |
| Git commit and GitHub push | Completed |

**Git branch:** `feature/data-preprocessing-ml`

---

**Prepared by:** Member 2  
**Project:** VANET Federated Attack Detection  
**Purpose:** Technical documentation and handoff to the federated learning implementation team.# VANET Federated Attack Detection
## Member 2 – Data Preprocessing and Centralized Machine Learning

**Branch:** `feature/data-preprocessing-ml`  
**Dataset:** VeReMi Extension Dataset  
**Primary responsibilities:** Dataset exploration, preprocessing, feature engineering, centralized machine learning, feature selection, and model evaluation.

---

# 1. Overview

This document explains the work completed by Member 2 in the VANET Federated Attack Detection project.

The main objective is to prepare the VeReMi dataset and build centralized machine learning models that can distinguish between normal and malicious/faulty VANET messages.

The implementation consists of four major stages:

1. Dataset exploration and preprocessing.
2. Feature engineering and dataset preparation.
3. Centralized machine learning and feature selection.
4. Model evaluation and prediction.

The scripts are organized so that each task can be executed independently.

# 2. Project Folder Structure

The relevant project structure is:

```text
VANET-Federated-Attack-Detection/
│
├── centralized_ml/
│   ├── models/
│   │   ├── xgb_original.joblib
│   │   └── xgb_selected.joblib
│   │
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_analysis.py
│   └── predict.py
│
├── preprocessing/
│   ├── create_dev_sample.py
│   ├── data_analysis.py
│   ├── feature_extraction.py
│   └── prepare_dataset.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── requirements.txt
└── .gitignore
```

**Important:** The dataset and trained model files are excluded from Git through `.gitignore`. They must be made available separately when another team member needs them.

# 3. Environment Setup

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd VANET-Federated-Attack-Detection
```

### Step 2: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

### Step 3: Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
pip install -r requirements.txt
```

The implementation uses:

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Joblib

### Step 5: Add the dataset

Place the VeReMi CSV file in:

```text
data/raw/mixalldata_clean.csv
```

The dataset is not included in the Git repository.

# 4. Preprocessing Files

## 4.1 data_analysis.py

**Location:** `preprocessing/data_analysis.py`

### Purpose

This script performs initial exploration of the VeReMi dataset.

It helps understand:
- Number of rows and columns.
- Column names.
- Missing values.
- Duplicate records.
- Class distribution.
- Attack distribution.
- Unique sender information.

### Execute

```powershell
python preprocessing/data_analysis.py
```

### Dataset observations

The original dataset contains:

| Property | Value |
|---|---:|
| Rows | 3,194,808 |
| Columns | 20 |
| Unique senders | 24,663 |
| Unique senderPseudo values | 118,909 |
| Missing values | None |
| Exact duplicate rows | None |

The dataset contains normal, attack, and fault records.

## 4.2 create_dev_sample.py

**Location:** `preprocessing/create_dev_sample.py`

### Purpose

The original dataset is large. Training and experimenting directly on the entire dataset can take more time.

This script creates a smaller development dataset using stratified sampling.

Stratified sampling ensures that the sample approximately preserves the original class distribution.

### Execute

```powershell
python preprocessing/create_dev_sample.py
```

### Output

```text
data/processed/dev_sample.csv
```

Approximately 200,002 records are generated.

**Why use a development sample?**

It allows faster experimentation without repeatedly processing all 3.19 million records.

## 4.3 feature_extraction.py

**Location:** `preprocessing/feature_extraction.py`

### Purpose

This script creates additional features from the existing vehicle movement information.

Three features are generated.

**1. Speed magnitude**

```python
speed_magnitude = sqrt(spdx² + spdy²)
```

It represents the magnitude of the vehicle's velocity.

**2. Acceleration magnitude**

```python
acceleration_magnitude = sqrt(aclx² + acly²)
```

It represents the magnitude of vehicle acceleration.

**3. Heading magnitude**

```python
heading_magnitude = sqrt(hedx² + hedy²)
```

It represents the magnitude of the heading vector.

### Execute

```powershell
python preprocessing/feature_extraction.py
```

### Output

```text
data/processed/features.csv
```

Output shape:

```text
200002 rows × 23 columns
```

These engineered features provide additional movement-related information to the machine learning models.

## 4.4 prepare_dataset.py

**Location:** `preprocessing/prepare_dataset.py`

### Purpose

This script prepares the final binary classification dataset.

The original `Attack` column contains three categories:

- Normal
- Attack
- Fault

For binary classification, the labels are mapped as follows:

| Original label | Binary label |
|---|---:|
| Normal | 0 |
| Attack | 1 |
| Fault | 1 |

Therefore:

- 0 represents Normal.
- 1 represents Malicious (Attack or Fault).

The script also removes target-related columns to prevent data leakage.

The following columns are not used as model inputs:

- `Attack`
- `Attack_type`
- `class`

The `sender` and `senderPseudo` columns are also excluded from model inputs because they are identifiers.

### Execute

```powershell
python preprocessing/prepare_dataset.py
```

### Output

```text
data/processed/final_dataset.csv
```

Dataset shape:

```text
200002 rows × 21 columns
```

Class distribution:

| Class | Records | Percentage |
|---|---:|---:|
| Normal (0) | 118,977 | 59.49% |
| Malicious (1) | 81,025 | 40.51% |

# 5. Centralized Machine Learning

The centralized ML implementation contains four main scripts.

## 5.1 train.py

**Location:** `centralized_ml/train.py`

### Purpose

This script trains centralized machine learning models.

Two algorithms are supported:

1. Random Forest
2. XGBoost

It supports two dataset configurations:

- Original: 18 model input features.
- Selected: 11 model input features.

The identifier columns `sender` and `senderPseudo` are excluded.

### Available commands

**Train Random Forest using original features:**

```powershell
python centralized_ml/train.py --model rf --dataset original
```

**Train XGBoost using original features:**

```powershell
python centralized_ml/train.py --model xgb --dataset original
```

**Train XGBoost using selected features:**

```powershell
python centralized_ml/train.py --model xgb --dataset selected
```

### Model configurations

Random Forest:

- Number of estimators: 100
- Maximum depth: 15
- Class weighting: `{0: 1, 1: 2}`

XGBoost:

- Number of estimators: 200
- Maximum depth: 6
- Learning rate: 0.1
- Scale positive weight: Calculated from the training class distribution.
- Evaluation metric: Log loss.

The dataset is divided into 80% training and 20% testing using stratified splitting.

### Model output

Trained models are saved in:

```text
centralized_ml/models/
```

Examples:

```text
xgb_original.joblib
xgb_selected.joblib
```

The saved artifact contains:

- Trained model.
- Ordered list of model input features.

## 5.2 feature_analysis.py

**Location:** `centralized_ml/feature_analysis.py`

### Purpose

This script performs feature importance analysis and feature selection.

Feature importance identifies which input features are most useful to the trained XGBoost model.

Feature selection creates a smaller dataset containing the selected features.

### Available commands

**Calculate feature importance:**

```powershell
python centralized_ml/feature_analysis.py --task importance
```

**Perform feature selection:**

```powershell
python centralized_ml/feature_analysis.py --task selection
```

**Perform both operations:**

```powershell
python centralized_ml/feature_analysis.py --task both
```

### Feature importance results

The three highest-ranked features were:

| Feature | Importance |
|---|---:|
| speed_magnitude | 0.343798 |
| heading_magnitude | 0.265169 |
| acceleration_magnitude | 0.135269 |

These three features account for approximately 74.42% of the model's total split-based feature importance.

Feature importance indicates how the model uses features. It does not establish that those features independently cause an attack.

### Selected features

The following 11 features were selected:

```python
SELECTED_FEATURES = [
    "speed_magnitude",
    "heading_magnitude",
    "acceleration_magnitude",
    "posx",
    "posy",
    "hedx",
    "hedy",
    "spdy",
    "spdx",
    "aclx",
    "acly"
]
```

### Output

```text
data/processed/feature_importance.png
data/processed/selected_features.csv
```

The selected dataset contains:

```text
200002 rows × 12 columns
```

This includes 11 input features and one target column.

## 5.3 evaluate.py

**Location:** `centralized_ml/evaluate.py`

### Purpose

This script evaluates the trained model configurations using two evaluation strategies.

**1. Random split**

The dataset is divided randomly into training and testing partitions while preserving class proportions.

**2. Grouped split**

The dataset is divided using `senderPseudo` as the grouping variable.

This ensures that the same `senderPseudo` identifier does not appear in both training and testing partitions.

It provides a stricter evaluation than a random split for this grouping definition.

### Available commands

**Evaluate original features using random split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split random
```

**Evaluate selected features using random split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset selected --split random
```

**Evaluate original features using grouped split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split grouped
```

**Evaluate selected features using grouped split:**

```powershell
python centralized_ml/evaluate.py --model xgb --dataset selected --split grouped
```

### Evaluation metrics

The script reports:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- False Positive Rate (FPR)
- False Negative Rate (FNR)

Definitions:

```text
FPR = FP / (FP + TN)

FNR = FN / (FN + TP)
```

A false positive means a normal message is incorrectly classified as malicious.

A false negative means a malicious message is incorrectly classified as normal.

## 5.4 predict.py

**Location:** `centralized_ml/predict.py`

### Purpose

This script provides a reusable prediction interface.

It loads the saved selected-feature XGBoost model and accepts an input record containing the 11 selected features.

It validates the input and returns:

- Predicted class.
- Predicted label.
- Malicious-class probability.

### Execute

```powershell
python centralized_ml/predict.py
```

### Example output

```text
{
    'prediction': 1,
    'label': 'Malicious',
    'malicious_probability': 0.9790081977844238
}
```

The sample input inside the script is illustrative. Its prediction is only a functionality test, not a real-world validation result.

### Reusing the prediction interface

The predictor can also be imported by another Python module:

```python
from centralized_ml.predict import VANETPredictor

predictor = VANETPredictor()

sample = {
    "speed_magnitude": 12.5,
    "heading_magnitude": 1.0,
    "acceleration_magnitude": 0.8,
    "posx": 100.0,
    "posy": 200.0,
    "hedx": 0.5,
    "hedy": 0.5,
    "spdy": 8.0,
    "spdx": 9.0,
    "aclx": 0.3,
    "acly": 0.4
}

result = predictor.predict(sample)

print(result)
```

The input must contain the same feature definitions and calculations used during training.

# 6. Execution Order – Complete Pipeline

For a fresh execution, follow this order:

### Step 1: Explore the dataset

```powershell
python preprocessing/data_analysis.py
```

### Step 2: Create development sample

```powershell
python preprocessing/create_dev_sample.py
```

### Step 3: Extract additional features

```powershell
python preprocessing/feature_extraction.py
```

### Step 4: Prepare binary classification dataset

```powershell
python preprocessing/prepare_dataset.py
```

### Step 5: Perform feature analysis and selection

```powershell
python centralized_ml/feature_analysis.py --task both
```

### Step 6: Train centralized XGBoost model

```powershell
python centralized_ml/train.py --model xgb --dataset original
```

### Step 7: Train selected-feature XGBoost model

```powershell
python centralized_ml/train.py --model xgb --dataset selected
```

### Step 8: Evaluate both models

```powershell
python centralized_ml/evaluate.py --model xgb --dataset original --split random

python centralized_ml/evaluate.py --model xgb --dataset selected --split random

python centralized_ml/evaluate.py --model xgb --dataset original --split grouped

python centralized_ml/evaluate.py --model xgb --dataset selected --split grouped
```

### Step 9: Test prediction interface

```powershell
python centralized_ml/predict.py
```

**Note:** The model training and evaluation scripts train their own models. Running `evaluate.py` does not simply load the saved model artifacts from `train.py`.

# 7. Centralized Model Results

The following are the recorded results from the consolidated implementation.

## 7.1 Random split results

| Model | Features | Accuracy |
|---|---:|---:|
| XGBoost – Original | 18 | 81.47% |
| XGBoost – Selected | 11 | 81.59% |

The selected-feature model has a marginally higher accuracy while using fewer features.

This does not establish a statistically significant improvement.

## 7.2 Grouped split results

| Metric | Original | Selected |
|---|---:|---:|
| Accuracy | 80.68% | 80.75% |
| Malicious precision | 0.92 | 0.92 |
| Malicious recall | 0.57 | 0.57 |
| Malicious F1-score | 0.70 | 0.70 |
| False Positive Rate | 3.39% | 3.42% |
| False Negative Rate | 43.42% | 43.19% |

Both models show similar performance.

The grouped evaluation is important because it checks performance on `senderPseudo` identifiers not seen during training.

However, the interpretation as unseen-vehicle evaluation depends on confirming the meaning and relationship of `senderPseudo` to actual vehicle identities.

# 8. Important Considerations for Member 3 – Federated Learning

Member 2 provides the preprocessing pipeline, feature definitions, and centralized ML baseline.

Member 3 is responsible for federated learning clients and FedAvg.

There is an important model compatibility consideration.

**XGBoost and standard FedAvg**

Standard FedAvg aggregates compatible model parameters, commonly from neural networks.

XGBoost is a tree-based boosting algorithm. Its trees cannot simply be averaged using standard neural-network FedAvg.

Therefore, the team must coordinate the federated model architecture.

Possible approaches include:

1. Use a compatible neural-network model for federated clients and FedAvg.
2. Investigate a federated tree-learning approach if the team intends to retain tree-based models.

The centralized XGBoost results can still serve as a performance baseline.

## Information Member 3 needs

Member 3 should receive:

1. The binary target definition.
2. The selected 11-feature schema.
3. The exact feature engineering formulas.
4. The training and evaluation split methodology.
5. The centralized baseline results.
6. A copy of the dataset or an agreed method to generate client partitions.

**Important:** The `.joblib` model files are ignored by Git. They must be shared separately if Member 3 needs to run the existing prediction interface.

# 9. Limitations and Future Improvements

The current implementation is a development-stage centralized baseline.

Potential improvements include:

- Validate the meaning of `sender` and `senderPseudo`.
- Investigate temporal features such as message frequency and time differences.
- Validate heading magnitude and its usefulness.
- Evaluate on additional sender-grouped or scenario-based splits.
- Improve malicious-class recall and reduce false negatives.
- Validate the model on SUMO-generated mobility data.
- Coordinate a compatible model architecture for federated learning.

Temporal features should be generated only after sorting records by the correct sender identity and timestamp.

# 10. Member 2 Deliverables

| Deliverable | Status |
|---|---|
| VeReMi dataset exploration | Completed |
| Development sample creation | Completed |
| Feature engineering | Completed |
| Binary dataset preparation | Completed |
| Random Forest baseline | Completed |
| XGBoost baseline | Completed |
| Feature importance analysis | Completed |
| Feature selection | Completed |
| Random split evaluation | Completed |
| Grouped split evaluation | Completed |
| Reusable prediction interface | Completed |
| Git commit and GitHub push | Completed |

**Git branch:** `feature/data-preprocessing-ml`

---

**Prepared by:** Member 2  
**Project:** VANET Federated Attack Detection  
**Purpose:** Technical documentation and handoff to the federated learning implementation team.