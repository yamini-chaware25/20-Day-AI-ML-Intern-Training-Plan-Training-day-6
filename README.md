# Day 6: Preprocessing and Feature Engineering

## Objective
Build preprocessing steps and prepare data for machine learning without data leakage.

## Dataset
- Dataset: Student Dataset
- Features: Age, Marks, City
- Target: Result (Pass/Fail)

## Concepts Covered
1. Missing Value Imputation
2. Feature Scaling
3. Categorical Encoding
4. ColumnTransformer
5. Machine Learning Pipeline
6. Data Leakage Prevention

## Project Structure

```text
training day-6/
│
├── preprocessing.py
├── metrics.json
├── README.md
└── .gitignore
```

## Libraries Used
- Python
- Pandas
- Scikit-learn

## Preprocessing Techniques

- SimpleImputer: Handles missing values.
- StandardScaler: Scales numerical features.
- OneHotEncoder: Converts categorical values into numerical values.
- ColumnTransformer: Applies different preprocessing steps to different columns.
- Pipeline: Combines preprocessing and model training.

## How to Run

1. Install required libraries:

```bash
pip install pandas scikit-learn
```

2. Run the Python script:

```bash
python preprocessing.py
```

## Model Evaluation

- Trained a baseline Logistic Regression model using numerical features.
- Built a preprocessing pipeline using numerical and categorical features.
- Compared both models using accuracy.
- Saved evaluation metrics in `metrics.json`.

## Data Leakage Prevention

The dataset was split into training and testing sets before preprocessing. The preprocessing steps were fitted only on the training data using Pipeline.

## Conclusion

Successfully implemented a reusable preprocessing pipeline using SimpleImputer, StandardScaler, OneHotEncoder, ColumnTransformer, and Logistic Regression. Compared the baseline model with the pipeline-based model.
