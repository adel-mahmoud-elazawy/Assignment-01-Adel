# Titanic Survival Prediction: Traditional ML vs Ensemble Models

Exploratory data analysis, preprocessing, and a model comparison on the Titanic dataset.
The goal is to predict whether a passenger survived and to find out whether ensemble models beat traditional models.

## Project Files

| File | Description |
|------|-------------|
| `IEEE_Assignment_final.ipynb` | Full notebook: EDA, cleaning, feature engineering, outliers, scaling, and model comparison |
| `Titanic_Model_Comparison_Report.pdf` | Short written report with the main results |
| `requirements.txt` | Python packages needed to run the notebook |

## Dataset

- 891 passengers, 12 columns (7 numeric, 5 text)
- Target: `Survived` (0 = did not survive, 1 = survived). About 38% survived.
- Source: [Titanic dataset (Data Science Dojo)](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv). The notebook loads it directly from this link.

## What the Notebook Does

1. **Data overview**: shape, types, summary statistics, and class distribution
2. **Cleaning**: drop `Cabin` (687 missing), fill `Age` with the median (28), fill `Embarked` with the mode (`S`), check duplicates (none)
3. **Feature preparation**: drop `PassengerId`, `Name`, `Ticket`; encode `Sex` and `Embarked`
4. **Feature engineering**: `FamilySize` and `IsAlone`
5. **EDA**: univariate and bivariate plots, correlation heatmap
6. **Outliers**: detect `Fare` outliers with IQR, Standard Deviation, and Z-score; cap with IQR bounds into `Fare_Capped`
7. **Scaling**: standardization and normalization examples
8. **Model comparison**: 12 models, cross-validation, test evaluation, overfitting check, best model analysis

## Models Compared

| Group | Models |
|-------|--------|
| Traditional (5) | Logistic Regression, KNN, Decision Tree, Naive Bayes, SVM |
| Ensemble (7) | Bagging, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, Voting, Stacking |

**Features used (7):** `Pclass`, `Age`, `Fare_Capped`, `Sex_Encoded`, `Embarked_Encoded`, `FamilySize`, `IsAlone`

## Evaluation Procedure

- 80/20 train-test split (`random_state=42`). The test set is never used to train or choose a model.
- 5-fold stratified cross-validation on the training set.
- Metrics: accuracy, precision, recall, F1-score, ROC AUC.
- Overfitting check: training accuracy minus test accuracy.
- Models are ranked by cross-validation accuracy; the test set is used only to confirm.
- Scaling (Logistic Regression, KNN, SVM) is done inside a pipeline to avoid data leakage.

## Key Results

| Metric | SVM (best traditional) | AdaBoost (best ensemble) |
|--------|:----------------------:|:------------------------:|
| CV accuracy | 0.820 | 0.817 |
| Test accuracy | 0.816 | 0.804 |
| F1-score | 0.763 | 0.752 |
| ROC AUC | 0.866 | 0.869 |

- **Best overall model:** SVM (CV accuracy 0.820)
- **Average CV accuracy:** Traditional 0.795, Ensemble 0.801
- **Largest overfitting gap:** Decision Tree (0.212)

**Conclusion:** the best traditional and the best ensemble model perform about the same (difference of 1% or less). Ensembles are slightly better on average, but on a dataset this small the difference is within random noise.

## EDA Highlights

- Gender: about 74% of women survived vs about 19% of men.
- Class: first class had the highest survival rate.
- Family: passengers traveling alone survived less (about 30%) than those with family (about 51%).
- Port: passengers who embarked at Cherbourg (`C`) survived most (about 55%).
- Outliers: IQR flagged 116 `Fare` outliers (13%); Standard Deviation and Z-score flagged 20 (2.2%).

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Install the requirements
pip install -r requirements.txt

# 3. Open the notebook and run all cells
jupyter notebook IEEE_Assignment_final.ipynb
```

An internet connection is needed to download the dataset.

## Limitations and Next Steps

- Small dataset (891 rows, 179 in the test set), so differences of 1-2% can be random noise.
- Models use default settings (no hyperparameter tuning).
- Scaling in the EDA section is fitted on the full data for demonstration only.
- Next steps: tune hyperparameters with `GridSearchCV`, extract the passenger title from `Name`, and use repeated cross-validation for a more reliable ranking.

## Tech Stack

Python, pandas, matplotlib, scikit-learn, Jupyter
