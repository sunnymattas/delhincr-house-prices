# Delhi NCR House Price Prediction
This project predicts house prices in the Delhi NCR region. It trains and compares several regression models on one housing dataset and reports how accurate each one is on unseen data.
## What It Does
1. **Loads the housing data** and fills in missing values for amenities such as balconies, parking, bathrooms and lifts.
2. **Converts text fields** (such as furnishing status and type of building) into numbers so the models can use them.
3. **Splits the data** into a training set (about 90%) and a test set (about 10%).
4. **Trains multiple models** on the training set, from simple linear regression to tree-based ensembles.
5. **Scores each model** on the test set and prints the results side by side.
## Models Compared
- **Linear regression**, trained with plain gradient descent (a custom implementation)
- **Linear regression**, trained with stochastic gradient descent
- **Linear regression**, using the standard scikit-learn implementation
- **Decision tree**, in three variants: plain, k-fold cross-validated, and grid-search tuned
- **Random forest**
- **Gradient boosting**
- **XGBoost**
Linear models are run on several feature sets, from two features up to all features including categorical ones.
## Metrics
- **MAE** (Mean Absolute Error): average size of a prediction error, in price units. Lower is better.
- **MSE** (Mean Squared Error): average squared error, which penalises large misses more. Lower is better.
- **RMSE** (Root Mean Squared Error): square root of MSE, in price units. Lower is better.
- **R2 score**: share of price variation the model explains. Closer to 1 is better.

### Comparison
- **XGBoost is the best model** in this run. It has the highest R2 (0.9386), the lowest MAE (about 1.17M) and the lowest RMSE (about 2.17M).
- **Random forest** is close behind. Its MAE (about 1.18M) is nearly as low as XGBoost's, and its R2 is 0.9276.
- **Gradient boosting** has a lower RMSE than random forest but a higher MAE. It handles some large errors better, while random forest is more consistent on typical houses.
- **Decision trees** reach R2 of 0.9083, clearly better than linear models but behind the ensembles. All three decision tree variants returned identical scores.
- **Linear models** perform worst, with R2 between 0.71 and 0.75. Their errors are roughly double those of the tree-based models, so house prices are not well described by a straight line.
- **Adding features helps linear models.** Going from 2 features to 8 numeric features raised R2 from 0.71 to 0.75. Adding categorical features gave only a small further gain.
- **The three linear regression implementations agree.** The custom gradient descent, stochastic gradient descent and scikit-learn versions all land at about R2 0.746, as expected for the same underlying model.
**Overall:** tree-based ensemble methods, especially XGBoost, are the most accurate choice for this dataset. Linear models are a useful simple baseline but are noticeably less accurate.
## Installation
1. Clone the repository and move into the project folder.
2. (Optional) Create and activate a virtual environment.
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
## How to Run
Run the main script to train all models and print the comparison results:
```bash
python predict_jouse_price-delhi-ncr.py
```
The script reads the dataset from the `data` folder and needs no other input.
## Dependencies
Listed in `requirements.txt`. The main libraries are pandas, scikit-learn, XGBoost, NumPy and Matplotlib.
