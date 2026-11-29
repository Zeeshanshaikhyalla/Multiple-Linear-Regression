# Predicting California Housing Values with Multiple Linear Regression

How well can income, housing characteristics, and location explain differences in home values across California census block groups? I trained a multiple linear regression model on eight predictors. Across **6,812 held-out block groups**, it explained **60.5% of the variation** in median home value, with an average absolute error of **$53,282**.

[Explore the analysis and plots in the notebook](Multiple%20Linear%20Regression.ipynb)

## Data and method

The California Housing dataset contains 20,640 block groups from the 1990 census. Each row describes one block group. The target, `MedHouseVal` (called `Price` in the notebook), is its median home value in units of $100,000.

| Predictor group | Features |
| --- | --- |
| Income | Median income (`MedInc`) |
| Housing | Median house age (`HouseAge`), average rooms and bedrooms per household (`AveRooms`, `AveBedrms`) |
| Population and occupancy | Block group population (`Population`), average household size (`AveOccup`) |
| Location | Latitude and longitude |

I checked for missing values and explored pairwise relationships with scatter plots and a correlation heatmap. I used a random split of 13,828 training rows and 6,812 test rows (`random_state=12`). I fitted `StandardScaler` on the training features, applied the same transformation to the test features, and trained scikit-learn’s `LinearRegression`.

## Test results

| Metric | Held-out result |
| --- | ---: |
| Mean absolute error (MAE) | $53,282 |
| Root mean squared error (RMSE) | $72,866 |
| Mean squared error (in squared target units) | 0.5310 |
| R² | 0.6048 |
| Adjusted R² | 0.6043 |

## Interpreting the model

With the other seven inputs held constant, a one-standard-deviation increase in median income corresponds to an **$81,605 increase** in predicted median home value. This coefficient describes an association in the historical data.

The notebook compares predicted and observed values, then plots residuals against predictions to show where the model overestimates or underestimates. The test split measures performance on randomly held-out block groups from the same census. Predicting values in a new region or a later housing market would require a separate evaluation.

## Run locally

From the folder containing the notebook, run the following commands.

```bash
python -m pip install notebook pandas numpy matplotlib seaborn scikit-learn
python -m notebook "Multiple Linear Regression.ipynb"
```

Run the cells in order. The first run downloads the dataset through `fetch_california_housing()`. The final cells save the fitted regressor as `lr.pkl`, reload it, and predict on the standardized test features. To predict on new raw inputs, apply the original fitted scaler first. The pickle contains only the regressor.
