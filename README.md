# House Price Prediction

Predicting house prices from property features, and checking whether more complex models beat plain linear regression on a small dataset.

**Result:** Linear Regression had the lowest test error of the models compared, with a test R² of 0.653. Ridge was almost identical.

![Test R² by model](results.svg)

## Data

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) from Kaggle: 545 houses and 12 features, such as area, bathrooms, air conditioning and furnishing status. The script downloads it with `kagglehub`.

## Method

- Explored the target distribution and each feature's correlation with price
- Checked multicollinearity with variance inflation factors (VIF) and fitted an OLS model for statistical analysis
- Put imputation and one-hot encoding inside a scikit-learn pipeline, so test data never leaks into training
- Compared models on an 80/20 train-test split, with 5-fold cross-validation on the training data
- Tuned Ridge, Random Forest and Gradient Boosting with randomized search

## Results

| Model | Test R² | Test RMSE | Mean CV R² |
|---|---|---|---|
| Linear Regression | 0.653 | 1,324,507 | 0.649 |
| Ridge | 0.653 | 1,324,652 | 0.649 |
| Gradient Boosting | 0.649 | 1,332,599 | 0.574 |
| Random Forest | 0.618 | 1,389,996 | 0.601 |
| Lasso | 0.607 | 1,409,022 | 0.630 |
| Mean baseline | -0.018 | 2,268,298 | -0.019 |

RMSE is in the dataset's price units. Tuning did not beat Linear Regression on the test set.

## Limitations

The dataset is small and the test set has only 109 houses, so small differences between models are not meaningful. About a third of the variation in price is left unexplained.

## Run it

```bash
pip install -r requirements.txt
python house_project.py
```

Close each plot window to let the script continue.

## Author

Muhammad Kamran, M.S. Mathematics (Applied Mathematics) student at California State University, Northridge
