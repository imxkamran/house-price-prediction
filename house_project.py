import kagglehub
from kagglehub import KaggleDatasetAdapter

import statsmodels.api as sm
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
    KFold,
    RandomizedSearchCV
)

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from statsmodels.stats.outliers_influence import variance_inflation_factor


import matplotlib.pyplot as plt



def main():
    X, y = data_cleaning()
    investigate_target_variable(y)

    # OLS is retained as a statistical analysis model. It uses a separately
    # encoded copy of the data and is not used for final predictive evaluation.
    X_ols = pd.get_dummies(X, drop_first=True, dtype=int)
    X_ols = X_ols.fillna(X_ols.mean())
    X_sm = sm.add_constant(X_ols)
    ols_model = sm.OLS(y, X_sm).fit()

    print(ols_model.summary())

    print("\nCleaned DataFrame:")
    print(X.head())

    print("\nTarget variable:")
    print(y.head())

    results = model_building(X, y)

    print("\nFinal Model Comparison:")

    for model_name, scores in results.items():
        print(f"\n{model_name}")

        for metric, value in scores.items():
            print(f"{metric}: {value}")

    tuned_results = tune_models(X, y)

    print("\nTuned Model Comparison:")
    for model_name, scores in tuned_results.items():
        print(f"\n{model_name}")
        for metric, value in scores.items():
            print(f"{metric}: {value}")

    model_graph(results)
    print("Price skewness:", y.skew())


def data_cleaning():
    # Import dataset
    file_path = "Housing.csv"

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "yasserh/housing-prices-dataset",
        file_path
    )

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Separate features and target
    X = df.drop("price", axis=1)
    y = df["price"]

    # These diagnostics use an analysis-only encoded copy. The predictive
    # models perform encoding and imputation inside their own pipelines.
    X_analysis = X.replace({"yes": 1, "no": 0})
    X_analysis["furnishingstatus"] = X_analysis["furnishingstatus"].map({
        "unfurnished": 0,
        "semi-furnished": 1,
        "furnished": 2
    })
    X_analysis = pd.get_dummies(X_analysis, drop_first=True, dtype=int)
    X_analysis = X_analysis.fillna(X_analysis.mean())

    # Correlation with price
    correlation = pd.concat([X_analysis, y], axis=1).corr()["price"].sort_values(ascending=False)

    print("\nCorrelation with price:")
    print(correlation)

    # VIF calculation
    X_vif = sm.add_constant(X_analysis)

    vif = pd.DataFrame()
    vif["Feature"] = X_vif.columns
    vif["VIF"] = [
        variance_inflation_factor(
            X_vif.values,
            i
        )
        for i in range(X_vif.shape[1])
    ]

    print("\nVIF:")
    print(vif)

    return X, y


def model_building(X, y):
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # K-Fold cross-validation
    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Identify columns by their data type. These lists are used to construct
    # one preprocessing pipeline shared by all predictive models.
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features)
        ]
    )

    # Models, including simple baselines and regularized linear models.
    models = {
        "Mean Baseline": DummyRegressor(strategy="mean"),

        "Median Baseline": DummyRegressor(strategy="median"),

        "Linear Regression": LinearRegression(),

        "Ridge": Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("model", Ridge(alpha=1.0))
        ]),

        "Lasso": Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("model", Lasso(alpha=100000, max_iter=10000))
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,
            random_state=42
        )
    }

    results = {}

    for name, estimator in models.items():

        # Preprocessing is fitted using training data only. This prevents
        # information from the test set entering the model.
        model = Pipeline([
            ("preprocessing", preprocessor),
            ("estimator", estimator)
        ])

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)
        prediction_graph(model, X_train, y_train, X_test, y_test, name)

        # Test-set metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Cross-validation on training data
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=kfold,
            scoring="r2"
        )

        # Store results
        results[name] = {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "CV R2 Scores": cv_scores,
            "Average CV R2": np.mean(cv_scores),
            "CV Standard Deviation": np.std(cv_scores)
        }

        # Display results
        print(f"\n{name}")
        print(f"Test MSE: {mse}")
        print(f"Test RMSE: {rmse}")
        print(f"Test MAE: {mae}")
        print(f"Test R2: {r2}")
        print(f"CV R2 Scores: {cv_scores}")
        print(f"Average CV R2: {np.mean(cv_scores)}")
        print(f"CV Standard Deviation: {np.std(cv_scores)}")

    return results


def tune_models(X, y):
    """Search for better hyperparameters using training data only."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features)
        ]
    )

    search_spaces = {
        "Ridge": (
            Ridge(),
            {"estimator__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "estimator__n_estimators": [200, 400, 600],
                "estimator__max_depth": [None, 5, 10, 20],
                "estimator__min_samples_leaf": [1, 2, 4],
                "estimator__max_features": [1.0, "sqrt", 0.7]
            }
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "estimator__n_estimators": [100, 200, 400],
                "estimator__learning_rate": [0.01, 0.05, 0.1],
                "estimator__max_depth": [1, 2, 3],
                "estimator__min_samples_leaf": [1, 3, 5],
                "estimator__subsample": [0.8, 1.0]
            }
        )
    }

    results = {}

    for name, (estimator, parameter_space) in search_spaces.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("estimator", estimator)
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_space,
            n_iter=10,
            scoring="neg_root_mean_squared_error",
            cv=kfold,
            random_state=42,
            n_jobs=-1
        )

        search.fit(X_train, y_train)
        y_pred = search.predict(X_test)

        results[name] = {
            "Best Parameters": search.best_params_,
            "Best CV RMSE": -search.best_score_,
            "Test RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "Test MAE": mean_absolute_error(y_test, y_pred),
            "Test R2": r2_score(y_test, y_pred)
        }

    return results


def investigate_target_variable(y):
    print("\nTarget Variable Summary:")
    print(y.describe())

    print("\nSkewness:")
    print(y.skew())

    print("\nMissing Values:")
    print(y.isna().sum())

    # Histogram
    plt.figure(figsize=(8, 5))
    plt.hist(y, bins=30, edgecolor="black")
    plt.title("Distribution of House Prices")
    plt.xlabel("House Price")
    plt.ylabel("Number of Houses")
    plt.show()

    # Box plot for outliers
    plt.figure(figsize=(8, 3))
    plt.boxplot(y, vert=False)
    plt.title("Box Plot of House Prices")
    plt.xlabel("House Price")
    plt.show()

def model_graph(results):
    """Visualize model performance metrics."""
    metrics = ["MSE", "RMSE", "MAE", "R2"]
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        plt.title(f"Model Comparison: {metric}")
        plt.bar(results.keys(), [results[model][metric] for model in results])
        plt.ylabel(metric)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


def prediction_graph(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    model_name
):
    # Predictions for training and testing data
    train_prediction = model.predict(X_train)
    test_prediction = model.predict(X_test)

    # Sort values only for a clean line graph
    train_order = np.argsort(y_train.to_numpy())
    test_order = np.argsort(y_test.to_numpy())

    actual_train = y_train.to_numpy()[train_order]
    predicted_train = train_prediction[train_order]

    actual_test = y_test.to_numpy()[test_order]
    predicted_test = test_prediction[test_order]

    # Create two graphs
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Training data graph
    axes[0].plot(
        actual_train,
        label="Actual Training Prices",
        color="blue"
    )

    axes[0].plot(
        predicted_train,
        label="Predicted Training Prices",
        color="red",
        linestyle="--"
    )

    axes[0].set_title(f"{model_name} - Training Data")
    axes[0].set_xlabel("Houses sorted by actual price")
    axes[0].set_ylabel("House Price")
    axes[0].legend()
    axes[0].grid(True)

    # Testing data graph
    axes[1].plot(
        actual_test,
        label="Actual Test Prices",
        color="green"
    )

    axes[1].plot(
        predicted_test,
        label="Predicted Test Prices",
        color="orange",
        linestyle="--"
    )

    axes[1].set_title(f"{model_name} - Test Data")
    axes[1].set_xlabel("Houses sorted by actual price")
    axes[1].set_ylabel("House Price")
    axes[1].legend()
    axes[1].grid(True)

    plt.suptitle(
        f"Actual vs Predicted House Prices: {model_name}",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
