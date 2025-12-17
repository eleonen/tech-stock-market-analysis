"""
Utility functions for data analysis, visualization, statistical testing,
time-series forecasting, and survival analysis.
"""

from typing import Tuple, Optional, Dict, Any, List

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import ttest_1samp, ttest_ind
import lightgbm as lgb
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error, ndcg_score
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored


def find_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies and counts missing values in a DataFrame,
    including zeroes, empty strings, and NaN values.

    Args:
        df: The DataFrame to analyze.

    Returns:
        A DataFrame with counts of zeroes, empty strings,
        and NaN values for each column.
    """
    zeroes = (df == 0).sum()
    empty_strings = (df.replace(r"^\s*$", "", regex=True) == "").sum()
    nas = df.isna().sum()
    combined_counts = pd.DataFrame(
        {"Zeroes": zeroes, "Empty Strings": empty_strings, "NaN": nas}
    )
    return combined_counts


def find_outliers_by_group(
    df: pd.DataFrame, group_by: str, feature: str
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Detects outliers for a feature, grouped by a categorical column, and returns them.

    Args:
        df: DataFrame containing the data.
        group_by: The column to group the data by (e.g., 'Ticker').
        feature: The numerical feature to detect outliers in.

    Returns:
        A tuple containing:
        - A DataFrame with the outlier analysis report.
        - A DataFrame with all outlier rows.
        Returns None if no outliers are found.
    """
    outlier_reports = []
    all_outliers_df = pd.DataFrame()

    df_filtered = df.dropna(subset=[feature])

    for group_name, group_df in df_filtered.groupby(group_by):
        q1 = group_df[feature].quantile(0.25)
        q3 = group_df[feature].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (group_df[feature] < lower_bound) | (group_df[feature] > upper_bound)

        if mask.sum() > 0:
            outlier_count = mask.sum()
            outlier_percentage = (outlier_count / len(group_df)) * 100
            flagged_values = f"[{group_df[feature][mask].min():.4f}, {group_df[feature][mask].max():.4f}]"

            group_outliers = group_df[mask]
            all_outliers_df = pd.concat([all_outliers_df, group_outliers])

            outlier_reports.append(
                {
                    "Group": group_name,
                    "Outliers": outlier_count,
                    "Percentage": f"{outlier_percentage:.2f}%",
                    "IQR Bounds": f"[{lower_bound:.4f}, {upper_bound:.4f}]",
                    "Flagged Values": flagged_values,
                }
            )

    if outlier_reports:
        outlier_reports_df = pd.DataFrame(outlier_reports)
        return outlier_reports_df, all_outliers_df
    else:
        print("No features with outliers detected")
        return None


def plot_boxplot_with_outlier_bounds(
    df: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    x_col: str = "Ticker",
    y_col: str = "Daily_Return",
) -> None:
    """
    Creates a boxplot and annotates it with precise outlier boundary values.

    Args:
        df: The main DataFrame containing the data to be plotted.
        outlier_summary: A DataFrame containing the outlier report.
        x_col: The name of the categorical column for the x-axis.
        y_col: The name of the numerical column for the y-axis.
    """
    plt.figure(figsize=(14, 8))
    ax = sns.boxplot(data=df, x=x_col, y=y_col, showfliers=True)

    plt.title(
        f'Distribution of {y_col.replace("_", " ").title()} with Precise Outlier Bounds'
    )
    plt.ylabel(y_col.replace("_", " ").title())
    plt.xlabel(x_col.title())

    plot_groups = [tick.get_text() for tick in ax.get_xticklabels()]
    x_offset = 0.1

    for i, group_name in enumerate(plot_groups):
        summary_row = outlier_summary[outlier_summary["Group"] == group_name]

        if not summary_row.empty:
            bounds_str = summary_row["IQR Bounds"].iloc[0]
            lower_bound_str, upper_bound_str = bounds_str.strip("[]").split(", ")
            lower_bound = float(lower_bound_str)
            upper_bound = float(upper_bound_str)

            ax.text(
                x=i + x_offset,
                y=upper_bound,
                s=f"{upper_bound:.4f}",
                ha="left",
                va="bottom",
                fontweight="bold",
                color="red",
                fontsize=9,
            )

            ax.text(
                x=i + x_offset,
                y=lower_bound,
                s=f"{lower_bound:.4f}",
                ha="left",
                va="top",
                fontweight="bold",
                color="red",
                fontsize=9,
            )

    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()


def plot_outlier_timeline(
    outliers_df: pd.DataFrame,
    x_col: str = "Date",
    y_col: str = "Daily_Return",
    hue_col: str = "Ticker",
) -> None:
    """
    Creates a scatter plot to visualize outlier events over time.

    Args:
        outliers_df: A DataFrame containing only the outlier rows to be plotted.
        x_col: The name of the column for the x-axis.
        y_col: The name of the column for the y-axis.
        hue_col: The column to use for color-coding the points.
    """
    plt.figure(figsize=(15, 7))
    sns.scatterplot(data=outliers_df, x=x_col, y=y_col, hue=hue_col, s=50, alpha=0.7)

    plt.axhline(0.05, color="gray", linestyle="--", linewidth=0.8)
    plt.axhline(-0.05, color="gray", linestyle="--", linewidth=0.8)
    plt.axhline(0.10, color="red", linestyle="--", linewidth=0.8)
    plt.axhline(-0.10, color="red", linestyle="--", linewidth=0.8)

    plt.title(f'Timeline of Outlier {y_col.replace("_", " ").title()}s')
    plt.ylabel(y_col.replace("_", " ").title())
    plt.xlabel(x_col.title())

    plt.legend(title=hue_col.title(), bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_normalized_performance(
    df: pd.DataFrame,
    date_col: str = "Date",
    price_col: str = "Close",
    group_by_col: str = "Ticker",
) -> None:
    """
    Calculates and plots the normalized performance of assets over time.

    Args:
        df: The long-form DataFrame containing the time-series data.
        date_col: The name of the column containing the dates.
        price_col: The name of the column containing the price data.
        group_by_col: The column used to group the data for each asset.
    """
    normalized_df = df.copy()
    normalized_df["Normalized_Price"] = normalized_df.groupby(group_by_col)[
        price_col
    ].transform(lambda x: (x / x.iloc[0]) * 100)

    plt.figure(figsize=(14, 8))
    sns.lineplot(data=normalized_df, x=date_col, y="Normalized_Price", hue=group_by_col)

    plt.title("Normalized Stock Performance (Initial Price = 100)")
    plt.ylabel("Normalized Price")
    plt.xlabel(date_col.title())
    plt.legend(title=group_by_col.title())
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    index_col: str = "Date",
    columns_col: str = "Ticker",
    values_col: str = "Daily_Return",
) -> None:
    """
    Creates and plots a correlation matrix heatmap from long-form data.

    Args:
        df: The long-form DataFrame containing the data.
        index_col: The column to use as the index for the pivot.
        columns_col: The column whose unique values will become the new columns.
        values_col: The column whose values will fill the new DataFrame.
    """
    pivot_df = df.pivot_table(index=index_col, columns=columns_col, values=values_col)

    correlation_matrix = pivot_df.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        mask=mask,
    )
    plt.title(f'Correlation Matrix of {values_col.replace("_", " ").title()}s')
    plt.show()


def plot_rolling_stats_price(df: pd.DataFrame, ticker: str, window: int) -> None:
    """
    Plots the price and its rolling mean and std dev for a pre-filtered DataFrame.

    Args:
        df: The pre-filtered DataFrame for a single stock with a DatetimeIndex.
        ticker: The stock ticker symbol for the plot title.
        window: The size of the rolling window in days.
    """
    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.plot(df.index, df["Close"], color="skyblue", label="Close Price")
    ax1.plot(
        df.index,
        df["Close"].rolling(window=window).mean(),
        color="red",
        label=f"{window}-Day Rolling Mean",
    )
    ax1.set_ylabel("Price (USD)")
    ax1.set_xlabel("Date")

    ax2 = ax1.twinx()
    ax2.plot(
        df.index,
        df["Close"].rolling(window=window).std(),
        color="coral",
        label=f"{window}-Day Rolling Std Dev",
    )
    ax2.set_ylabel("Standard Deviation")
    ax2.grid(False)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")

    plt.title(f"{ticker}: Close Price and Rolling Statistics")
    fig.tight_layout()
    plt.show()


def plot_rolling_stats_returns(df: pd.DataFrame, ticker: str, window: int) -> None:
    """
    Plots the daily returns and their rolling statistics for a pre-filtered DataFrame.

    Args:
        df: The pre-filtered DataFrame for a single stock with a DatetimeIndex.
        ticker: The stock ticker symbol for the plot title.
        window: The size of the rolling window in days.
    """
    plt.figure(figsize=(14, 7))

    plt.plot(
        df.index, df["Daily_Return"], label="Daily Return", color="skyblue", alpha=0.7
    )
    plt.plot(
        df.index,
        df["Daily_Return"].rolling(window=window).mean(),
        label=f"{window}-Day Rolling Mean",
        color="red",
    )
    plt.plot(
        df.index,
        df["Daily_Return"].rolling(window=window).std(),
        label=f"{window}-Day Rolling Std Dev",
        color="coral",
    )

    plt.title(f"{ticker}: Daily Returns and Rolling Statistics")
    plt.xlabel("Date")
    plt.legend()
    plt.show()


def perform_adf_test(df: pd.DataFrame, ticker_to_analyze: str) -> pd.Series:
    """
    Performs the Augmented Dickey-Fuller test on a time series and returns the results as a Series.

    Args:
        df: The DataFrame containing the time series data to test.
        ticker_to_analyze: The ticker symbol of the stock being analyzed.
    Returns:
        A pandas Series containing the ADF test results.
    """
    print(f"Stationarity Test for {ticker_to_analyze}")

    print("\nResults of Dickey-Fuller Test on Close Price:")
    adf_test_price = adfuller(df["Close"], autolag="AIC")
    adf_output_price = pd.Series(
        adf_test_price[0:4],
        index=[
            "Test Statistic",
            "p-value",
            "#Lags Used",
            "Number of Observations Used",
        ],
    )
    for key, value in adf_test_price[4].items():
        adf_output_price[f"Critical Value ({key})"] = value
    print(adf_output_price)

    if adf_output_price["p-value"] <= 0.05:
        print(
            "Conclusion: Strong evidence against the null hypothesis. The 'Close' price series is stationary."
        )
    else:
        print(
            "Conclusion: Weak evidence against the null hypothesis. The 'Close' price series is non-stationary."
        )

    print("\nResults of Dickey-Fuller Test on Daily Return:")
    adf_test_returns = adfuller(df["Daily_Return"].dropna(), autolag="AIC")
    adf_output_returns = pd.Series(
        adf_test_returns[0:4],
        index=[
            "Test Statistic",
            "p-value",
            "#Lags Used",
            "Number of Observations Used",
        ],
    )
    for key, value in adf_test_returns[4].items():
        adf_output_returns[f"Critical Value ({key})"] = value
    print(adf_output_returns)

    if adf_output_returns["p-value"] <= 0.05:
        print(
            "Conclusion: Strong evidence against the null hypothesis. The 'Daily_Return' series is stationary."
        )
    else:
        print(
            "Conclusion: Weak evidence against the null hypothesis. The 'Daily_Return' series is non-stationary."
        )


def test_positive_mean_return(
    df: pd.DataFrame,
    group_by: str = "Ticker",
    target_col: str = "Daily_Return",
    alpha: float = 0.05,
) -> None:
    """
    Performs a one-sample t-test for each group to check for positive mean returns.

    Args:
        df: The long-form DataFrame containing the data.
        group_by: The column to group the data by.
        target_col: The column containing the values to be tested.
        alpha: The significance level for the hypothesis test.
    """
    print(
        f"--- Testing if mean {target_col.replace('_', ' ')} is significantly greater than zero ---\n"
    )

    for group_name in df[group_by].unique():
        series = df[df[group_by] == group_name][target_col].dropna()
        t_statistic, p_value = ttest_1samp(series, popmean=0, alternative="greater")

        print(f"Results for {group_name}:")
        print(f"  T-statistic: {t_statistic:.4f}")
        print(f"  P-value: {p_value:.4f}")

        if p_value < alpha:
            print(
                f"  Conclusion: The p-value is less than {alpha}. Rejecting the null hypothesis."
            )
            print(
                "  There is strong statistical evidence that the mean is greater than 0.\n"
            )
        else:
            print(
                f"  Conclusion: The p-value is not less than {alpha}. Failing to reject the null hypothesis."
            )
            print(
                "  There is not enough statistical evidence that the mean is greater than 0.\n"
            )


def test_return_difference(
    df: pd.DataFrame, ticker1: str, ticker2: str, alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Performs an independent t-test to check if the mean daily returns of two stocks are different.

    Args:
        df: The combined DataFrame with 'Ticker' and 'Daily_Return' columns.
        ticker1: The symbol for the first stock (e.g., 'META').
        ticker2: The symbol for the second stock (e.g., 'GOOGL').
        alpha: The significance level for the test.

    Returns:
        A dictionary containing the test results, including the t-statistic, p-value,
        and a conclusion string.
    """
    returns1 = df[df["Ticker"] == ticker1]["Daily_Return"].dropna()
    returns2 = df[df["Ticker"] == ticker2]["Daily_Return"].dropna()

    t_statistic, p_value = ttest_ind(returns1, returns2, equal_var=False)

    if p_value < alpha:
        conclusion = (
            f"P-value ({p_value:.4f}) is less than alpha ({alpha}). Reject H₀. "
            "There is a statistically significant difference in mean daily returns."
        )
    else:
        conclusion = (
            f"P-value ({p_value:.4f}) is not less than alpha ({alpha}). Fail to reject H₀. "
            "There is no statistically significant difference in mean daily returns."
        )

    results = {
        "Comparison": f"{ticker1} vs. {ticker2}",
        "T-statistic": t_statistic,
        "P-value": p_value,
        "Conclusion": conclusion,
    }

    return results


def create_time_series_features(
    df: pd.DataFrame, lags: List[int], windows: List[int]
) -> pd.DataFrame:
    """
    Creates a rich set of time-series features for stock data.

    Args:
        df: The combined long-form DataFrame with 'Ticker' and 'Close' columns.
        lags: A list of integers for creating lagged return features.
        windows: A list of integers for creating rolling window features.

    Returns:
        A new DataFrame with the engineered features added.
    """
    df_featured = df.copy()
    df_featured = df_featured.sort_values(by=["Ticker", "Date"])

    grouped = df_featured.groupby("Ticker")
    for lag in lags:
        df_featured[f"lag_return_{lag}"] = grouped["Daily_Return"].shift(lag)

    for window in windows:
        df_featured[f"ma_close_{window}"] = grouped["Close"].transform(
            lambda x: x.rolling(window=window).mean()
        )
        df_featured[f"rolling_vol_{window}"] = grouped["Daily_Return"].transform(
            lambda x: x.rolling(window=window).std()
        )

    df_featured["day_of_week"] = df_featured["Date"].dt.dayofweek
    df_featured["month"] = df_featured["Date"].dt.month
    df_featured["year"] = df_featured["Date"].dt.year

    df_featured = df_featured.dropna().reset_index(drop=True)

    return df_featured


def split_time_series_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Splits time-series data into training and testing sets chronologically.

    Args:
        df: The DataFrame containing features and the target.
        target_column: The name of the column to be used as the target variable.
        feature_columns: A list of column names to be used as predictor features.
        test_size: The proportion of the dataset to allocate to the test set.

    Returns:
        A tuple containing (X_train, y_train, X_test, y_test).
    """
    df_split = df.copy()
    df_split = df_split.sort_values(by="Date")
    df_split["target"] = df_split.groupby("Ticker")[target_column].shift(-1)
    df_split = df_split.dropna(subset=["target"])
    y = df_split["target"]
    if "Ticker" in feature_columns:
        df_split["Ticker"] = df_split["Ticker"].astype("category")
    X = df_split[feature_columns]

    split_index = int(len(X) * (1 - test_size))

    X_train = X[:split_index]
    X_test = X[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]

    print(f"Data split chronologically:")
    print(f"  Training set size (X_train): {X_train.shape}")
    print(f"  Testing set size (X_test):  {X_test.shape}")

    return X_train, y_train, X_test, y_test


def generate_mean_forecast(X_test: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """
    Generates a Historical Mean Forecast.

    Args:
        X_test: The test feature DataFrame.
        y_train: The training target Series.

    Returns:
        A pandas Series containing the mean predictions.
    """
    historical_mean = y_train.mean()
    return pd.Series(historical_mean, index=X_test.index)


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """
    Calculates regression evaluation metrics.

    Args:
        y_true: The true target values.
        y_pred: The predicted values from the model.

    Returns:
        A dictionary containing the calculated RMSE and MAE.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    print(f"Evaluation Results:")
    print(f"  Root Mean Squared Error (RMSE): {rmse:.6f}")
    print(f"  Mean Absolute Error (MAE):     {mae:.6f}")

    results = {"RMSE": rmse, "MAE": mae}
    return results


def train_lgbm_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    eval_set: Optional[Tuple[pd.DataFrame, pd.Series]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> lgb.LGBMRegressor:
    """
    Trains a LightGBM regression model with an optional evaluation set for early stopping.

    Args:
        X_train: The training feature DataFrame.
        y_train: The training target Series.
        eval_set: An optional tuple (X_val, y_val) for the evaluation set. If provided,
                  early stopping will be used.
        params: Optional dictionary of LightGBM parameters.

    Returns:
        The trained LightGBM Regressor model object.
    """
    if params is None:
        params = {
            "objective": "regression_l1",
            "metric": "rmse",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbose": -1,
            "n_jobs": -1,
            "seed": 42,
            "boosting_type": "gbdt",
        }

    print("Training LightGBM model")
    model = lgb.LGBMRegressor(**params)

    fit_callbacks = []
    if eval_set:
        fit_callbacks.append(lgb.early_stopping(100, verbose=False))

    model.fit(
        X_train,
        y_train,
        eval_set=[eval_set] if eval_set else None,
        eval_metric="rmse",
        callbacks=fit_callbacks,
    )

    print("Model training complete.")
    return model


def evaluate_model_by_ticker(
    X_test: pd.DataFrame, y_test: pd.Series, y_pred: pd.Series
) -> pd.DataFrame:
    """
    Evaluates model performance for each individual ticker in the test set.

    Args:
        X_test: The test feature DataFrame, must contain a 'Ticker' column.
        y_test: The true target values for the test set.
        y_pred: The predicted values for the test set.

    Returns:
        A DataFrame summarizing the RMSE and MAE for each ticker.
    """
    results_df = pd.DataFrame(
        {"Ticker": X_test["Ticker"], "y_true": y_test, "y_pred": y_pred}
    )

    performance_by_ticker = results_df.groupby("Ticker", observed=False).apply(
        lambda g: pd.Series(
            {
                "RMSE": np.sqrt(mean_squared_error(g["y_true"], g["y_pred"])),
                "MAE": mean_absolute_error(g["y_true"], g["y_pred"]),
            }
        ),
        include_groups=False,
    )
    return performance_by_ticker


def plot_predictions_vs_actuals(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: pd.Series,
    ticker: str,
    n_days: int = 100,
) -> None:
    """
    Plots the model's predictions against the actual values for a specific stock.

    Args:
        X_test: The test feature DataFrame.
        y_test: The true target values for the test set.
        y_pred: The predicted values for the test set.
        ticker: The stock ticker to plot.
        n_days: The number of recent days from the test set to visualize.
    """
    plot_df = pd.DataFrame(
        {
            "Date": X_test.loc[X_test["Ticker"] == ticker, "Date"],
            "Actual": y_test[X_test["Ticker"] == ticker],
            "Predicted": y_pred[X_test["Ticker"] == ticker],
        }
    ).tail(n_days)

    plt.figure(figsize=(14, 7))
    plt.plot(plot_df["Date"], plot_df["Actual"], label="Actual Daily Return", alpha=0.8)
    plt.plot(
        plot_df["Date"],
        plot_df["Predicted"],
        label="Predicted Daily Return",
        linestyle="--",
        alpha=0.8,
    )

    plt.title(f"Prediction vs. Actual Daily Returns for {ticker} (Last {n_days} Days)")
    plt.ylabel("Daily Return")
    plt.xlabel("Date")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()


def plot_acf_pacf(series: pd.Series, lags: int = 40):
    """
    Plots the ACF and PACF for a given time series.

    Args:
        series: The time series data.
        lags: The number of lags to include in the plots.
    """
    _, axes = plt.subplots(1, 2, figsize=(16, 6))

    plot_acf(series, lags=lags, ax=axes[0])
    axes[0].set_title("Autocorrelation Function (ACF)")

    plot_pacf(series, lags=lags, ax=axes[1])
    axes[1].set_title("Partial Autocorrelation Function (PACF)")

    plt.show()


def train_and_evaluate_arima(
    train_series: pd.Series, test_series: pd.Series, order: Tuple[int, int, int]
) -> Dict[str, float]:
    """
    Trains an ARIMA model and evaluates it on a test set.

    Args:
        train_series: The time series data for training.
        test_series: The time series data for testing.
        order: A tuple (p, d, q) for the ARIMA model.

    Returns:
        A dictionary containing the RMSE and MAE of the forecast.
    """
    print(f"Training ARIMA{order} Model")
    model = ARIMA(train_series, order=order)
    fitted_model = model.fit()
    print("Model training complete.")

    start_index = len(train_series)
    end_index = start_index + len(test_series) - 1
    predictions = fitted_model.predict(start=start_index, end=end_index, dynamic=False)

    print("\n--- Evaluating ARIMA Forecast ---")
    performance = evaluate_predictions(test_series, predictions)

    return performance


def prepare_survival_data(df: pd.DataFrame, event_threshold: float) -> pd.DataFrame:
    """
    Prepares time-series data for survival analysis.

    Args:
        df: The combined long-form DataFrame with 'Ticker' and 'Daily_Return' columns.
        event_threshold: The return threshold that defines an event.

    Returns:
        A new DataFrame with 'Event' and 'Duration' columns added.
    """
    survival_df = df.copy().sort_values(by=["Ticker", "Date"])
    survival_df["Event"] = (survival_df["Daily_Return"] >= event_threshold).astype(int)
    survival_df["counter"] = 1
    event_group_id = (survival_df.groupby("Ticker")["Event"].shift(1) == 1).cumsum()
    survival_df["Duration"] = survival_df.groupby(["Ticker", event_group_id])[
        "counter"
    ].cumsum()
    survival_df = survival_df.drop(columns="counter")

    return survival_df


def plot_kaplan_meier_curves(df: pd.DataFrame, group_by: str) -> None:
    """
    Plots Kaplan-Meier survival curves for different groups in the data.

    Args:
        df: The survival DataFrame containing 'Duration', 'Event', and the grouping column.
        group_by: The column to group by for plotting separate curves.
    """
    plt.figure(figsize=(12, 7))
    ax = plt.subplot(111)

    for name, grouped_df in df.groupby(group_by):
        kmf = KaplanMeierFitter()
        kmf.fit(grouped_df["Duration"], event_observed=grouped_df["Event"], label=name)
        kmf.plot_survival_function(ax=ax)

    plt.title("Kaplan-Meier Survival Curve by Stock")
    plt.xlabel("Days Since Last +5% Gain (Duration)")
    plt.ylabel("Survival Probability (No +5% Gain)")
    plt.grid(True)
    plt.show()


def train_and_evaluate_coxph(
    train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[CoxPHFitter, float, StandardScaler]:
    """
    Trains a CoxPH model on the training set and evaluates it on the test set.

    Args:
        train_df: The training DataFrame with survival data and features.
        test_df: The testing DataFrame with survival data and features.
        feature_cols: A list of column names to use as predictor variables.

    Returns:
        A tuple containing:
        - cph: The trained Cox Proportional Hazards model object.
        - overall_c_index: The Concordance Index calculated on the test set.
        - scaler: The scaler object fitted on the training data.
    """
    print("Training and evaluating Cox Proportional Hazards model")

    train_df_processed = pd.get_dummies(train_df, columns=["Ticker"], drop_first=True)
    feature_cols_dummies = [
        c for c in train_df_processed.columns if c in feature_cols or "Ticker_" in c
    ]

    continuous_features_to_scale = [
        col
        for col in feature_cols
        if col not in ["day_of_week", "month", "year", "Ticker"]
    ]
    scaler = StandardScaler()
    train_df_processed[continuous_features_to_scale] = scaler.fit_transform(
        train_df_processed[continuous_features_to_scale]
    )

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(
        train_df_processed[["Duration", "Event"] + feature_cols_dummies],
        "Duration",
        "Event",
    )
    print("CoxPH model trained.")

    test_df_processed = pd.get_dummies(test_df, columns=["Ticker"], drop_first=True)
    test_df_processed = test_df_processed.reindex(
        columns=train_df_processed.columns, fill_value=0
    )
    test_df_processed[continuous_features_to_scale] = scaler.transform(
        test_df_processed[continuous_features_to_scale]
    )

    print("Evaluating CoxPH on the test set")
    overall_c_index = cph.score(test_df_processed, scoring_method="concordance_index")
    print(f"  Overall C-Index on Test Set: {overall_c_index:.4f}")

    return cph, overall_c_index, scaler


def evaluate_cox_model_by_group(
    cph_model: CoxPHFitter,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
    group_by: str = "Ticker",
) -> pd.DataFrame:
    """
    Calculates the Concordance Index for a trained Cox model on subsets of the test set.

     Args:
        cph_model: The fitted CoxPHFitter object.
        test_df: The DataFrame for the test set, containing features and survival outcomes.
        feature_cols: The original list of feature names before dummy encoding.
        scaler: The StandardScaler object that was fitted on the training data.
        group_by: The column to group by for separate evaluation.

    Returns:
        A DataFrame summarizing the C-Index for each group in the test set.
    """
    X_test = test_df[feature_cols]
    Y_group = test_df[["Event", "Duration", group_by]]
    X_test_processed = pd.get_dummies(X_test, columns=[group_by], drop_first=True)

    train_feature_names = cph_model.params_.index
    X_test_processed = X_test_processed.reindex(
        columns=train_feature_names, fill_value=0
    )

    continuous_features_to_scale = [
        col
        for col in feature_cols
        if col not in ["day_of_week", "month", "year", "Ticker"]
    ]

    X_test_processed[continuous_features_to_scale] = scaler.transform(
        X_test_processed[continuous_features_to_scale]
    )

    partial_hazards = cph_model.predict_partial_hazard(X_test_processed)
    eval_df = Y_group.copy()
    eval_df["partial_hazard"] = partial_hazards.values

    performance_data = []
    for name, group_df in eval_df.groupby(group_by):
        if group_df["Event"].sum() == 0:
            c_index = np.nan
        else:
            c_index = concordance_index(
                group_df["Duration"], group_df["partial_hazard"], group_df["Event"]
            )
        performance_data.append({"Ticker": name, "C-Index (Test Set)": c_index})

    return pd.DataFrame(performance_data).set_index("Ticker")


def train_and_evaluate_rsf(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
) -> Tuple[float, pd.DataFrame]:
    """
    Trains an RSF model and evaluates its C-index overall and on a per-stock basis.

    Args:
        train_df: The training DataFrame with survival data and features.
        test_df: The testing DataFrame with survival data and features.
        feature_cols: The original list of feature names before dummy encoding.
        scaler: The StandardScaler object that was fitted on the training data.

    Returns:
        A tuple containing:
        - overall_c_index: The overall C-Index calculated on the entire test set.
        - per_stock_performance: A DataFrame with the C-Index for each stock.
    """
    y_train = np.array(
        list(zip(train_df["Event"], train_df["Duration"])),
        dtype=[("Event", "?"), ("Duration", "f8")],
    )
    y_test = np.array(
        list(zip(test_df["Event"], test_df["Duration"])),
        dtype=[("Event", "?"), ("Duration", "f8")],
    )

    X_train_processed = pd.get_dummies(
        train_df[feature_cols], columns=["Ticker"], drop_first=True
    )
    X_test_processed = pd.get_dummies(
        test_df[feature_cols], columns=["Ticker"], drop_first=True
    )
    X_test_processed = X_test_processed.reindex(
        columns=X_train_processed.columns, fill_value=0
    )

    continuous_features = [
        col
        for col in feature_cols
        if col not in ["day_of_week", "month", "year", "Ticker"]
    ]
    X_train_processed[continuous_features] = scaler.transform(
        X_train_processed[continuous_features]
    )
    X_test_processed[continuous_features] = scaler.transform(
        X_test_processed[continuous_features]
    )

    rsf = RandomSurvivalForest(
        n_estimators=100, min_samples_leaf=15, random_state=42, n_jobs=-1
    )
    print("Training RSF model")
    rsf.fit(X_train_processed, y_train)
    print("RSF model trained.")

    print("Evaluating RSF on the test set")
    risk_scores = rsf.predict(X_test_processed)
    event_indicators = y_test["Event"]
    event_times = y_test["Duration"]
    overall_c_index, _, _, _, _ = concordance_index_censored(
        event_indicators, event_times, risk_scores
    )
    print(f"  Overall C-Index on Test Set: {overall_c_index:.4f}")

    eval_df = test_df[["Ticker", "Event", "Duration"]].copy()
    eval_df["risk_score"] = risk_scores

    performance_data = []
    for name, group_df in eval_df.groupby("Ticker"):
        if group_df["Event"].sum() > 0:
            c_index, _, _, _, _ = concordance_index_censored(
                group_df["Event"].astype(bool),
                group_df["Duration"],
                group_df["risk_score"],
            )
            performance_data.append({"Ticker": name, "C-Index (RSF)": c_index})
        else:
            performance_data.append({"Ticker": name, "C-Index (RSF)": np.nan})

    per_stock_performance = pd.DataFrame(performance_data).set_index("Ticker")

    return overall_c_index, per_stock_performance


def prepare_ranking_data(df: pd.DataFrame, forward_window: int = 5) -> pd.DataFrame:
    """
    Prepares data for a learning-to-rank task.

    Args:
        df: The featured DataFrame.
        forward_window: The number of future days to average for the target.

    Returns:
        A DataFrame ready for ranking, with 'query_id' and 'target_rank' columns.
    """
    rank_df = df.copy().sort_values(by=["Ticker", "Date"])
    rank_df["target_rank"] = rank_df.groupby("Ticker")["Daily_Return"].transform(
        lambda x: x.rolling(window=forward_window).mean().shift(-forward_window)
    )

    rank_df["query_id"] = rank_df["Date"].rank(method="dense").astype(int)
    rank_df = rank_df.dropna(subset=["target_rank"])

    return rank_df


def train_and_evaluate_lgbm_ranker(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_rank_grade",
) -> lgb.LGBMRanker:
    """
    Trains and evaluates a LightGBM Ranker model on pre-split data.

    Args:
        train_df: The training DataFrame prepared for ranking.
        test_df: The testing DataFrame prepared for ranking.
        feature_cols: A list of column names to use as features.
        target_col: The name of the column containing the integer relevance grades.

    Returns:
        The trained LightGBM Ranker model object.
    """
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    group_train = train_df.groupby("query_id").size().to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    group_test = test_df.groupby("query_id").size().to_numpy()

    print("Training LightGBM Ranker")
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=1000,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
    )
    ranker.fit(
        X_train,
        y_train,
        group=group_train,
        eval_set=[(X_test, y_test)],
        eval_group=[group_test],
        eval_at=[3],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    print("Ranker training complete.")

    print("\nEvaluating Ranker on Test Set")
    predictions = ranker.predict(X_test)

    test_results = test_df[["query_id", target_col]].copy()
    test_results["predictions"] = predictions

    y_true_grouped = test_results.groupby("query_id")[target_col].apply(list)
    y_pred_grouped = test_results.groupby("query_id")["predictions"].apply(list)

    ndcg_at_3 = ndcg_score(y_true_grouped.tolist(), y_pred_grouped.tolist(), k=3)
    print(f"NDCG@3 Score on Test Set: {ndcg_at_3:.4f}")

    return ranker
