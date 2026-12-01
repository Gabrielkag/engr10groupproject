"""
stats_analysis.py
-----------------
Statistics, filtering, group comparisons, correlations and trends.
These functions only do calculations - the charts live in visuals.py.
"""

import numpy as np
import pandas as pd

from config import NUMERIC_COLUMNS, MOVING_AVERAGE_WINDOW, UNUSUAL_Z_SCORE


def order_ids(df):
    """
    Work out which order (shopping trip) each row belongs to.

    In the generator, one trip can contain several items. Every item gets
    an id like "TXN000001-2": the part before the dash is the trip number,
    the part after is the item number. So the text before "-" is the order.

    Parameters:
        df (pandas.DataFrame): data with a transaction_id column.

    Returns:
        pandas.Series: the order id for each row.
    """
    return df["transaction_id"].str.split("-").str[0]


def filter_data(df, start_date, end_date, selections):
    """
    Keep only the rows that match the dashboard's filters.

    Parameters:
        df (pandas.DataFrame): the full dataset.
        start_date, end_date (date): first and last day to keep.
        selections (dict): column name -> list of allowed values,
                           e.g. {"category": ["Books", "Toys"]}.
                           An empty list means "no filter on this column".

    Returns:
        pandas.DataFrame: the filtered rows.
    """
    dates = df["transaction_date"]
    keep = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))

    # REQUIREMENT: for loop (over a dictionary)
    for column, allowed_values in selections.items():
        if len(allowed_values) > 0:
            keep = keep & df[column].isin(allowed_values)

    return df[keep]


def calculate_kpis(df):
    """
    Headline numbers for the dashboard tiles.

    Parameters:
        df (pandas.DataFrame): the (possibly filtered) data.

    Returns:
        dict: total_revenue, transactions, customers, orders,
              avg_satisfaction, return_rate (as a fraction 0-1).
    """
    # REQUIREMENT: dictionary
    kpis = {
        "total_revenue": float(df["total_price"].sum()),
        "transactions": len(df),
        "customers": df["customer_id"].nunique(),
        "orders": order_ids(df).nunique(),
        "avg_satisfaction": float(df["customer_satisfaction"].mean()),
        "return_rate": float(df["was_returned"].mean()),
    }
    return kpis


def summary_stats(df, columns=NUMERIC_COLUMNS):
    """
    Mean, median, standard deviation, min and max for numeric columns,
    calculated with NumPy.

    Parameters:
        df (pandas.DataFrame): the data.
        columns (list): numeric column names to summarise.

    Returns:
        pandas.DataFrame: one row per column, one column per statistic.
    """
    # REQUIREMENT: statistical metrics
    rows = []
    for column in columns:
        # REQUIREMENT: NumPy arrays
        values = df[column].to_numpy(dtype=float)
        rows.append({
            "column": column,
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values),
        })
    return pd.DataFrame(rows).set_index("column")


def compare_groups(df, group_column, order=None):
    """
    Comparative analysis: key averages for each group of a column
    (e.g. each membership level).

    Parameters:
        df (pandas.DataFrame): the data.
        group_column (str): the column to group by, e.g. "membership_level".
        order (list or None): the order to list the groups in.

    Returns:
        pandas.DataFrame: one row per group with transactions, revenue,
        average unit price, items per order, satisfaction and return rate.
    """
    # REQUIREMENT: comparative analysis
    work = df.copy()
    work["order_id"] = order_ids(work)
    grouped = work.groupby(group_column)

    table = pd.DataFrame({
        "transactions": grouped.size(),
        "revenue": grouped["total_price"].sum(),
        "avg_unit_price": grouped["unit_price"].mean(),
        # items per order = number of item rows / number of distinct orders
        "items_per_order": grouped.size() / grouped["order_id"].nunique(),
        "avg_satisfaction": grouped["customer_satisfaction"].mean(),
        "return_rate_%": grouped["was_returned"].mean() * 100,
    })

    if order is not None:
        # only keep groups that are still present after filtering
        present = [group for group in order if group in table.index]
        table = table.loc[present]
    return table.round(2)


def correlation_matrix(df, columns=NUMERIC_COLUMNS):
    """
    Pearson correlation between every pair of numeric columns.

    was_returned (True/False) is turned into 1/0 so we can see how it
    relates to satisfaction and price.

    Parameters:
        df (pandas.DataFrame): the data.
        columns (list): numeric columns to include.

    Returns:
        pandas.DataFrame: square table of correlations from -1 to 1.
    """
    # REQUIREMENT: patterns & correlations
    work = df[columns].copy()
    work["was_returned"] = df["was_returned"].astype(int)
    return work.corr()


def percent_crosstab(df, row_column, col_column, row_order=None):
    """
    For each group in row_column, what percent fall into each value of
    col_column? (e.g. % of each age group using each payment method)

    Parameters:
        df (pandas.DataFrame): the data.
        row_column (str): the grouping column (rows of the table).
        col_column (str): the column whose shares we want (columns).
        row_order (list or None): order of the rows.

    Returns:
        pandas.DataFrame: percentages; each row adds up to 100.
    """
    table = pd.crosstab(df[row_column], df[col_column], normalize="index") * 100
    if row_order is not None:
        present = [row for row in row_order if row in table.index]
        table = table.loc[present]
    return table


def monthly_trend(df, metric="revenue", drop_partial_last_month=True):
    """
    Calculate one number per month for the trend chart.

    Parameters:
        df (pandas.DataFrame): the data.
        metric (str): "revenue", "transactions" or "avg_price".
        drop_partial_last_month (bool): the data stops on 10 Nov 2026, so
            that month only has 10 days and would look like a fake crash.
            If True we leave it out.

    Returns:
        tuple: (list of month labels like "2025-01", list of values).
    """
    months = df["transaction_date"].dt.to_period("M")
    grouped = df.groupby(months)

    # REQUIREMENT: if/elif/else
    if metric == "revenue":
        series = grouped["total_price"].sum()
    elif metric == "transactions":
        series = grouped.size()
    elif metric == "avg_price":
        series = grouped["unit_price"].mean()
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if drop_partial_last_month and len(series) > 1:
        last_day_in_data = df["transaction_date"].max()
        if not last_day_in_data.is_month_end:
            series = series.iloc[:-1]

    # REQUIREMENT: lists for storing time-series data
    month_labels = [str(month) for month in series.index]
    values = [float(value) for value in series.values]
    return month_labels, values


def moving_average(values, window=MOVING_AVERAGE_WINDOW):
    """
    Smooth a time series with a simple moving average using np.convolve.

    np.convolve slides a window of equal weights (1/window each) along the
    data, so each output point is the average of `window` neighbouring
    months. This is the basic "signal processing" idea of a low-pass
    filter: it removes month-to-month noise so the overall trend shows.

    Parameters:
        values (list): the monthly numbers.
        window (int): how many months to average together.

    Returns:
        numpy.ndarray: same length as values; the first window-1 entries
        are NaN because there aren't enough earlier months to average.
    """
    # REQUIREMENT: NumPy arrays / signal processing
    data = np.array(values, dtype=float)
    if len(data) < window:
        return np.full(len(data), np.nan)

    weights = np.ones(window) / window
    smoothed = np.convolve(data, weights, mode="valid")
    padding = np.full(window - 1, np.nan)
    return np.concatenate([padding, smoothed])


def z_scores(values):
    """
    How many standard deviations each value is from the average.

    Parameters:
        values (list or array): numbers.

    Returns:
        numpy.ndarray: one z-score per value (0 if all values are equal).
    """
    data = np.array(values, dtype=float)
    std = np.std(data)
    if std == 0:
        return np.zeros(len(data))
    return (data - np.mean(data)) / std


def unusual_months(month_labels, values, threshold=UNUSUAL_Z_SCORE):
    """
    Find months that are unusually high or low (|z-score| > threshold).

    Parameters:
        month_labels (list): month names.
        values (list): the monthly numbers.
        threshold (float): how many standard deviations counts as unusual.

    Returns:
        list: (month label, value, z-score) tuples for the unusual months.
    """
    scores = z_scores(values)
    flagged = []
    for index in range(len(month_labels)):
        if abs(scores[index]) > threshold:
            flagged.append((month_labels[index], values[index], round(float(scores[index]), 2)))
    return flagged


def holiday_price_effect(df):
    """
    Compare the average unit price in November/December with the rest of
    the year, for each category.

    Parameters:
        df (pandas.DataFrame): the data.

    Returns:
        pandas.DataFrame: per category - normal price, holiday price and
        the % difference (negative = cheaper at the holidays).
    """
    is_holiday = df["transaction_date"].dt.month.isin([11, 12])
    # Calculate the two groups separately so the table still works when the
    # filters leave no holiday rows (or no non-holiday rows) - the missing
    # side just shows as empty (NaN) instead of crashing.
    table = pd.DataFrame({
        "other_months": df[~is_holiday].groupby("category")["unit_price"].mean(),
        "nov_dec": df[is_holiday].groupby("category")["unit_price"].mean(),
    })
    table["change_%"] = (table["nov_dec"] / table["other_months"] - 1) * 100
    return table.round(2)


def insight_numbers(df):
    """
    Calculate every number quoted on the Insights page, so none of the
    findings are hard-coded - if the data changed, the text would too.

    Parameters:
        df (pandas.DataFrame): the cleaned data.

    Returns:
        dict: the numbers behind each finding.
    """
    income = compare_groups(df, "income_bracket")
    payment = percent_crosstab(df, "age_group", "payment_method")
    channel = percent_crosstab(df, "location", "purchase_channel")
    returns_by_rating = df.groupby("customer_satisfaction")["was_returned"].mean() * 100
    low_rating = df["customer_satisfaction"] <= 2
    holiday = holiday_price_effect(df)
    category_price = df.groupby("category")["unit_price"].mean().sort_values(ascending=False)
    corr = correlation_matrix(df)

    young = ["18-24", "25-34", "35-44"]
    older = ["45-54", "55-64", "65+"]

    # days_since_last_purchase: its largest correlation with any other column
    days_corr = corr["days_since_last_purchase"].drop("days_since_last_purchase")

    return {
        "items_low_income": float(income.loc["0-25K", "items_per_order"]),
        "items_high_income": float(income.loc["100K+", "items_per_order"]),
        "mobile_young": float(payment.loc[young, "Mobile Payment"].mean()),
        "mobile_older": float(payment.loc[older, "Mobile Payment"].mean()),
        "phone_rural": float(channel.loc["Rural", "Phone Order"]),
        "phone_other": float(channel.loc[["Urban", "Suburban"], "Phone Order"].mean()),
        "instore_suburban": float(channel.loc["Suburban", "In-store"]),
        "instore_urban": float(channel.loc["Urban", "In-store"]),
        "return_low_rating": float(df.loc[low_rating, "was_returned"].mean() * 100),
        "return_high_rating": float(df.loc[~low_rating, "was_returned"].mean() * 100),
        "returns_by_rating": returns_by_rating,
        "holiday_min_change": float(holiday["change_%"].min()),
        "holiday_max_change": float(holiday["change_%"].max()),
        "holiday_table": holiday,
        "category_price": category_price,
        "electronics_vs_next": float(category_price.iloc[0] / category_price.iloc[1]),
        "days_max_abs_corr": float(days_corr.abs().max()),
        "satisfaction_return_corr": float(corr.loc["customer_satisfaction", "was_returned"]),
    }
