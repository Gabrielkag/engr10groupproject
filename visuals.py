"""
visuals.py
----------
Every chart in the app is made here. Each function builds a figure and
RETURNS it (it never calls plt.show()), so the same function works in the
Streamlit app and in the report notebook.

Matplotlib plot types used (REQUIREMENT: at least 3 Matplotlib plot types):
    1. histogram   - quantity_histogram, price_histogram
    2. bar chart   - category_bar_chart, stacked_percent_bar
    3. line chart  - trend_line_chart, elbow_chart
    4. heatmap     - correlation_heatmap, confusion_matrix_chart
    5. scatter     - cluster_scatter, predicted_vs_actual
"""

import sys

import matplotlib
# In the web app, draw charts without opening a window ("Agg" backend).
# Inside Jupyter (ipykernel is loaded) we keep Jupyter's own backend so
# the charts show up under each notebook cell.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
from sklearn.tree import plot_tree

from config import (PRIMARY_COLOR, ACCENT_COLOR, HIGHLIGHT_COLOR, MAX_QUANTITY,
                    FEATURE_LABELS, TRUE_MEMBERSHIP_DISCOUNT)

# A list of colors for charts with several groups (one color per group)
GROUP_COLORS = ["#2E86AB", "#F18F01", "#C73E1D", "#3B8B5A", "#7D5BA6",
                "#8C8C8C", "#D4A017", "#5BC0BE"]


def quantity_histogram(df, title):
    """
    Matplotlib histogram of the quantity column (used in the outlier demo).

    Parameters:
        df (pandas.DataFrame): data with a "quantity" column.
        title (str): chart title.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 1 - histogram
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(df["quantity"], bins=30, color=PRIMARY_COLOR, edgecolor="white")
    # Dashed line shows the cut-off: anything to the right is an outlier
    ax.axvline(MAX_QUANTITY, color=HIGHLIGHT_COLOR, linestyle="--",
               label=f"MAX_QUANTITY = {MAX_QUANTITY}")
    ax.set_title(title)
    ax.set_xlabel("Quantity")
    ax.set_ylabel("Number of transactions")
    # Log scale so the 10 outliers are visible next to ~14,000 normal rows
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    return fig


def price_histogram(values, use_log_scale=False):
    """
    Histogram showing how transaction totals are distributed.

    Parameters:
        values (pandas.Series): the total_price column.
        use_log_scale (bool): if True, use log-spaced bins. Prices range
            from about $2 to $3,000, so a log scale spreads them out.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 1 - histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    data = values.to_numpy(dtype=float)

    if use_log_scale:
        # bins evenly spaced on a log scale, from the smallest to largest price
        bins = np.logspace(np.log10(data.min()), np.log10(data.max()), 40)
        ax.set_xscale("log")
    else:
        bins = 40

    ax.hist(data, bins=bins, color=PRIMARY_COLOR, edgecolor="white")
    median = np.median(data)
    ax.axvline(median, color=ACCENT_COLOR, linestyle="--", linewidth=2,
               label=f"Median = ${median:,.0f}")
    ax.set_title("Distribution of transaction totals")
    ax.set_xlabel("Total price ($)")
    ax.set_ylabel("Number of transactions")
    ax.legend()
    fig.tight_layout()
    return fig


def category_bar_chart(series, title, ylabel):
    """
    Horizontal bar chart, biggest bar on top (e.g. revenue by category).

    Parameters:
        series (pandas.Series): index = labels, values = bar lengths.
        title (str): chart title.
        ylabel (str): label for the value axis.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 2 - bar chart
    series = series.sort_values()  # ascending, so the largest ends up on top
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(series.index, series.values, color=PRIMARY_COLOR)
    ax.set_title(title)
    ax.set_xlabel(ylabel)
    # write the value at the end of each bar
    for position, value in enumerate(series.values):
        ax.text(value, position, f" ${value:,.0f}", va="center", fontsize=8)
    ax.margins(x=0.2)
    fig.tight_layout()
    return fig


def trend_line_chart(month_labels, values, smoothed, flagged, ylabel):
    """
    Line chart of a monthly value with its moving average, and dots on
    unusual months.

    Parameters:
        month_labels (list): x-axis labels like "2025-01".
        values (list): the monthly numbers.
        smoothed (numpy.ndarray): moving average (same length as values).
        flagged (list): (month, value, z-score) tuples to highlight.
        ylabel (str): label for the y axis.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 3 - line chart (trend analysis)
    fig, ax = plt.subplots(figsize=(10, 4))
    x_positions = np.arange(len(month_labels))

    ax.plot(x_positions, values, marker="o", color=PRIMARY_COLOR,
            alpha=0.6, label="Monthly value")
    ax.plot(x_positions, smoothed, color=ACCENT_COLOR, linewidth=3,
            label="3-month moving average")

    # Shade November and December so the holiday season is easy to spot
    for index in range(len(month_labels)):
        month_number = month_labels[index][-2:]
        if month_number in ("11", "12"):
            ax.axvspan(index - 0.5, index + 0.5, color=HIGHLIGHT_COLOR, alpha=0.08)

    # Red rings around months the z-score test flagged as unusual
    for month, value, score in flagged:
        index = month_labels.index(month)
        ax.scatter(index, value, s=160, facecolors="none",
                   edgecolors=HIGHLIGHT_COLOR, linewidths=2, zorder=5)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(month_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} per month (shaded = Nov/Dec, circled = unusual month)")
    # legend outside the plot area so it never covers a data point
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def correlation_heatmap(corr):
    """
    Heatmap of a correlation matrix, with the number written in each cell.

    Parameters:
        corr (pandas.DataFrame): square correlation table.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 4 - heatmap (correlation matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    # vmin/vmax fixed to -1..1 so colors always mean the same thing;
    # "coolwarm": blue = negative, white = none, red = positive
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax, label="Correlation")

    labels = [name.replace("_", " ") for name in corr.columns]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    # nested for loops: write the value in every cell
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = corr.values[row, col]
            text_color = "white" if abs(value) > 0.6 else "black"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=8, color=text_color)

    ax.set_title("Correlation matrix of numeric columns")
    fig.tight_layout()
    return fig


def stacked_percent_bar(table, title, xlabel):
    """
    Stacked bar chart where each bar adds up to 100%
    (e.g. payment methods within each age group).

    Parameters:
        table (pandas.DataFrame): rows = bars, columns = segments, values = %.
        title (str): chart title.
        xlabel (str): label for the x axis.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 2 - bar chart (stacked)
    fig, ax = plt.subplots(figsize=(7, 4))
    bottoms = np.zeros(len(table))  # where the next segment of each bar starts

    for index, column in enumerate(table.columns):
        heights = table[column].to_numpy()
        ax.bar(table.index, heights, bottom=bottoms, label=column,
               color=GROUP_COLORS[index % len(GROUP_COLORS)])
        bottoms = bottoms + heights

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("% of transactions")
    ax.set_ylim(0, 100)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def interactive_grouped_bar(table, title, xlabel, legend_title):
    """
    Interactive (Plotly) grouped bar chart - hover to see exact numbers,
    click legend items to hide/show them.

    Parameters:
        table (pandas.DataFrame): rows = groups on the x axis,
                                  columns = bars within each group, values = %.
        title (str): chart title.
        xlabel (str): label for the x axis.
        legend_title (str): title shown above the legend.

    Returns:
        plotly.graph_objects.Figure: the interactive chart.
    """
    # reshape from a wide table to one row per (group, bar) for Plotly
    long_table = table.reset_index().melt(id_vars=table.index.name,
                                          var_name=legend_title,
                                          value_name="percent")
    fig = px.bar(long_table, x=table.index.name, y="percent", color=legend_title,
                 barmode="group", title=title,
                 color_discrete_sequence=GROUP_COLORS,
                 labels={table.index.name: xlabel, "percent": "% of transactions"})
    fig.update_traces(hovertemplate="%{y:.1f}%")
    return fig


# =================================================================
# Clustering charts
# =================================================================
def elbow_chart(k_values, inertias, chosen_k):
    """
    Line chart for the elbow method: inertia for each k.

    Parameters:
        k_values (list): the k values tried.
        inertias (list): inertia for each k.
        chosen_k (int): the k currently selected (highlighted).

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 3 - line chart
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(k_values, inertias, marker="o", color=PRIMARY_COLOR, linewidth=2)
    if chosen_k in k_values:
        index = k_values.index(chosen_k)
        ax.scatter(chosen_k, inertias[index], s=200, color=ACCENT_COLOR,
                   zorder=5, label=f"chosen k = {chosen_k}")
        ax.legend()
    ax.set_title("Elbow method: where does adding clusters stop helping?")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (lower = tighter clusters)")
    ax.set_xticks(k_values)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def cluster_scatter(customers, x_feature, y_feature, user_point=None):
    """
    Scatter plot of every customer, colored by shopper type. Optionally
    adds a big star for the quiz-taker.

    Parameters:
        customers (pandas.DataFrame): one row per customer with a
                                      "shopper_type" column.
        x_feature, y_feature (str): which features to put on the axes.
        user_point (dict or None): the quiz-taker's feature values.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 5 - scatter plot
    fig, ax = plt.subplots(figsize=(7, 5))
    shopper_types = sorted(customers["shopper_type"].unique())

    for index, shopper_type in enumerate(shopper_types):
        group = customers[customers["shopper_type"] == shopper_type]
        ax.scatter(group[x_feature], group[y_feature], s=18, alpha=0.6,
                   color=GROUP_COLORS[index % len(GROUP_COLORS)], label=shopper_type)

    if user_point is not None:
        ax.scatter(user_point[x_feature], user_point[y_feature], marker="*",
                   s=700, color="gold", edgecolors="black", linewidths=1.5,
                   zorder=10, label="YOU")

    ax.set_xlabel(FEATURE_LABELS.get(x_feature, x_feature))
    ax.set_ylabel(FEATURE_LABELS.get(y_feature, y_feature))
    ax.set_title("Customers by shopper type")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# =================================================================
# Decision tree charts
# =================================================================
def confusion_matrix_chart(matrix):
    """
    Show the confusion matrix as a colored 2x2 grid with counts.

    Parameters:
        matrix (numpy.ndarray): 2x2 array [[TN, FP], [FN, TP]].

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 4 - heatmap
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    labels = ["Kept", "Returned"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            text_color = "white" if value > matrix.max() / 2 else "black"
            ax.text(col, row, f"{value:,}", ha="center", va="center",
                    fontsize=14, color=text_color)
    ax.set_title("Confusion matrix (test data)")
    fig.tight_layout()
    return fig


def importance_bar_chart(importances):
    """
    Horizontal bar chart of feature importances.

    Parameters:
        importances (dict): feature name -> importance (0 to 1).

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 2 - bar chart
    names = sorted(importances, key=importances.get)  # smallest first -> largest on top
    values = [importances[name] for name in names]
    labels = [name.replace("_", " ") for name in names]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(labels, values, color=PRIMARY_COLOR)
    for position, value in enumerate(values):
        ax.text(value, position, f" {value * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Importance (share of the tree's decisions)")
    ax.set_title("What does the tree use to predict returns?")
    fig.tight_layout()
    return fig


def tree_diagram(model, column_names, depth_to_show=2):
    """
    Draw the top levels of the decision tree.

    Parameters:
        model (DecisionTreeClassifier): the fitted tree.
        column_names (list): the tree's input column names.
        depth_to_show (int): how many levels to draw (keeps it readable).

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(model, feature_names=column_names, class_names=["Kept", "Returned"],
              max_depth=depth_to_show, filled=True, impurity=False,
              proportion=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title(f"Top {depth_to_show} levels of the decision tree "
                 "(value = [share kept, share returned])")
    fig.tight_layout()
    return fig


# =================================================================
# Regression charts
# =================================================================
def predicted_vs_actual(actual, predicted):
    """
    Scatter of predicted vs actual prices; perfect predictions sit on the
    dashed diagonal line.

    Parameters:
        actual (numpy.ndarray): real prices.
        predicted (numpy.ndarray): model's predicted prices.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 5 - scatter plot
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(actual, predicted, s=6, alpha=0.3, color=PRIMARY_COLOR)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], color=HIGHLIGHT_COLOR, linestyle="--",
            label="perfect prediction")
    # log axes: prices go from ~$2 to ~$1,000
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual unit price ($)")
    ax.set_ylabel("Predicted unit price ($)")
    ax.set_title("Regression: predicted vs actual (test data)")
    ax.legend()
    fig.tight_layout()
    return fig


def discount_comparison_chart(coefficients):
    """
    Grouped bar chart: the membership discount our regression found vs the
    true discount hidden in the generator.

    Parameters:
        coefficients (pandas.DataFrame): coefficient table from
                                         train_price_regression.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 2 - bar chart (grouped)
    levels = ["Bronze", "Silver", "Gold", "Platinum"]
    found = []
    true_values = []
    for level in levels:
        row = coefficients[coefficients["input"] == f"Membership: {level}"]
        found.append(-float(row["price_effect_%"].iloc[0]))
        true_values.append(TRUE_MEMBERSHIP_DISCOUNT[level] * 100)

    positions = np.arange(len(levels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(positions - width / 2, found, width, color=PRIMARY_COLOR, label="Found by our regression")
    ax.bar(positions + width / 2, true_values, width, color=ACCENT_COLOR, label="True (generator script)")
    for position, value in zip(positions, found):
        ax.text(position - width / 2, value, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels(levels)
    ax.set_ylabel("Discount vs no membership (%)")
    ax.set_title("Did the regression discover the membership discounts?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# =================================================================
# General-purpose chart (used on the Insights page)
# =================================================================
def simple_bar_chart(labels, values, title, ylabel, value_format="{:.1f}",
                     highlight=None):
    """
    Vertical bar chart with the value written on top of each bar.

    Parameters:
        labels (list): bar labels.
        values (list): bar heights.
        title (str): chart title.
        ylabel (str): y-axis label.
        value_format (str): how to write each value, e.g. "{:.1f}%".
        highlight (list or None): labels to draw in the accent color.

    Returns:
        matplotlib.figure.Figure: the finished chart.
    """
    # REQUIREMENT: Matplotlib plot type 2 - bar chart
    colors = []
    for label in labels:
        if highlight is not None and label in highlight:
            colors.append(ACCENT_COLOR)
        else:
            colors.append(PRIMARY_COLOR)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=colors)
    for position, value in zip(positions, values):
        ax.text(position, value, value_format.format(value), ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(label) for label in labels], rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig
