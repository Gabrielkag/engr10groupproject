"""
visuals.py
----------
Every chart in the app is made here. Each function builds a figure and
RETURNS it (it never calls plt.show()), so the same function works in the
Streamlit app and in the report notebook.
"""

import matplotlib
matplotlib.use("Agg")  # draw charts without opening a window (needed for web apps)
import matplotlib.pyplot as plt

from config import PRIMARY_COLOR, HIGHLIGHT_COLOR, MAX_QUANTITY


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
