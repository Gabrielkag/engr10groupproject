"""
prediction.py
-------------
ALGORITHM 2: decision tree classification - will an item be returned?
ALGORITHM 3: linear regression - what will an item cost?
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from config import (
    RANDOM_SEED,
    TEST_SIZE,
    TREE_MAX_DEPTH,
    TREE_MIN_LEAF,
    TREE_NUMERIC_FEATURES,
    TREE_CATEGORY_FEATURES,
    NO_MEMBERSHIP_LABEL,
)


# =================================================================
# Decision tree: predict was_returned
# =================================================================
def make_tree_inputs(df):
    """
    Turn the columns the tree uses into numbers.

    Trees in scikit-learn only understand numbers, so text columns like
    category are "one-hot encoded": category="Books" becomes a column
    category_Books = 1 (and every other category column = 0).

    Parameters:
        df (pandas.DataFrame): rows containing the tree's feature columns.

    Returns:
        pandas.DataFrame: numeric inputs for the tree.
    """
    columns = TREE_NUMERIC_FEATURES + TREE_CATEGORY_FEATURES
    return pd.get_dummies(df[columns], columns=TREE_CATEGORY_FEATURES, dtype=int)


def train_return_tree(df):
    """
    Train a decision tree that predicts whether an item will be returned.

    Parameters:
        df (pandas.DataFrame): the transaction-level data.

    Returns:
        dict with the model, its input column names, the test data, the
        predicted probabilities on the test data and the baseline accuracy.
    """
    inputs = make_tree_inputs(df)
    target = df["was_returned"].astype(int)

    # Keep 25% of rows aside for testing. stratify=target keeps the same
    # share of returns (~23%) in both the training and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        inputs, target, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=target)

    # max_depth keeps the tree small enough to read; min_samples_leaf
    # stops it from making tiny leaves that just memorise noise.
    # REQUIREMENT: ALGORITHM 2 - decision tree classification
    model = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH,
                                   min_samples_leaf=TREE_MIN_LEAF,
                                   random_state=RANDOM_SEED)
    model.fit(X_train, y_train)

    # predict_proba gives [chance of kept, chance of returned] for each row
    test_probabilities = model.predict_proba(X_test)[:, 1]

    # Baseline: a "model" that always says "not returned". Because most
    # items are kept, this lazy guess is already right ~77% of the time -
    # so accuracy alone can be misleading (class imbalance).
    baseline_accuracy = 1 - y_test.mean()

    return {
        "model": model,
        "columns": list(inputs.columns),
        "y_test": y_test.to_numpy(),
        "test_probabilities": test_probabilities,
        "baseline_accuracy": float(baseline_accuracy),
    }


def evaluate_threshold(y_true, probabilities, threshold):
    """
    Score the tree when we predict "returned" for every item whose chance
    of being returned is at least `threshold`.

    Parameters:
        y_true (numpy.ndarray): real answers (1 = returned, 0 = kept).
        probabilities (numpy.ndarray): predicted chance of a return.
        threshold (float): cut-off between 0 and 1.

    Returns:
        dict: accuracy, recall (share of real returns we caught),
        precision (share of our "returned" guesses that were right)
        and the 2x2 confusion matrix.
    """
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    # matrix layout: [[kept & predicted kept, kept & predicted returned],
    #                 [returned & predicted kept, returned & predicted returned]]
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]

    total = matrix.sum()
    accuracy = (true_positive + true_negative) / total
    if true_positive + false_negative > 0:
        recall = true_positive / (true_positive + false_negative)
    else:
        recall = 0.0
    if true_positive + false_positive > 0:
        precision = true_positive / (true_positive + false_positive)
    else:
        precision = 0.0

    return {"accuracy": float(accuracy), "recall": float(recall),
            "precision": float(precision), "matrix": matrix}


def grouped_importance(tree_result):
    """
    Add up the one-hot columns' importances back into their original column
    (e.g. all the category_... columns become one "category" number).

    Parameters:
        tree_result (dict): output of train_return_tree.

    Returns:
        dict: original column -> importance (all values add up to 1).
    """
    importances = tree_result["model"].feature_importances_
    totals = {}
    for column_name, importance in zip(tree_result["columns"], importances):
        original = column_name
        for category_column in TREE_CATEGORY_FEATURES:
            if column_name.startswith(category_column + "_"):
                original = category_column
        totals[original] = totals.get(original, 0) + float(importance)
    return totals


def predict_return_probability(tree_result, item):
    """
    Chance that one item will be returned.

    Parameters:
        tree_result (dict): output of train_return_tree.
        item (dict): a value for each tree feature, e.g.
                     {"customer_satisfaction": 4, "unit_price": 50.0, ...}.

    Returns:
        float: probability between 0 and 1.
    """
    row = make_tree_inputs(pd.DataFrame([item]))
    # The new row only has dummy columns for ITS values, so add every other
    # column the tree was trained on and fill them with 0.
    row = row.reindex(columns=tree_result["columns"], fill_value=0)
    return float(tree_result["model"].predict_proba(row)[0, 1])


# =================================================================
# Regression: predict unit_price
# =================================================================
def make_price_inputs(df):
    """
    Build the regression inputs: which product, membership level, whether
    it's the holiday season, and quantity.

    Parameters:
        df (pandas.DataFrame): rows with product_id, membership_level,
                               transaction_date (or holiday_season) and quantity.

    Returns:
        pandas.DataFrame: numeric inputs.
    """
    inputs = pd.get_dummies(df[["product_id", "membership_level"]], dtype=int)

    # "No Membership" is the reference group: we drop its column, so every
    # membership coefficient means "compared with no membership".
    no_membership_column = "membership_level_" + NO_MEMBERSHIP_LABEL
    if no_membership_column in inputs.columns:
        inputs = inputs.drop(columns=[no_membership_column])

    if "holiday_season" in df.columns:
        inputs["holiday_season"] = df["holiday_season"].astype(int).values
    else:
        inputs["holiday_season"] = df["transaction_date"].dt.month.isin([11, 12]).astype(int).values
    inputs["quantity"] = df["quantity"].values
    return inputs


def train_price_regression(df):
    """
    Fit a linear regression that predicts log(unit_price).

    WHY log? Discounts are percentages: 12% off a $500 TV is $60, but 12%
    off a $10 book is $1.20. On a log scale a percentage change is the same
    size for every product, so ONE coefficient per membership level can
    capture the discount. exp(coefficient) - 1 turns it back into a %.

    Parameters:
        df (pandas.DataFrame): the transaction-level data.

    Returns:
        dict with the model, input column names, R squared, mean absolute
        error in dollars, test actual/predicted prices and a coefficient table.
    """
    inputs = make_price_inputs(df)
    target = np.log(df["unit_price"].to_numpy())

    X_train, X_test, y_train, y_test = train_test_split(
        inputs, target, test_size=TEST_SIZE, random_state=RANDOM_SEED)

    # REQUIREMENT: ALGORITHM 3 - regression analysis
    model = LinearRegression()
    model.fit(X_train, y_train)

    predicted_log = model.predict(X_test)
    actual_dollars = np.exp(y_test)
    predicted_dollars = np.exp(predicted_log)

    # Coefficient table for the interesting (non-product) inputs
    rows = []
    for column_name, coefficient in zip(inputs.columns, model.coef_):
        if not column_name.startswith("product_id_"):
            label = column_name.replace("membership_level_", "Membership: ")
            rows.append({"input": label,
                         "coefficient": float(coefficient),
                         "price_effect_%": float((np.exp(coefficient) - 1) * 100)})

    return {
        "model": model,
        "columns": list(inputs.columns),
        "r2": float(r2_score(y_test, predicted_log)),
        "mae_dollars": float(mean_absolute_error(actual_dollars, predicted_dollars)),
        "actual": actual_dollars,
        "predicted": predicted_dollars,
        "coefficients": pd.DataFrame(rows),
    }


def predict_unit_price(regression_result, product_id, membership_level,
                       holiday_season=False, quantity=1):
    """
    Predicted price of one product for a given membership level and season.

    Parameters:
        regression_result (dict): output of train_price_regression.
        product_id (str): e.g. "ELE003".
        membership_level (str): e.g. "Gold".
        holiday_season (bool): True for November/December.
        quantity (int): number of units (barely matters - a good check).

    Returns:
        float: predicted unit price in dollars.
    """
    row = pd.DataFrame([{"product_id": product_id,
                         "membership_level": membership_level,
                         "holiday_season": int(holiday_season),
                         "quantity": quantity}])
    inputs = make_price_inputs(row).reindex(columns=regression_result["columns"], fill_value=0)
    predicted_log = regression_result["model"].predict(inputs)[0]
    return float(np.exp(predicted_log))


def predict_category_price(regression_result, product_ids, membership_level,
                           holiday_season=False):
    """
    Average predicted price across all products in a category
    ("what does a typical item in this category cost me?").

    Parameters:
        regression_result (dict): output of train_price_regression.
        product_ids (list): the product ids in the category.
        membership_level (str): e.g. "Gold".
        holiday_season (bool): True for November/December.

    Returns:
        float: average predicted unit price in dollars.
    """
    prices = []
    for product_id in product_ids:
        prices.append(predict_unit_price(regression_result, product_id,
                                         membership_level, holiday_season))
    return float(np.mean(prices))
