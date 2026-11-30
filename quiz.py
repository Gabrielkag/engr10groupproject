"""
quiz.py
-------
"What Kind of Shopper Are You?" - turns a user's quiz answers into
inputs for all three models and collects the results.

    regression    -> what a typical item in your favorite category costs you
    decision tree -> how likely you are to return an item
    k-means       -> which shopper type you are (+ your "shopper twin")
"""

import numpy as np

import clustering
import prediction
from config import (
    CLUSTER_FEATURES,
    SHOPPER_TYPES,
    FAVORITE_CATEGORY_SHARE,
    TYPICAL_QUANTITY,
    TYPICAL_DAYS_SINCE,
)


def reference_values(df, customers):
    """
    Facts from the real data that the quiz needs to fill in the gaps
    (things we don't ask the user directly).

    Parameters:
        df (pandas.DataFrame): the transaction-level data.
        customers (pandas.DataFrame): one row per customer (from clustering).

    Returns:
        dict: averages, product lists, typical channels and feature limits.
    """
    products_by_category = {}
    for category, group in df.groupby("category"):
        products_by_category[category] = sorted(group["product_id"].unique())

    common_channel = {}
    for location, group in df.groupby("location"):
        common_channel[location] = group["purchase_channel"].mode()[0]

    # Keep quiz answers inside the range where 90% of real customers fall
    # (5th to 95th percentile), so one extreme answer can't overpower the rest.
    feature_limits = {}
    for feature in CLUSTER_FEATURES:
        values = customers[feature].to_numpy()
        feature_limits[feature] = (float(np.percentile(values, 5)),
                                   float(np.percentile(values, 95)))

    items_per_order = customers.groupby("income_bracket")["items_per_order"].mean()

    return {
        "avg_item_price": float(df["unit_price"].mean()),
        "electronics_share": float((df["category"] == "Electronics").mean()),
        "avg_return_rate": float(df["was_returned"].mean()),
        "products_by_category": products_by_category,
        "common_channel": common_channel,
        "feature_limits": feature_limits,
        "items_per_order_by_income": items_per_order.to_dict(),
    }


def answers_to_cluster_features(answers, category_price, return_probability, reference):
    """
    Estimate the 7 clustering features for a quiz-taker.

    Parameters:
        answers (dict): the quiz answers.
        category_price (float): predicted price of a typical item in their
                                favorite category (from the regression).
        return_probability (float): their chance of returning an item
                                    (from the decision tree).
        reference (dict): output of reference_values.

    Returns:
        dict: feature name -> value, clipped to the realistic range.
    """
    # Assume 30% of their items come from their favorite category and the
    # other 70% look like an average shopper's basket.
    share = FAVORITE_CATEGORY_SHARE
    avg_item_price = (1 - share) * reference["avg_item_price"] + share * category_price

    if answers["favorite_category"] == "Electronics":
        favorite_is_electronics = 1
    else:
        favorite_is_electronics = 0
    electronics_share = (1 - share) * reference["electronics_share"] + share * favorite_is_electronics

    total_spend = (answers["trips"] * answers["items_per_trip"]
                   * avg_item_price * TYPICAL_QUANTITY)

    features = {
        "total_spend": total_spend,
        "n_orders": answers["trips"],
        "items_per_order": answers["items_per_trip"],
        "avg_item_price": avg_item_price,
        "avg_satisfaction": answers["satisfaction"],
        "return_rate": return_probability,
        "electronics_share": electronics_share,
    }

    for feature in CLUSTER_FEATURES:
        low, high = reference["feature_limits"][feature]
        features[feature] = float(np.clip(features[feature], low, high))
    return features


def describe_risk(probability, average):
    """
    Turn a return probability into a friendly sentence.

    Parameters:
        probability (float): the user's chance of returning an item.
        average (float): the average return rate in the data.

    Returns:
        str: a short description.
    """
    if probability >= 0.35:
        return "High - you send a lot back! Unhappy purchases are the #1 reason for returns."
    elif probability >= average:
        return "Above average - you're a bit picky."
    elif probability >= 0.05:
        return "Below average - you usually keep what you buy."
    else:
        return "Very low - once it's in your cart, it's staying."


def build_result(answers, models):
    """
    Run all three models on the quiz answers and collect everything the
    result card needs.

    Parameters:
        answers (dict): keys age_group, income_bracket, location,
            membership_level, favorite_category, trips, items_per_trip,
            satisfaction.
        models (dict): "segmentation", "tree", "regression", "reference".

    Returns:
        dict: shopper type, return risk, prices, twin and more.
    """
    reference = models["reference"]
    regression = models["regression"]
    products = reference["products_by_category"][answers["favorite_category"]]

    # --- Regression: what does a typical item cost this person? ---
    category_price = prediction.predict_category_price(
        regression, products, answers["membership_level"])
    holiday_price = prediction.predict_category_price(
        regression, products, answers["membership_level"], holiday_season=True)
    platinum_price = prediction.predict_category_price(regression, products, "Platinum")

    # --- Decision tree: chance of returning an item ---------------
    # Things the quiz doesn't ask are filled with typical values.
    item = {
        "customer_satisfaction": answers["satisfaction"],
        "unit_price": category_price,
        "quantity": TYPICAL_QUANTITY,
        "days_since_last_purchase": TYPICAL_DAYS_SINCE,
        "category": answers["favorite_category"],
        "purchase_channel": reference["common_channel"][answers["location"]],
        "age_group": answers["age_group"],
        "location": answers["location"],
    }
    return_probability = prediction.predict_return_probability(models["tree"], item)

    # --- k-means: which shopper type? -----------------------------
    features = answers_to_cluster_features(answers, category_price,
                                           return_probability, reference)
    cluster_number, shopper_type, scaled_point = clustering.assign_cluster(
        features, models["segmentation"])
    twin = clustering.find_twin(scaled_point, models["segmentation"])

    base_name = shopper_type.rstrip(" 0123456789")
    savings_per_item = category_price - platinum_price

    return {
        "shopper_type": shopper_type,
        "emoji": SHOPPER_TYPES[base_name]["emoji"],
        "description": SHOPPER_TYPES[base_name]["description"],
        "cluster": cluster_number,
        "features": features,
        "return_probability": return_probability,
        "risk_text": describe_risk(return_probability, reference["avg_return_rate"]),
        "category_price": category_price,
        "holiday_price": holiday_price,
        "platinum_price": platinum_price,
        "savings_per_trip": savings_per_item * answers["items_per_trip"] * TYPICAL_QUANTITY,
        "income_items": reference["items_per_order_by_income"][answers["income_bracket"]],
        "twin": twin,
    }
