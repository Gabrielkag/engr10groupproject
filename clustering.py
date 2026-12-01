"""
clustering.py
-------------
ALGORITHM 1: k-means clustering of customers into "shopper types".

Steps:
    1. Turn 14,556 transactions into one row per customer (995 rows).
    2. Scale every feature so they are all measured in the same units.
    3. Use the elbow method to choose how many clusters (k) to use.
    4. Run k-means and give each cluster a friendly name with if/elif rules.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from config import (
    CLUSTER_FEATURES,
    RANDOM_SEED,
    K_MIN,
    K_MAX,
    SHOPPER_TYPES,
    STRONG_DIFFERENCE,
    CLEAR_DIFFERENCE,
)
from stats_analysis import order_ids


def build_customer_features(df):
    """
    Summarise each customer's shopping history as one row of numbers.

    Parameters:
        df (pandas.DataFrame): the transaction-level data.

    Returns:
        pandas.DataFrame: one row per customer_id with the CLUSTER_FEATURES
        columns, plus their demographics (age, income, location, membership)
        so we can describe them later.
    """
    work = df.copy()
    work["order_id"] = order_ids(work)
    work["is_electronics"] = (work["category"] == "Electronics").astype(int)
    grouped = work.groupby("customer_id")

    customers = pd.DataFrame({
        "total_spend": grouped["total_price"].sum(),
        "n_orders": grouped["order_id"].nunique(),
        # items per trip = item rows / number of trips
        "items_per_order": grouped.size() / grouped["order_id"].nunique(),
        "avg_item_price": grouped["unit_price"].mean(),
        "avg_satisfaction": grouped["customer_satisfaction"].mean(),
        "return_rate": grouped["was_returned"].mean(),
        "electronics_share": grouped["is_electronics"].mean(),
    })

    # Demographics don't change between a customer's transactions,
    # so we can just take the first value for each customer.
    for column in ["age_group", "income_bracket", "location", "membership_level"]:
        customers[column] = grouped[column].first()

    return customers


def scale_features(customers):
    """
    Standardise the cluster features (mean 0, standard deviation 1).

    WHY: k-means measures distance between customers. Without scaling,
    total_spend (in the thousands) would completely drown out
    return_rate (between 0 and 1). After scaling, every feature counts equally.

    Parameters:
        customers (pandas.DataFrame): output of build_customer_features.

    Returns:
        tuple: (fitted StandardScaler, NumPy array of scaled values).
    """
    # REQUIREMENT: data preprocessing (feature scaling)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[CLUSTER_FEATURES])
    return scaler, scaled


def run_kmeans(scaled, k):
    """
    Group customers into k clusters with k-means.

    Parameters:
        scaled (numpy.ndarray): scaled customer features.
        k (int): number of clusters.

    Returns:
        sklearn.cluster.KMeans: the fitted model (labels_ holds each
        customer's cluster number, cluster_centers_ the cluster averages).
    """
    # n_init=10: try 10 different random starting points and keep the best,
    # random_state: so all three of us get exactly the same clusters.
    # REQUIREMENT: ALGORITHM 1 - k-means clustering
    model = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    model.fit(scaled)
    return model


def elbow_inertias(scaled, k_min=K_MIN, k_max=K_MAX):
    """
    Elbow method: run k-means for several values of k and record the
    inertia (total squared distance from customers to their cluster centre).

    Inertia always goes down as k grows; we look for the "elbow" where
    adding another cluster stops helping much.

    Parameters:
        scaled (numpy.ndarray): scaled customer features.
        k_min (int): smallest k to try.
        k_max (int): largest k to try.

    Returns:
        tuple: (list of k values, list of inertias).
    """
    k_values = []
    inertias = []
    k = k_min
    # REQUIREMENT: while loop
    while k <= k_max:
        model = run_kmeans(scaled, k)
        k_values.append(k)
        inertias.append(float(model.inertia_))
        k = k + 1
    return k_values, inertias


def pick_name(centre, used_names):
    """
    Choose a shopper-type name for one cluster from its (scaled) centre.

    Each value in the centre says how many standard deviations the cluster's
    average is above (+) or below (-) the average customer.

    Parameters:
        centre (dict): feature name -> scaled average for this cluster.
        used_names (list): names already given to other clusters.

    Returns:
        str: a name from SHOPPER_TYPES (with a number added if every
        suitable name is already taken).
    """
    # Check the rules in priority order and collect every name that fits.
    # REQUIREMENT: if/elif/else (several decision structures)
    candidates = []
    if centre["total_spend"] > STRONG_DIFFERENCE:
        candidates.append("The Big Spender")
    if centre["electronics_share"] > STRONG_DIFFERENCE:
        candidates.append("The Tech Lover")
    if centre["return_rate"] > CLEAR_DIFFERENCE:
        candidates.append("The Serial Returner")
    if centre["items_per_order"] > CLEAR_DIFFERENCE:
        candidates.append("The Bulk Buyer")
    if centre["n_orders"] > CLEAR_DIFFERENCE:
        candidates.append("The Frequent Shopper")
    if centre["avg_satisfaction"] > CLEAR_DIFFERENCE or centre["return_rate"] < -CLEAR_DIFFERENCE:
        candidates.append("The Happy Customer")
    candidates.append("The Casual Browser")  # always fits as a last resort

    # Give the first name that no other cluster has taken yet
    for name in candidates:
        if name not in used_names:
            return name

    # Everything was taken (only happens with large k): number it instead
    number = 2
    while f"The Casual Browser {number}" in used_names:
        number = number + 1
    return f"The Casual Browser {number}"


def name_clusters(model):
    """
    Give every cluster a friendly name.

    Clusters are named biggest-spender first, so the most distinctive
    names go to the most distinctive groups.

    Parameters:
        model (KMeans): the fitted k-means model.

    Returns:
        dict: cluster number -> shopper-type name.
    """
    centres = pd.DataFrame(model.cluster_centers_, columns=CLUSTER_FEATURES)
    order = centres["total_spend"].sort_values(ascending=False).index

    names = {}
    for cluster_number in order:
        centre = centres.loc[cluster_number].to_dict()
        names[int(cluster_number)] = pick_name(centre, list(names.values()))
    return names


def segment_customers(df, k):
    """
    Run the whole clustering pipeline for a chosen k.

    Parameters:
        df (pandas.DataFrame): the transaction-level data.
        k (int): number of clusters.

    Returns:
        dict with:
            "customers": one row per customer, with "cluster" and "shopper_type" columns
            "scaler", "model": the fitted StandardScaler and KMeans
            "scaled": the scaled feature array
            "names": cluster number -> name
            "profile": a table describing each cluster in plain numbers
    """
    customers = build_customer_features(df)
    scaler, scaled = scale_features(customers)
    model = run_kmeans(scaled, k)
    names = name_clusters(model)

    customers["cluster"] = model.labels_
    shopper_types = []
    for cluster_number in model.labels_:
        shopper_types.append(names[int(cluster_number)])
    customers["shopper_type"] = shopper_types

    return {
        "customers": customers,
        "scaler": scaler,
        "model": model,
        "scaled": scaled,
        "names": names,
        "profile": cluster_profile(customers),
    }


def cluster_profile(customers):
    """
    Average of every feature for each shopper type, plus its size.

    Parameters:
        customers (pandas.DataFrame): customers with a "shopper_type" column.

    Returns:
        pandas.DataFrame: one row per shopper type, biggest spenders first.
    """
    grouped = customers.groupby("shopper_type")
    profile = grouped[CLUSTER_FEATURES].mean()
    profile.insert(0, "customers", grouped.size())
    profile = profile.sort_values("total_spend", ascending=False)

    descriptions = []
    for name in profile.index:
        base_name = name.rstrip(" 0123456789")  # "Casual Browser 2" -> "Casual Browser"
        info = SHOPPER_TYPES[base_name]
        descriptions.append(f"{info['emoji']} {info['description']}")
    profile.insert(1, "description", descriptions)
    return profile


def assign_cluster(feature_values, segmentation):
    """
    Find which cluster a NEW customer (e.g. a quiz-taker) belongs to.

    Parameters:
        feature_values (dict): one value for each name in CLUSTER_FEATURES.
        segmentation (dict): output of segment_customers.

    Returns:
        tuple: (cluster number, shopper-type name, scaled point as a 1-D NumPy array).
    """
    # Build a one-row table in the same column order the scaler was trained on
    row = pd.DataFrame([feature_values])[CLUSTER_FEATURES]
    scaled_point = segmentation["scaler"].transform(row)
    cluster_number = int(segmentation["model"].predict(scaled_point)[0])
    return cluster_number, segmentation["names"][cluster_number], scaled_point[0]


def find_twin(scaled_point, segmentation):
    """
    Find the real customer most similar to a new customer.

    Parameters:
        scaled_point (numpy.ndarray): the new customer's scaled features.
        segmentation (dict): output of segment_customers.

    Returns:
        pandas.Series: the most similar real customer's row.
    """
    # REQUIREMENT: NumPy arrays - Euclidean distance from the new point to
    # all 995 customers at once (no loop needed thanks to NumPy).
    differences = segmentation["scaled"] - scaled_point
    distances = np.linalg.norm(differences, axis=1)
    closest = int(np.argmin(distances))
    return segmentation["customers"].iloc[closest]
