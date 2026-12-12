from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

NON_PRODUCT_ITEMS = {
    "POSTAGE",
    "DOTCOM POSTAGE",
    "MANUAL",
    "BANK CHARGES",
    "CRUK COMMISSION",
    "SAMPLES",
    "ADJUST BAD DEBT",
    "CARRIAGE",
    "AMAZON FEE",
    "DISCOUNT",
}


def _read_basket_csv(path: Path) -> pd.DataFrame:
    """Read a one-hot basket CSV using uint8 item columns (~8x smaller than int64)."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    dtype_map = {col: (str if col == "InvoiceNo" else np.uint8) for col in header}
    return pd.read_csv(path, dtype=dtype_map, low_memory=False)


def load_basket() -> pd.DataFrame:
    """Load the one-hot encoded transaction basket matrix from CSV or split CSV parts."""
    base_dirs = [BASE_DIR, Path.cwd()]

    for base in base_dirs:
        candidate_paths = [
            base / "basket_encoded.csv",
            base / "basket_encoded" / "basket_encoded.csv",
            base.parent / "basket_encoded" / "basket_encoded.csv",
        ]
        for path in candidate_paths:
            if path.exists():
                return _read_basket_csv(path).set_index("InvoiceNo")

        part_pairs = [
            (base / "basket_encoded_part_1.csv", base / "basket_encoded_part_2.csv"),
            (
                base / "basket_encoded_parts" / "basket_encoded_part_1.csv",
                base / "basket_encoded_parts" / "basket_encoded_part_2.csv",
            ),
        ]
        for p1, p2 in part_pairs:
            if p1.exists() and p2.exists():
                df1 = _read_basket_csv(p1)
                df2 = _read_basket_csv(p2)
                return pd.concat([df1, df2], ignore_index=True).set_index("InvoiceNo")

    raise FileNotFoundError("Basket file not found.")


def format_itemset(itemset) -> str:
    return ", ".join(sorted(str(x).strip() for x in itemset))


def recommend_items_for_basket(
    input_items: list[str],
    rules_df: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Predict / recommend additional products for a new customer basket by matching
    discovered association rules whose antecedents are contained in the basket.
    """
    basket_set = {item.strip().upper() for item in input_items}
    matched_rows = []

    for _, row in rules_df.iterrows():
        antecedents_upper = {x.strip().upper() for x in row["antecedents"]}
        consequents_clean = [x.strip() for x in row["consequents"]]
        if antecedents_upper.issubset(basket_set):
            new_items = [c for c in consequents_clean if c.upper() not in basket_set]
            if new_items:
                matched_rows.append(
                    {
                        "Recommended Item(s)": ", ".join(new_items),
                        "Triggered By": format_itemset(row["antecedents"]),
                        "Support": round(float(row["support"]), 4),
                        "Confidence": round(float(row["confidence"]), 4),
                        "Lift": round(float(row["lift"]), 4),
                    }
                )

    if not matched_rows:
        return pd.DataFrame(
            columns=["Recommended Item(s)", "Triggered By", "Support", "Confidence", "Lift"]
        )

    rec_df = pd.DataFrame(matched_rows)
    rec_df = (
        rec_df.sort_values(by=["Confidence", "Lift"], ascending=[False, False])
        .drop_duplicates(subset=["Recommended Item(s)"])
        .head(top_n)
        .reset_index(drop=True)
    )
    return rec_df


def save_visualizations(
    basket_bool: pd.DataFrame,
    frequent_itemsets: pd.DataFrame,
    rules: pd.DataFrame,
) -> None:
    """Generate and save supporting Market Basket Analysis visualizations."""
    # 1. Top 15 Most Frequent Items by Support
    item_supports = basket_bool.mean(axis=0).nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(item_supports.index, item_supports.values, color="#1976D2", alpha=0.88)
    for bar, val in zip(bars, item_supports.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_title("Top 15 Most Frequent Items by Support", fontsize=13, fontweight="bold")
    ax.set_xlabel("Support (Fraction of Transactions)")
    ax.set_xlim(0, item_supports.max() * 1.15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mba_top_frequent_items.png", dpi=130)
    plt.close()

    # 2. Basket Size Distribution (Items per Transaction)
    basket_sizes = basket_bool.sum(axis=1)
    clipped_sizes = basket_sizes[basket_sizes <= basket_sizes.quantile(0.99)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(clipped_sizes, bins=40, color="#26A69A", edgecolor="white", alpha=0.88)
    ax.axvline(basket_sizes.mean(), color="#D32F2F", linestyle="--", lw=1.6, label=f"Mean: {basket_sizes.mean():.1f}")
    ax.axvline(basket_sizes.median(), color="#FF9800", linestyle=":", lw=1.8, label=f"Median: {basket_sizes.median():.1f}")
    ax.set_title("Transaction Basket Size Distribution (Up to 99th Percentile)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Distinct Items per Transaction")
    ax.set_ylabel("Number of Transactions")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mba_basket_size_distribution.png", dpi=130)
    plt.close()

    # 3. Association Rules: Support vs Confidence (colored by Lift)
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        cmap="viridis",
        alpha=0.8,
        s=55,
        edgecolors="k",
        linewidths=0.4,
    )
    plt.colorbar(sc, ax=ax, label="Lift")
    ax.set_title("Association Rules: Support vs Confidence (Colored by Lift)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mba_rules_scatter.png", dpi=130)
    plt.close()

    # 4. Top 10 Association Rules by Lift
    top_rules = rules.head(10).iloc[::-1]
    rule_labels = [
        f"{format_itemset(r['antecedents'])}  ->  {format_itemset(r['consequents'])}"
        for _, r in top_rules.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(rule_labels, top_rules["lift"], color="#7B1FA2", alpha=0.85)
    for bar, (_, r) in zip(bars, top_rules.iterrows()):
        ax.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"Lift={r['lift']:.2f} | Conf={r['confidence']:.2f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_title("Top 10 Association Rules Ranked by Lift", fontsize=13, fontweight="bold")
    ax.set_xlabel("Lift")
    ax.set_xlim(0, top_rules["lift"].max() * 1.28)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mba_top_rules_lift.png", dpi=130)
    plt.close()


def main() -> None:
    basket = load_basket()
    # Normalize item names and aggregate any columns that collide after whitespace stripping
    basket.columns = basket.columns.astype(str).str.strip()
    if basket.columns.duplicated().any():
        basket = basket.T.groupby(level=0).max().T

    drop_cols = [c for c in basket.columns if c.upper() in NON_PRODUCT_ITEMS]
    if drop_cols:
        basket = basket.drop(columns=drop_cols)

    basket_bool = basket > 0

    print("Total Transactions:", basket_bool.shape[0])
    print("Total Items:", basket_bool.shape[1])

    min_support = 0.02
    # Pre-filtering columns with support >= min_support is mathematically equivalent
    # to Apriori 1-itemset pruning and avoids dense memory spikes across 4,000+ columns.
    item_supports = basket_bool.mean(axis=0)
    frequent_cols = item_supports[item_supports >= min_support].index
    print(f"Items meeting min_support={min_support}: {len(frequent_cols)} / {basket_bool.shape[1]}")

    frequent_itemsets = apriori(
        basket_bool[frequent_cols],
        min_support=min_support,
        use_colnames=True,
        low_memory=True,
    )
    frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(len)
    frequent_itemsets = frequent_itemsets.sort_values(by="support", ascending=False).reset_index(drop=True)

    print("Frequent Itemsets Count:", len(frequent_itemsets))
    print(frequent_itemsets.head(10).to_string(index=False))

    rules = association_rules(
        frequent_itemsets,
        metric="lift",
        min_threshold=1.0,
    )
    rules = rules.sort_values(by=["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)

    print("\nAssociation Rules Count:", len(rules))
    print("\nTop 15 Association Rules:")
    print(
        rules[["antecedents", "consequents", "support", "confidence", "lift"]]
        .head(15)
        .to_string(index=False)
    )

    # Save itemsets & rules tables
    freq_export = frequent_itemsets.copy()
    freq_export["itemsets"] = freq_export["itemsets"].apply(format_itemset)
    freq_export.to_csv(OUTPUT_DIR / "frequent_itemsets.csv", index=False)

    rules_export = rules.copy()
    rules_export["antecedents"] = rules_export["antecedents"].apply(format_itemset)
    rules_export["consequents"] = rules_export["consequents"].apply(format_itemset)
    rules_export.to_csv(OUTPUT_DIR / "association_rules.csv", index=False)

    # Generate supporting visualizations
    save_visualizations(basket_bool, frequent_itemsets, rules)

    # Predict / Recommend outputs for new sample input baskets
    print("\n========== NEW BASKET RECOMMENDATIONS ==========")
    sample_baskets = [
        ["PINK REGENCY TEACUP AND SAUCER"],
        ["JUMBO BAG RED RETROSPOT", "LUNCH BAG RED RETROSPOT"],
        ["ALARM CLOCK BAKELIKE GREEN"],
    ]

    rec_records = []
    for idx, sample in enumerate(sample_baskets, start=1):
        recs = recommend_items_for_basket(sample, rules, top_n=5)
        print(f"\nSample Basket #{idx}: {sample}")
        if recs.empty:
            print("  No matching rules met the minimum thresholds.")
        else:
            print(recs.to_string(index=False))
            recs_copy = recs.copy()
            recs_copy.insert(0, "Input Basket", ", ".join(sample))
            rec_records.append(recs_copy)

    if rec_records:
        pd.concat(rec_records, ignore_index=True).to_csv(
            OUTPUT_DIR / "sample_recommendations.csv", index=False
        )

    print("\nSaved Market Basket outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
