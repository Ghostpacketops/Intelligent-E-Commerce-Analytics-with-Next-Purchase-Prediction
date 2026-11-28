"""Create static EDA charts from the Power BI source aggregate tables."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from project_config import ANALYTICS_DIR, EDA_REPORTS_DIR, csv_part_files, ensure_directory, require_columns


def load_aggregate(name: str, required_columns: tuple[str, ...]) -> pd.DataFrame:
    """Load a Spark CSV folder and validate the columns needed by a chart."""
    dataframe = pd.concat(
        (pd.read_csv(file) for file in csv_part_files(ANALYTICS_DIR / name)),
        ignore_index=True,
    )
    require_columns(dataframe.columns, required_columns, f"{name} aggregate")
    return dataframe


def main() -> None:
    ensure_directory(EDA_REPORTS_DIR)
    sns.set_theme(style="whitegrid", palette="deep")

    monthly = load_aggregate(
        "monthly_performance", ("Year", "Month", "Net_Revenue", "Gross_Profit")
    )
    stores = load_aggregate("store_performance", ("Location", "Net_Revenue"))
    categories = load_aggregate(
        "category_performance", ("Category", "Net_Revenue", "Units_Sold")
    )
    refunds = load_aggregate("refund_analysis", ("Category", "Refund_Records"))

    for column in ("Net_Revenue", "Gross_Profit"):
        monthly[column] = pd.to_numeric(monthly[column], errors="raise")
    stores["Net_Revenue"] = pd.to_numeric(stores["Net_Revenue"], errors="raise")
    categories["Net_Revenue"] = pd.to_numeric(categories["Net_Revenue"], errors="raise")
    categories["Units_Sold"] = pd.to_numeric(categories["Units_Sold"], errors="raise")

    monthly["Period"] = pd.to_datetime(
        dict(year=monthly["Year"], month=monthly["Month"], day=1), errors="raise"
    )
    monthly_net = (
        monthly.groupby("Period", as_index=False)[["Net_Revenue", "Gross_Profit"]].sum()
        .sort_values("Period")
    )
    plt.figure(figsize=(14, 6))
    plt.plot(monthly_net["Period"], monthly_net["Net_Revenue"], marker="o", label="Net Revenue")
    plt.plot(monthly_net["Period"], monthly_net["Gross_Profit"], marker="s", label="Gross Profit")
    plt.title("Monthly Revenue and Profit Trend")
    plt.xlabel("Month")
    plt.ylabel("Amount ($)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_REPORTS_DIR / "01_monthly_trend.png", dpi=300)
    plt.close()

    top_stores = stores.sort_values("Net_Revenue", ascending=False).head(10)
    plt.figure(figsize=(12, 7))
    sns.barplot(data=top_stores, x="Net_Revenue", y="Location")
    plt.title("Top 10 Stores by Net Revenue")
    plt.xlabel("Net Revenue ($)")
    plt.ylabel("Store")
    plt.tight_layout()
    plt.savefig(EDA_REPORTS_DIR / "02_top_stores.png", dpi=300)
    plt.close()

    ordered_categories = categories.sort_values("Net_Revenue", ascending=False)
    plt.figure(figsize=(9, 7))
    plt.pie(
        ordered_categories["Net_Revenue"],
        labels=ordered_categories["Category"],
        autopct="%1.1f%%",
        startangle=90,
    )
    plt.title("Category-wise Revenue Contribution")
    plt.tight_layout()
    plt.savefig(EDA_REPORTS_DIR / "03_category_revenue.png", dpi=300)
    plt.close()

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=ordered_categories.sort_values("Units_Sold", ascending=False),
        x="Units_Sold",
        y="Category",
    )
    plt.title("Units Sold by Category")
    plt.tight_layout()
    plt.savefig(EDA_REPORTS_DIR / "04_category_units.png", dpi=300)
    plt.close()

    refund_category = (
        refunds.groupby("Category", as_index=False)["Refund_Records"].sum()
        .sort_values("Refund_Records", ascending=False)
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=refund_category, x="Refund_Records", y="Category")
    plt.title("Refund Records by Category")
    plt.xlabel("Refund Records")
    plt.tight_layout()
    plt.savefig(EDA_REPORTS_DIR / "05_refund_analysis.png", dpi=300)
    plt.close()

    print(f"Created five EDA charts in: {EDA_REPORTS_DIR}")


if __name__ == "__main__":
    main()
