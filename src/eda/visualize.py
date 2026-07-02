"""
Visualization module for EDA.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config.settings import config
from src.utils.helpers import timer
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Set style for publication quality
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


class M5Visualizer:
    """Visualizer for EDA plots."""

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.figures_dir = config.paths.figures_dir
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    @timer
    def plot_demand_distribution(self):
        """Plot the overall demand distribution (excluding zeros)."""
        logger.info("Plotting demand distribution...")
        plt.figure(figsize=(10, 6))

        # Filter for non-zero demand
        non_zero = self.data[self.data["demand"] > 0]
        sns.histplot(non_zero["demand"], bins=50, kde=True, color="teal")
        plt.title("Distribution of Non-Zero Daily Demand")
        plt.xlabel("Demand")
        plt.ylabel("Frequency")
        plt.xlim(0, non_zero["demand"].quantile(0.99))
        plt.tight_layout()
        plt.savefig(self.figures_dir / "demand_distribution.png", dpi=300)
        plt.close()

    @timer
    def plot_sales_over_time(self):
        """Plot total sales aggregated over time."""
        logger.info("Plotting sales over time...")
        plt.figure(figsize=(14, 6))
        daily_sales = self.data.groupby("date")["demand"].sum().reset_index()
        sns.lineplot(data=daily_sales, x="date", y="demand", color="coral")
        plt.title("Total Daily Sales Over Time")
        plt.xlabel("Date")
        plt.ylabel("Total Demand")
        plt.tight_layout()
        plt.savefig(self.figures_dir / "sales_over_time.png", dpi=300)
        plt.close()

    @timer
    def plot_weekday_effects(self):
        """Plot average demand by weekday."""
        logger.info("Plotting weekday effects...")
        plt.figure(figsize=(10, 6))
        # wday 1 usually is Saturday in M5
        weekday_sales = self.data.groupby("wday")["demand"].mean().reset_index()
        sns.barplot(data=weekday_sales, x="wday", y="demand", palette="viridis")
        plt.title("Average Demand by Weekday (1=Saturday)")
        plt.xlabel("Weekday")
        plt.ylabel("Average Demand")
        plt.tight_layout()
        plt.savefig(self.figures_dir / "weekday_effects.png", dpi=300)
        plt.close()

    @timer
    def plot_event_effects(self):
        """Plot average demand on events vs non-events."""
        logger.info("Plotting event effects...")
        plt.figure(figsize=(8, 6))

        # Categorize if it has an event or not
        if "event_name_1" in self.data.columns:
            has_event = self.data["event_name_1"] != "NoEvent"
            event_sales = (
                self.data.assign(has_event=has_event)
                .groupby("has_event")["demand"]
                .mean()
                .reset_index()
            )

            sns.barplot(data=event_sales, x="has_event", y="demand", palette="Set2")
            plt.title("Average Demand: Events vs Non-Events")
            plt.xlabel("Has Event")
            plt.ylabel("Average Demand")
            plt.tight_layout()
            plt.savefig(self.figures_dir / "event_effects.png", dpi=300)
        plt.close()

    @timer
    def plot_snap_effects(self):
        """Plot average demand on SNAP days vs non-SNAP days."""
        logger.info("Plotting SNAP effects...")

        if "state_id" in self.data.columns:
            plt.figure(figsize=(12, 6))

            # Look at CA snap for CA stores as an example.
            ca_data = self.data[self.data["state_id"] == "CA"]
            if not ca_data.empty and "snap_CA" in ca_data.columns:
                snap_sales = ca_data.groupby("snap_CA")["demand"].mean().reset_index()
                sns.barplot(data=snap_sales, x="snap_CA", y="demand", palette="magma")
                plt.title("CA Demand: SNAP vs Non-SNAP Days")
                plt.xlabel("SNAP Day (1=Yes, 0=No)")
                plt.ylabel("Average Demand")
                plt.tight_layout()
                plt.savefig(self.figures_dir / "snap_effects_CA.png", dpi=300)
            plt.close()

    @timer
    def plot_price_trends(self):
        """Plot average price trend over time."""
        logger.info("Plotting price trends...")
        plt.figure(figsize=(12, 6))
        if "sell_price" in self.data.columns and "wm_yr_wk" in self.data.columns:
            weekly_price = (
                self.data.groupby("wm_yr_wk")["sell_price"].mean().reset_index()
            )
            sns.lineplot(data=weekly_price, x="wm_yr_wk", y="sell_price", color="green")
            plt.title("Average Sell Price Trend (Weekly)")
            plt.xlabel("WM Year Week")
            plt.ylabel("Average Price")
            plt.tight_layout()
            plt.savefig(self.figures_dir / "price_trends.png", dpi=300)
        plt.close()

    @timer
    def plot_top_categories(self):
        """Plot sales by category."""
        logger.info("Plotting top categories...")
        plt.figure(figsize=(8, 6))
        if "cat_id" in self.data.columns:
            cat_sales = self.data.groupby("cat_id")["demand"].sum().reset_index()
            sns.barplot(data=cat_sales, x="cat_id", y="demand", palette="deep")
            plt.title("Total Sales by Category")
            plt.xlabel("Category")
            plt.ylabel("Total Demand")
            plt.tight_layout()
            plt.savefig(self.figures_dir / "top_categories.png", dpi=300)
        plt.close()

    @timer
    def plot_top_stores(self):
        """Plot sales by store."""
        logger.info("Plotting top stores...")
        plt.figure(figsize=(12, 6))
        if "store_id" in self.data.columns:
            store_sales = self.data.groupby("store_id")["demand"].sum().reset_index()
            store_sales = store_sales.sort_values("demand", ascending=False)
            sns.barplot(data=store_sales, x="store_id", y="demand", palette="muted")
            plt.title("Total Sales by Store")
            plt.xlabel("Store ID")
            plt.ylabel("Total Demand")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(self.figures_dir / "top_stores.png", dpi=300)
        plt.close()

    @timer
    def plot_rolling_averages(self):
        """Plot rolling 7 and 28 day averages of total sales."""
        logger.info("Plotting rolling averages...")
        plt.figure(figsize=(14, 6))
        daily_sales = self.data.groupby("date")["demand"].sum().reset_index()
        daily_sales["demand_ma7"] = daily_sales["demand"].rolling(window=7).mean()
        daily_sales["demand_ma28"] = daily_sales["demand"].rolling(window=28).mean()

        plt.plot(daily_sales["date"], daily_sales["demand"], label="Daily", alpha=0.3)
        plt.plot(
            daily_sales["date"],
            daily_sales["demand_ma7"],
            label="7-Day MA",
            color="orange",
        )
        plt.plot(
            daily_sales["date"],
            daily_sales["demand_ma28"],
            label="28-Day MA",
            color="red",
        )

        plt.title("Total Sales with Rolling Averages")
        plt.xlabel("Date")
        plt.ylabel("Demand")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.figures_dir / "rolling_averages.png", dpi=300)
        plt.close()

    def generate_all_plots(self):
        """Generate all required plots."""
        self.plot_demand_distribution()
        self.plot_sales_over_time()
        self.plot_weekday_effects()
        self.plot_event_effects()
        self.plot_snap_effects()
        self.plot_price_trends()
        self.plot_top_categories()
        self.plot_top_stores()
        self.plot_rolling_averages()
