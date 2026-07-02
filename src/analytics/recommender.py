"""
Action Recommendation Engine.
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ActionRecommender:
    """Generates business prescriptions based on item classifications."""

    @staticmethod
    def generate_recommendations(df: pd.DataFrame) -> pd.DataFrame:
        """
        Expects 'ABC' and 'XYZ' columns in the DataFrame.
        """
        logger.info("Generating business recommendations...")
        res = df.copy()

        def get_action(row):
            abc = row.get("ABC", "C")
            xyz = row.get("XYZ", "Z")

            if abc == "A" and xyz == "X":
                return "Just-in-Time (JIT) eligible. Reduce safety stock. Automate replenishment."
            elif abc == "A" and xyz == "Z":
                return "HIGH RISK. Revenue driver but highly volatile. Require manual planner review and buffer safety stock."
            elif abc == "C" and xyz == "X":
                return "Low value, stable. Fully automate ordering. Hold minimum cycle stock."
            elif abc == "C" and xyz == "Z":
                return "Low value, highly volatile. Consider rationalizing SKU or moving to Make-to-Order."
            else:
                return (
                    "Standard periodic review. Maintain regular safety stock policies."
                )

        res["recommendation"] = res.apply(get_action, axis=1)
        res["is_high_risk"] = (res["ABC"] == "A") & (res["XYZ"] == "Z")

        return res
