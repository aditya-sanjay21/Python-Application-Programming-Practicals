"""
Python Application Programming (CSU1162P) - End-Term Practical
Student : Aditya Sanjay | Reg. ID: GF202568734 | Set: P5-Q14
Topic   : City Air-Quality (PM2.5) Monitoring
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


pm25 = [85, 92, np.nan, 110, 135, 150, -5, 160, 142, np.nan, 98, 76, 64, 58]
dates = pd.date_range(start="2026-11-01", end="2026-11-14", freq="D")
df = pd.DataFrame({"PM2.5": pm25}, index=dates)
df.index.name = "Date"
print("=== Raw data ===")
print(df, "\n")


df.loc[df["PM2.5"] < 0, "PM2.5"] = np.nan
missing_days = df.index[df["PM2.5"].isna()]          
df["PM2.5"] = df["PM2.5"].interpolate(method="linear")
print("=== Values filled by interpolation ===")
print(df.loc[missing_days, "PM2.5"], "\n")


df["Rolling_3d"] = df["PM2.5"].rolling(window=3).mean()

bins = [0, 30, 60, 90, 120, 250]
labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]
df["AQI_Category"] = pd.cut(df["PM2.5"], bins=bins, labels=labels, include_lowest=True)

print("=== Final DataFrame ===")
print(df, "\n")

category_counts = df["AQI_Category"].value_counts().reindex(labels)
print("=== Days per AQI category ===")
print(category_counts, "\n")
print("Days in 'Very Poor' category:", category_counts["Very Poor"])


sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))


sns.lineplot(data=df, x=df.index, y="PM2.5", marker="o", label="Daily PM2.5", ax=axes[0])
sns.lineplot(data=df, x=df.index, y="Rolling_3d", marker="s", label="3-day rolling mean", ax=axes[0])
axes[0].set_title("Daily PM2.5 and 3-Day Rolling Mean (1-14 Nov 2026)")
axes[0].set_xlabel("Date")
axes[0].set_ylabel("PM2.5 (µg/m³)")
axes[0].tick_params(axis="x", rotation=45)


sns.countplot(data=df, x="AQI_Category", order=labels, hue="AQI_Category",
              palette="RdYlGn_r", legend=False, ax=axes[1])
axes[1].set_title("Number of Days per AQI Category")
axes[1].set_xlabel("AQI Category")
axes[1].set_ylabel("Days")

plt.tight_layout()
plt.savefig("GF202568734_P5-Q14_plots.png", dpi=150)
plt.show()
