"""Zomato Restaurant Data Analysis. Keep zomato_data.csv beside this file."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(Path(__file__).with_name("zomato_data.csv"), encoding="latin-1")

# Data inspection
print("Dataset shape:", df.shape)
print(df.head())
print(df.describe(include="all"))

# Data cleaning
df["Rate"] = df["Rate"].astype(str).str.split("/").str[0].astype(float)
df["Restaurant Name"] = df["Restaurant Name"].astype(str).str.lower()
df.rename(columns={"Approx_Cost(For Two People)": "Approx_Cost"}, inplace=True)
df["Approx_Cost"] = pd.to_numeric(df["Approx_Cost"], errors="coerce")
print("\\nMissing values by column:\\n", df.isna().sum())
print("Duplicate full records:", df.duplicated().sum())

# Q1: Votes by restaurant type
print(df.groupby("Listed_In(Type)")["Votes"].sum().sort_values(ascending=False))

# Q2: Table booking distribution
book_counts = df["Book_Table"].value_counts()
print(book_counts)
book_counts.plot.pie(autopct="%.1f%%", startangle=90)
plt.title("Table Booking Distribution"); plt.ylabel(""); plt.show()

# Q3: Top five restaurants by combined votes
top5 = df.groupby("Restaurant Name")["Votes"].sum().nlargest(5)
print(top5)
top5.sort_values().plot.barh()
plt.title("Top 5 Restaurants by Total Votes"); plt.xlabel("Total votes"); plt.show()

# Q4: Rating vs votes
print("Rating-vote correlation:", df["Rate"].corr(df["Votes"]))
plt.scatter(df["Rate"], df["Votes"])
plt.title("Restaurant Rating vs Customer Votes")
plt.xlabel("Restaurant rating (out of 5)"); plt.ylabel("Customer votes"); plt.show()

# Q5: Average rating by type
avg_rating = df.groupby("Listed_In(Type)")["Rate"].mean().sort_values(ascending=False)
print(avg_rating)
avg_rating.plot.bar()
plt.title("Average Rating by Restaurant Type"); plt.ylabel("Average rating (out of 5)")
plt.ylim(0, 5); plt.show()

# Q6: Count of restaurant types
sns.countplot(data=df, x="Listed_In(Type)", order=df["Listed_In(Type)"].value_counts().index)
plt.title("Restaurant Records by Type"); plt.xlabel("Restaurant type"); plt.ylabel("Number of records"); plt.show()

# Q7: Rating distribution
plt.hist(df["Rate"].dropna(), bins=10, edgecolor="black")
plt.title("Distribution of Restaurant Ratings")
plt.xlabel("Restaurant rating (out of 5)"); plt.ylabel("Number of records"); plt.show()

# Q8: Top average cost for two
avg_cost = df.groupby("Restaurant Name")["Approx_Cost"].mean().sort_values(ascending=False)
print(avg_cost.head(5))
