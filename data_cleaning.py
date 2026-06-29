import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load the dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display the first 5 rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values in Age using median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing values in Embarked using mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column because it has too many missing values
df.drop("Cabin", axis=1, inplace=True)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Create LabelEncoder object
encoder = LabelEncoder()

# Convert Sex column into numerical values
df["Sex"] = encoder.fit_transform(df["Sex"])

# Convert Embarked column into numerical values
df["Embarked"] = encoder.fit_transform(df["Embarked"])

# Display first 5 rows after encoding
print("\nDataset After Encoding:")
print(df.head())

# Standardize Age and Fare columns
scaler = StandardScaler()

df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# Display first 5 rows after standardization
print("\nDataset After Standardization:")
print(df.head())

# Create boxplots for Age and Fare
plt.figure(figsize=(8,5))
sns.boxplot(data=df[["Age", "Fare"]])

plt.title("Boxplot of Age and Fare")
plt.show()

# Calculate IQR for Fare
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Remove outliers
df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

# Display dataset shape after removing outliers
print("\nDataset Shape After Removing Outliers:")
print(df.shape)

df.to_csv("Cleaned_Titanic.csv", index=False)

print("Cleaned dataset saved successfully!")