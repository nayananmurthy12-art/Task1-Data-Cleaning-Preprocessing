# Task 1: Data Cleaning and Preprocessing

## Objective
To clean and preprocess the Titanic dataset for Machine Learning.

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Steps Performed
1. Loaded the Titanic dataset.
2. Explored the dataset using head(), info(), describe(), and isnull().
3. Handled missing values:
   - Filled Age using the median.
   - Filled Embarked using the mode.
   - Dropped the Cabin column.
4. Encoded categorical columns using Label Encoding.
5. Standardized the Age and Fare columns.
6. Visualized outliers using a boxplot.
7. Removed outliers using the IQR method.
8. Saved the cleaned dataset as Cleaned_Titanic.csv.

## Files Included
- Titanic-Dataset.csv
- Cleaned_Titanic.csv
- data_cleaning.py
- README.md