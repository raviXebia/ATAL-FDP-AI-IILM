import pandas as pd
import os
import glob
import numpy as np

csv_files = glob.glob("data/**/*.csv", recursive=True)

file = csv_files[0]
print("Inspecting:",os.path.basename(file))

df = pd.read_csv(file)
print("Dataset Shape")
print(df.shape)

print("Column names:")
for column in df.columns:
    print(column)

print("Missing values:")
print(df.isnull().sum())

print("Duplicate Records:")
print(df.duplicated().sum())

print("Numerical Feature Summary:")
print(df.describe().T)