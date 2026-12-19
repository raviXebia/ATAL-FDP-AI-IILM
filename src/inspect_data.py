import pandas as pd
import os
import glob

csv_files = glob.glob("data/**/*.csv", recursive=True)
print("Total CSV found:", len(csv_files))

for file in csv_files:
    print("FILE:", os.path.basename(file))

    df = pd.read_csv(file, nrows=5)
    print("First 5 records:")
    print(df.head())

    print("Number of columns:", len(df.columns))
    print(df.columns.tolist())
