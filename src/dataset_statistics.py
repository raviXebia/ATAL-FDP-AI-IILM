import pandas as pd
import os
import glob
import numpy as np

csv_files = glob.glob("data/**/*.csv", recursive=True)

total_records = 0
all_labels = {}

print("Dataset Statistics:")

for file in csv_files:
    print("FILE:", os.path.basename(file))

    file_records = 0
    missing_values = {}
    infinite_values = {}
    label_column = None

    for df in pd.read_csv(file, chunksize=100000):
        file_records += len(df)

        if label_column is None:
            for col in df.columns:
                if col.strip().lower() == "label":
                    label_column = col
                    break

        # Count missing values
        missing = df.isnull().sum()

        for col, count in missing.items():
            missing_values[col] = missing_values.get(col, 0) + count

        # Count infinite values in numeric columns
        numeric_df = df.select_dtypes(include=np.number)

        infinite = np.isinf(numeric_df).sum()

        for col, count in infinite.items():
            infinite_values[col] = infinite_values.get(col, 0) + count

    total_records += file_records
    print("Total records:",file_records)

    print("Columns with missing values")
    for col, count in missing_values.items():
        if count > 0:
            print(col, ":", count)

    print("Columns with infinite values")
    for col, count in infinite_values.items():
        if count > 0:
            print(col, ":", count)


