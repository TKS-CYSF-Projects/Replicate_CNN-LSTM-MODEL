import pandas as pd #loading and munipulating the data
import matplotlib.pyplot as plt #creating graphs and realizations
import dataloading as dl

def inspect_column(column, df = dl.df):
    """Plot boxplot and histogram for a numeric column to check outliers and skewness."""
    if column not in df.columns:
        print(f"Column '{column}' not found.")
        return
    if not pd.api.types.is_numeric_dtype(df[column]):
        print(f"Column '{column}' is not numeric, skipping plot.")
        return

    col_data = df[column].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Box plot for outlier detection
    axes[0].boxplot(col_data, vert=False)
    axes[0].set_title(f"Boxplot - {column}")

    # Histogram for distribution/skewness check
    axes[1].hist(col_data, bins=30, color='skyblue', edgecolor='black')
    axes[1].set_title(f"Histogram - {column}")

    print(col_data.skew())

    plt.tight_layout()
    plt.show()