from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

def run_eda(df: pd.DataFrame, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save DataFrame info and describe to text file
    info_path = output_dir / 'eda_info.txt'
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write('== DataFrame info ==\n')
        buffer = StringIO()
        df.info(buf=buffer)
        f.write(buffer.getvalue())
        f.write('\n\n== Describe numeric ==\n')
        f.write(df.describe(include='all').to_string())

    # Missingness summary
    missing = df.isna().sum()
    missing.to_csv(output_dir / 'missingness_summary.csv')

    # Histograms for numeric columns
    numeric = df.select_dtypes(include='number').columns.tolist()
    for col in numeric:
        try:
            plt.figure(figsize=(6,4))
            df[col].hist(bins=50)
            plt.title(f'Histogram: {col}')
            plt.xlabel(col)
            plt.ylabel('count')
            plt.tight_layout()
            plt.savefig(output_dir / f'hist_{col}.png')
            plt.close()
        except Exception as e:
            print('Could not plot', col, e)

    # Boxplot for amount
    if 'amount' in df.columns:
        plt.figure(figsize=(6,3))
        df.boxplot(column=['amount'])
        plt.title('Boxplot: amount')
        plt.tight_layout()
        plt.savefig(output_dir / 'boxplot_amount.png')
        plt.close()

    # Scatter: amount vs is_fraud
    if {'amount', 'is_fraud'}.issubset(df.columns):
        plt.figure(figsize=(6,4))
        plt.scatter(df['amount'].fillna(0), df['is_fraud'], alpha=0.3)
        plt.xlabel('amount')
        plt.ylabel('is_fraud')
        plt.tight_layout()
        plt.savefig(output_dir / 'scatter_amount_isfraud.png')
        plt.close()

    print('EDA outputs written to', output_dir)
