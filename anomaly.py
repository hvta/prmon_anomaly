import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from sklearn.ensemble import IsolationForest


def main():
    parser = argparse.ArgumentParser(description='prmon Anomaly Detection Tool')
    parser.add_argument('-i', '--input', required=True, help='Path to prmon input file as txt')
    parser.add_argument('-a', '--algo', choices=['zscore', 'iforest'], default='zscore', help='Algorithm to use')
    parser.add_argument('-m', '--metric', choices=['pss', 'rss', 'vmem'],default="pss", help='Metric to analyze')
    parser.add_argument('-o', '--output', default='plot.png', help='Output file for the plot')
    
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input, sep='\t')
    except Exception as e:
        print(f'Error reading file: {e}')
        return
    
    scale = 1024 * 1024  # KB to GB conversion

    if args.algo == 'zscore':
        mean = df[args.metric].mean()
        std = df[args.metric].std()
        threshold = 2
        df['z_score'] = (df[args.metric] - mean) / std
        df['anomaly'] = df['z_score'].abs() > threshold

        anomalies = df[df['anomaly'] == True]
        print(f"Detected {len(anomalies)} anomalies:")
        print(anomalies[[args.metric, 'z_score']])

    elif args.algo == 'iforest':
        iso = IsolationForest(contamination=0.05, random_state=42)
        # Isolation Forest returns -1 for anomalies
        df['anomaly'] = iso.fit_predict(df[[args.metric]]) == -1

        anomalies = df[df['anomaly'] == True]
        print(f"Detected {len(anomalies)} anomalies:")
        print(anomalies[[args.metric]])

    plt.ticklabel_format(style='plain', axis='y')
    plt.plot(df['wtime'], df[args.metric] / scale, label=args.metric)

    anoms = df[df['anomaly']]

    plt.scatter(anoms['wtime'], anoms[args.metric] / scale, color='red', label='Anomaly')

    plt.xlabel('Time')
    plt.ylabel(f'{args.metric.upper()} (GB)')
    plt.legend()
    plt.savefig(args.output)
    plt.show()


if __name__ == '__main__':
    main()
