"""
Data Analysis and Visualization Module
======================================

Generates exploratory data analysis figures before training:
- Transaction distribution analysis
- Temporal patterns
- Amount distributions
- Bank and account statistics
- Laundering pattern analysis

Author: Student Research Project
Date: January 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataAnalyzer:
    """
    Exploratory data analysis and visualization for AML dataset.
    """
    
    def __init__(self, data_path: str, figures_dir: str = 'figures/data_analysis'):
        """
        Initialize data analyzer.
        
        Args:
            data_path: Path to cleaned transaction data
            figures_dir: Directory to save figures
        """
        self.data_path = Path(data_path)
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        
        logger.info("=" * 80)
        logger.info("DATA ANALYSIS AND VISUALIZATION")
        logger.info("=" * 80)
    
    def load_data_sample(self, nrows: int = 500000):
        """Load sample of data for visualization."""
        logger.info(f"Loading data sample ({nrows} rows)...")
        df = pd.read_csv(self.data_path, nrows=nrows)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        logger.info(f"Loaded {len(df)} transactions")
        return df
    
    def plot_class_distribution(self, df: pd.DataFrame):
        """Plot distribution of laundering vs legitimate transactions."""
        logger.info("Generating class distribution plot...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        counts = df['is_laundering'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        axes[0].bar(['Legitimate', 'Laundering'], counts.values, color=colors, alpha=0.7, edgecolor='black')
        axes[0].set_ylabel('Number of Transactions', fontsize=12, fontweight='bold')
        axes[0].set_title('Transaction Distribution', fontsize=14, fontweight='bold')
        axes[0].set_yscale('log')
        
        # Add percentage labels
        total = len(df)
        for i, (label, count) in enumerate(zip(['Legitimate', 'Laundering'], counts.values)):
            pct = (count / total) * 100
            axes[0].text(i, count, f'{count:,}\n({pct:.2f}%)', 
                        ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        axes[1].pie(counts.values, labels=['Legitimate', 'Laundering'], 
                   colors=colors, autopct='%1.2f%%', startangle=90,
                   explode=(0, 0.1), shadow=True)
        axes[1].set_title('Class Imbalance', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        save_path = self.figures_dir / 'class_distribution.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def plot_temporal_patterns(self, df: pd.DataFrame):
        """Plot transaction patterns over time."""
        logger.info("Generating temporal pattern plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Transactions per day
        df['date'] = df['timestamp'].dt.date
        daily_counts = df.groupby('date').size()
        axes[0, 0].plot(daily_counts.index, daily_counts.values, marker='o', linewidth=2)
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Number of Transactions')
        axes[0, 0].set_title('Daily Transaction Volume', fontsize=12, fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(alpha=0.3)
        
        # Laundering transactions over time
        laundering_daily = df[df['is_laundering'] == 1].groupby('date').size()
        axes[0, 1].plot(laundering_daily.index, laundering_daily.values, 
                       marker='o', color='red', linewidth=2)
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Laundering Transactions')
        axes[0, 1].set_title('Daily Laundering Activity', fontsize=12, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(alpha=0.3)
        
        # Hourly patterns
        df['hour'] = df['timestamp'].dt.hour
        hourly_counts = df.groupby('hour').size()
        axes[1, 0].bar(hourly_counts.index, hourly_counts.values, color='#3498db', alpha=0.7)
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Number of Transactions')
        axes[1, 0].set_title('Hourly Transaction Pattern', fontsize=12, fontweight='bold')
        axes[1, 0].grid(alpha=0.3)
        
        # Day of week pattern
        df['dayofweek'] = df['timestamp'].dt.dayofweek
        dow_counts = df.groupby('dayofweek').size()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        # Ensure we have data for all days
        all_days = pd.Series(0, index=range(7))
        for day in dow_counts.index:
            all_days[day] = dow_counts[day]
        
        axes[1, 1].bar(range(7), all_days.values, color='#2ecc71', alpha=0.7)
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Number of Transactions')
        axes[1, 1].set_title('Day of Week Pattern', fontsize=12, fontweight='bold')
        axes[1, 1].set_xticks(range(7))
        axes[1, 1].set_xticklabels(days)
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = self.figures_dir / 'temporal_patterns.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def plot_amount_distributions(self, df: pd.DataFrame):
        """Plot transaction amount distributions."""
        logger.info("Generating amount distribution plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Log-scale amount distribution
        legitimate = df[df['is_laundering'] == 0]['amount']
        laundering = df[df['is_laundering'] == 1]['amount']
        
        axes[0, 0].hist(np.log10(legitimate + 1), bins=50, alpha=0.7, 
                       color='#2ecc71', label='Legitimate', edgecolor='black')
        axes[0, 0].hist(np.log10(laundering + 1), bins=50, alpha=0.7, 
                       color='#e74c3c', label='Laundering', edgecolor='black')
        axes[0, 0].set_xlabel('Log10(Amount + 1)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Transaction Amount Distribution (Log Scale)', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Box plot comparison
        data_to_plot = [legitimate.clip(upper=legitimate.quantile(0.99)),
                        laundering.clip(upper=laundering.quantile(0.99))]
        axes[0, 1].boxplot(data_to_plot, labels=['Legitimate', 'Laundering'])
        axes[0, 1].set_ylabel('Amount')
        axes[0, 1].set_title('Amount Comparison (99th percentile)', fontweight='bold')
        axes[0, 1].grid(alpha=0.3)
        
        # Cumulative distribution
        axes[1, 0].hist(legitimate, bins=100, cumulative=True, density=True, 
                       alpha=0.7, color='#2ecc71', label='Legitimate')
        axes[1, 0].hist(laundering, bins=100, cumulative=True, density=True, 
                       alpha=0.7, color='#e74c3c', label='Laundering')
        axes[1, 0].set_xlabel('Amount')
        axes[1, 0].set_ylabel('Cumulative Probability')
        axes[1, 0].set_title('Cumulative Amount Distribution', fontweight='bold')
        axes[1, 0].set_xlim(0, df['amount'].quantile(0.99))
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Statistics table
        stats_data = {
            'Metric': ['Mean', 'Median', 'Std Dev', 'Min', 'Max'],
            'Legitimate': [
                f'${legitimate.mean():,.2f}',
                f'${legitimate.median():,.2f}',
                f'${legitimate.std():,.2f}',
                f'${legitimate.min():,.2f}',
                f'${legitimate.max():,.2f}'
            ],
            'Laundering': [
                f'${laundering.mean():,.2f}',
                f'${laundering.median():,.2f}',
                f'${laundering.std():,.2f}',
                f'${laundering.min():,.2f}',
                f'${laundering.max():,.2f}'
            ]
        }
        axes[1, 1].axis('off')
        table = axes[1, 1].table(cellText=[[stats_data['Metric'][i], 
                                           stats_data['Legitimate'][i],
                                           stats_data['Laundering'][i]] 
                                          for i in range(5)],
                                colLabels=['Metric', 'Legitimate', 'Laundering'],
                                cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        axes[1, 1].set_title('Transaction Amount Statistics', fontweight='bold', pad=20)
        
        plt.tight_layout()
        save_path = self.figures_dir / 'amount_distributions.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def plot_network_statistics(self, df: pd.DataFrame):
        """Plot bank and account network statistics."""
        logger.info("Generating network statistics plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Bank distribution
        bank_counts = df['sender_bank'].value_counts().head(20)
        axes[0, 0].barh(range(len(bank_counts)), bank_counts.values, color='#3498db', alpha=0.7)
        axes[0, 0].set_yticks(range(len(bank_counts)))
        axes[0, 0].set_yticklabels([f'Bank {b}' for b in bank_counts.index], fontsize=8)
        axes[0, 0].set_xlabel('Number of Transactions')
        axes[0, 0].set_title('Top 20 Most Active Banks', fontweight='bold')
        axes[0, 0].grid(alpha=0.3, axis='x')
        
        # Account activity distribution
        sender_activity = df['sender_account'].value_counts()
        axes[0, 1].hist(sender_activity.values, bins=50, color='#9b59b6', 
                       alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Transactions per Account')
        axes[0, 1].set_ylabel('Number of Accounts')
        axes[0, 1].set_title('Account Activity Distribution', fontweight='bold')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(alpha=0.3)
        
        # Cross-bank vs intra-bank
        df['transaction_type'] = df.apply(
            lambda x: 'Intra-bank' if x['sender_bank'] == x['receiver_bank'] else 'Cross-bank', 
            axis=1
        )
        tx_type_counts = df['transaction_type'].value_counts()
        colors = ['#2ecc71', '#f39c12']
        axes[1, 0].pie(tx_type_counts.values, labels=tx_type_counts.index, 
                      colors=colors, autopct='%1.1f%%', startangle=90, shadow=True)
        axes[1, 0].set_title('Intra-bank vs Cross-bank Transactions', fontweight='bold')
        
        # Unique accounts and banks
        stats_text = f"""
Dataset Network Statistics:

Total Transactions: {len(df):,}
Unique Banks: {df['sender_bank'].nunique():,}
Unique Accounts: {len(set(df['sender_account']) | set(df['receiver_account'])):,}

Sender Accounts: {df['sender_account'].nunique():,}
Receiver Accounts: {df['receiver_account'].nunique():,}

Avg Transactions/Bank: {len(df) / df['sender_bank'].nunique():.0f}
Avg Transactions/Account: {len(df) / df['sender_account'].nunique():.1f}

Laundering Rate: {(df['is_laundering'].sum() / len(df) * 100):.3f}%
        """
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                       verticalalignment='center')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        save_path = self.figures_dir / 'network_statistics.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def plot_graph_structure_analysis(self, graphs_path: str = 'graphs'):
        """Analyze and visualize graph structure statistics."""
        logger.info("Generating graph structure analysis...")
        
        import pickle
        graphs_path = Path(graphs_path)
        
        # Load graph data
        node_features = pd.read_csv(graphs_path / 'node_features.csv', index_col='node_id')
        
        with open(graphs_path / 'bank_graphs.pkl', 'rb') as f:
            bank_graphs = pickle.load(f)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Node degree distribution
        degrees = node_features['num_sent'] + node_features['num_received']
        axes[0, 0].hist(degrees[degrees > 0], bins=50, color='#3498db', 
                       alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Node Degree')
        axes[0, 0].set_ylabel('Number of Nodes')
        axes[0, 0].set_title('Node Degree Distribution', fontweight='bold')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(alpha=0.3)
        
        # Bank subgraph sizes
        bank_sizes = [data['num_transactions'] for data in bank_graphs.values()]
        axes[0, 1].hist(bank_sizes, bins=50, color='#e74c3c', alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Transactions per Bank')
        axes[0, 1].set_ylabel('Number of Banks')
        axes[0, 1].set_title('Bank Subgraph Size Distribution', fontweight='bold')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(alpha=0.3)
        
        # Laundering node distribution
        laundering_nodes = node_features[node_features['involved_in_laundering'] == 1]
        axes[1, 0].scatter(laundering_nodes['total_sent'], laundering_nodes['total_received'],
                          alpha=0.5, c='red', s=50)
        axes[1, 0].set_xlabel('Total Sent')
        axes[1, 0].set_ylabel('Total Received')
        axes[1, 0].set_title('Laundering Node Activity', fontweight='bold')
        axes[1, 0].set_xscale('log')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(alpha=0.3)
        
        # Graph statistics table
        stats_text = f"""
Graph Structure Statistics:

Total Nodes: {len(node_features):,}
Total Banks: {len(bank_graphs):,}

Laundering Nodes: {len(laundering_nodes):,}
Legitimate Nodes: {len(node_features) - len(laundering_nodes):,}

Avg Node Degree: {degrees.mean():.2f}
Max Node Degree: {degrees.max():,}

Largest Bank: {max(bank_sizes):,} transactions
Smallest Bank: {min(bank_sizes):,} transactions
Avg Bank Size: {np.mean(bank_sizes):.0f} transactions
        """
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                       verticalalignment='center')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        save_path = self.figures_dir / 'graph_structure.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved to {save_path}")
        plt.close()
    
    def run_full_analysis(self):
        """Run complete data analysis pipeline."""
        logger.info("\nStarting full data analysis pipeline...")
        
        # Load data sample
        df = self.load_data_sample()
        
        # Generate all plots
        self.plot_class_distribution(df)
        self.plot_temporal_patterns(df)
        self.plot_amount_distributions(df)
        self.plot_network_statistics(df)
        
        # Graph structure analysis (if graphs exist)
        if Path('graphs/node_features.csv').exists():
            self.plot_graph_structure_analysis()
        
        logger.info("\n" + "=" * 80)
        logger.info("DATA ANALYSIS COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Figures saved to: {self.figures_dir}")


def main():
    """Main entry point."""
    analyzer = DataAnalyzer('data/data_clean/transactions_clean.csv')
    analyzer.run_full_analysis()


if __name__ == '__main__':
    main()
