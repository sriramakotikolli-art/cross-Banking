"""
Data Preprocessing Module for AML Detection
============================================

This module handles the initial data loading, cleaning, and preprocessing steps
for the multi-bank anti-money laundering detection dissertation project.

Author: Student Research Project
Date: January 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles preprocessing of the HI-Small multi-bank transaction dataset.
    
    This class implements the data cleaning pipeline including:
    - Loading large CSV files efficiently
    - Selecting essential columns
    - Removing duplicates and handling missing values
    - Converting data types and standardizing formats
    - Saving cleaned data for downstream analysis
    """
    
    def __init__(self, raw_data_path: str, output_path: str):
        """
        Initialize the preprocessor with file paths.
        
        Args:
            raw_data_path: Path to raw HI-Small_Trans.csv file
            output_path: Directory to save cleaned data
        """
        self.raw_data_path = Path(raw_data_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized DataPreprocessor")
        logger.info(f"Raw data: {self.raw_data_path}")
        logger.info(f"Output directory: {self.output_path}")
    
    def load_data_chunked(self, chunksize: int = 500000) -> pd.DataFrame:
        """
        Load large CSV file in chunks to manage memory efficiently.
        
        For a dataset with ~5M rows, chunked reading prevents memory overflow
        and allows for incremental processing.
        
        Args:
            chunksize: Number of rows per chunk (default: 500,000)
            
        Returns:
            Complete DataFrame with all transactions
        """
        logger.info(f"Loading data in chunks of {chunksize:,} rows...")
        
        chunks = []
        total_rows = 0
        
        try:
            for i, chunk in enumerate(pd.read_csv(self.raw_data_path, chunksize=chunksize)):
                chunks.append(chunk)
                total_rows += len(chunk)
                if (i + 1) % 5 == 0:
                    logger.info(f"Processed {total_rows:,} rows...")
            
            df = pd.concat(chunks, ignore_index=True)
            logger.info(f"Successfully loaded {len(df):,} total transactions")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def select_essential_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Select and rename essential columns for graph construction.
        
        Original columns:
        - Timestamp, From Bank, Account, To Bank, Account, 
          Amount Received, Receiving Currency, Amount Paid, 
          Payment Currency, Payment Format, Is Laundering
        
        Essential columns for this research:
        - Timestamp, sender_bank, sender_account, receiver_bank,
          receiver_account, amount, currency, payment_type, is_laundering
        
        Args:
            df: Raw DataFrame
            
        Returns:
            DataFrame with selected and renamed columns
        """
        logger.info("Selecting essential columns...")
        
        # Map to new column names
        column_mapping = {
            'Timestamp': 'timestamp',
            'From Bank': 'sender_bank',
            'Account': 'sender_account',
            'To Bank': 'receiver_bank',
            'Account.1': 'receiver_account',  # Second 'Account' column
            'Amount Received': 'amount_received',
            'Receiving Currency': 'receiving_currency',
            'Amount Paid': 'amount_paid',
            'Payment Currency': 'payment_currency',
            'Payment Format': 'payment_type',
            'Is Laundering': 'is_laundering'
        }
        
        # Handle potential column name variations
        actual_columns = df.columns.tolist()
        if 'Account.1' not in actual_columns:
            # Find the second Account column by position
            account_indices = [i for i, col in enumerate(actual_columns) if 'Account' in col]
            if len(account_indices) >= 2:
                actual_columns[account_indices[1]] = 'Account.1'
                df.columns = actual_columns
        
        # Select columns
        try:
            df_selected = df.rename(columns=column_mapping)
            
            # Keep essential columns
            essential_cols = [
                'timestamp', 'sender_bank', 'sender_account',
                'receiver_bank', 'receiver_account', 'amount_paid',
                'payment_currency', 'payment_type', 'is_laundering'
            ]
            
            df_clean = df_selected[essential_cols].copy()
            
            # Rename amount_paid to amount for simplicity
            df_clean.rename(columns={
                'amount_paid': 'amount',
                'payment_currency': 'currency'
            }, inplace=True)
            
            logger.info(f"Selected {len(df_clean.columns)} essential columns")
            logger.info(f"Columns: {list(df_clean.columns)}")
            
            return df_clean
            
        except Exception as e:
            logger.error(f"Error selecting columns: {str(e)}")
            logger.info(f"Available columns: {actual_columns}")
            raise
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify and handle missing values appropriately.
        
        Strategy:
        - Drop rows with missing critical fields (accounts, banks, labels)
        - Fill missing amounts with 0 (may indicate failed transactions)
        - Drop rows with missing timestamps
        
        Args:
            df: DataFrame to clean
            
        Returns:
            DataFrame with missing values handled
        """
        logger.info("Handling missing values...")
        
        initial_rows = len(df)
        
        # Check missing values
        missing_summary = df.isnull().sum()
        logger.info(f"Missing values per column:\n{missing_summary[missing_summary > 0]}")
        
        # Drop rows with missing critical fields
        critical_fields = [
            'sender_bank', 'sender_account', 'receiver_bank', 
            'receiver_account', 'timestamp', 'is_laundering'
        ]
        
        df_clean = df.dropna(subset=critical_fields).copy()
        
        # Fill missing amounts with 0
        if 'amount' in df_clean.columns:
            df_clean['amount'].fillna(0, inplace=True)
        
        rows_dropped = initial_rows - len(df_clean)
        logger.info(f"Dropped {rows_dropped:,} rows ({rows_dropped/initial_rows*100:.2f}%)")
        logger.info(f"Remaining transactions: {len(df_clean):,}")
        
        return df_clean
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate transactions.
        
        A transaction is considered duplicate if it has identical:
        - Timestamp, sender, receiver, amount, payment type
        
        Args:
            df: DataFrame to deduplicate
            
        Returns:
            DataFrame with duplicates removed
        """
        logger.info("Removing duplicate transactions...")
        
        initial_rows = len(df)
        
        # Define columns that uniquely identify a transaction
        duplicate_cols = [
            'timestamp', 'sender_bank', 'sender_account',
            'receiver_bank', 'receiver_account', 'amount'
        ]
        
        df_clean = df.drop_duplicates(subset=duplicate_cols, keep='first').copy()
        
        duplicates_removed = initial_rows - len(df_clean)
        logger.info(f"Removed {duplicates_removed:,} duplicates ({duplicates_removed/initial_rows*100:.2f}%)")
        logger.info(f"Unique transactions: {len(df_clean):,}")
        
        return df_clean
    
    def convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert columns to appropriate data types and standardize formats.
        
        Conversions:
        - timestamp: string -> datetime
        - amount: string/float -> float
        - is_laundering: int -> int (0/1)
        - categorical fields: string (stripped and lowercased)
        
        Args:
            df: DataFrame to convert
            
        Returns:
            DataFrame with correct data types
        """
        logger.info("Converting data types...")
        
        df_clean = df.copy()
        
        # Convert timestamp
        try:
            df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'], 
                                                   format='%Y/%m/%d %H:%M')
            logger.info("Successfully converted timestamps to datetime")
        except Exception as e:
            logger.warning(f"Timestamp conversion issue: {str(e)}")
            df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'], 
                                                   infer_datetime_format=True)
        
        # Convert amount to float
        if df_clean['amount'].dtype == 'object':
            df_clean['amount'] = df_clean['amount'].str.replace(',', '').astype(float)
        else:
            df_clean['amount'] = df_clean['amount'].astype(float)
        
        # Ensure is_laundering is integer
        df_clean['is_laundering'] = df_clean['is_laundering'].astype(int)
        
        # Standardize string columns
        string_cols = ['sender_bank', 'receiver_bank', 'currency', 'payment_type']
        for col in string_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.strip()
        
        logger.info("Data type conversion completed")
        logger.info(f"Data types:\n{df_clean.dtypes}")
        
        return df_clean
    
    def generate_summary_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics for the cleaned dataset.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            Dictionary containing summary statistics
        """
        logger.info("Generating summary statistics...")
        
        stats = {
            'total_transactions': len(df),
            'unique_banks': df['sender_bank'].nunique() + df['receiver_bank'].nunique(),
            'unique_sender_banks': df['sender_bank'].nunique(),
            'unique_receiver_banks': df['receiver_bank'].nunique(),
            'unique_accounts': len(set(df['sender_account'].unique()) | 
                                 set(df['receiver_account'].unique())),
            'laundering_transactions': df['is_laundering'].sum(),
            'legitimate_transactions': (df['is_laundering'] == 0).sum(),
            'laundering_ratio': df['is_laundering'].mean(),
            'date_range': (df['timestamp'].min(), df['timestamp'].max()),
            'amount_stats': {
                'min': df['amount'].min(),
                'max': df['amount'].max(),
                'mean': df['amount'].mean(),
                'median': df['amount'].median()
            },
            'currencies': df['currency'].value_counts().to_dict(),
            'payment_types': df['payment_type'].value_counts().to_dict()
        }
        
        # Log summary
        logger.info("=" * 60)
        logger.info("DATASET SUMMARY STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Total transactions: {stats['total_transactions']:,}")
        logger.info(f"Unique banks: {stats['unique_sender_banks']:,}")
        logger.info(f"Unique accounts: {stats['unique_accounts']:,}")
        logger.info(f"Laundering transactions: {stats['laundering_transactions']:,} "
                   f"({stats['laundering_ratio']*100:.2f}%)")
        logger.info(f"Legitimate transactions: {stats['legitimate_transactions']:,}")
        logger.info(f"Date range: {stats['date_range'][0]} to {stats['date_range'][1]}")
        logger.info(f"Amount range: ${stats['amount_stats']['min']:.2f} to "
                   f"${stats['amount_stats']['max']:.2f}")
        logger.info("=" * 60)
        
        return stats
    
    def save_cleaned_data(self, df: pd.DataFrame, filename: str = 'transactions_clean.csv'):
        """
        Save cleaned dataset to CSV file.
        
        Args:
            df: Cleaned DataFrame
            filename: Output filename
        """
        output_file = self.output_path / filename
        logger.info(f"Saving cleaned data to {output_file}...")
        
        df.to_csv(output_file, index=False)
        
        file_size_mb = output_file.stat().st_size / (1024 * 1024)
        logger.info(f"Saved {len(df):,} transactions ({file_size_mb:.2f} MB)")
    
    def run_preprocessing_pipeline(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Execute the complete preprocessing pipeline.
        
        Pipeline steps:
        1. Load data in chunks
        2. Select essential columns
        3. Handle missing values
        4. Remove duplicates
        5. Convert data types
        6. Generate statistics
        7. Save cleaned data
        
        Returns:
            Tuple of (cleaned DataFrame, summary statistics)
        """
        logger.info("Starting preprocessing pipeline...")
        start_time = datetime.now()
        
        # Step 1: Load data
        df = self.load_data_chunked()
        
        # Step 2: Select columns
        df = self.select_essential_columns(df)
        
        # Step 3: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 4: Remove duplicates
        df = self.remove_duplicates(df)
        
        # Step 5: Convert data types
        df = self.convert_data_types(df)
        
        # Step 6: Generate statistics
        stats = self.generate_summary_statistics(df)
        
        # Step 7: Save cleaned data
        self.save_cleaned_data(df)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Preprocessing completed in {elapsed_time:.2f} seconds")
        
        return df, stats


def main():
    """
    Main execution function for data preprocessing.
    
    This function can be run standalone to preprocess the raw dataset.
    """
    # Define paths
    raw_data_path = 'data/raw_data/HI-Small_Trans.csv'
    output_path = 'data/data_clean'
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(raw_data_path, output_path)
    
    # Run pipeline
    df_clean, stats = preprocessor.run_preprocessing_pipeline()
    
    logger.info("Data preprocessing completed successfully!")
    
    return df_clean, stats


if __name__ == "__main__":
    df_clean, stats = main()
