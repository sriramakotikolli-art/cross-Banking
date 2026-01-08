"""
Graph Construction Module for AML Detection
============================================

This module constructs transaction graphs from the cleaned dataset.
It creates both a global graph (all banks) and bank-specific subgraphs
for federated learning experiments.

Author: Student Research Project
Date: January 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Union, Any
import pickle
from collections import defaultdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try importing igraph, fallback to networkx if needed
try:
    import igraph as ig
    USE_IGRAPH = True
except ImportError:
    USE_IGRAPH = False

# Import networkx regardless for type hints
try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    nx = None

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GraphConstructor:
    """
    Constructs transaction graphs from cleaned financial data.
    
    This class implements:
    - Global graph construction (all banks combined)
    - Bank-specific subgraph extraction  
    - Node and edge feature engineering
    - Graph serialization for downstream ML models
    """
    
    def __init__(self, data_path: str, output_path: str):
        """
        Initialize graph constructor.
        
        Args:
            data_path: Path to cleaned transactions CSV
            output_path: Directory to save graph objects
        """
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.df = None
        self.global_graph = None
        self.bank_graphs = {}
        
        logger.info(f"Initialized GraphConstructor")
        logger.info(f"Data path: {self.data_path}")
        logger.info(f"Output path: {self.output_path}")
        
        if USE_IGRAPH:
            logger.info("Using igraph for graph construction")
        elif HAS_NETWORKX:
            logger.info("Using networkx for graph construction")
        else:
            raise ImportError("Neither igraph nor networkx is installed. Install with: pip install igraph")
    
    def load_cleaned_data(self) -> pd.DataFrame:
        """
        Load the preprocessed transaction data.
        
        Returns:
            DataFrame with cleaned transactions
        """
        logger.info(f"Loading cleaned data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path, parse_dates=['timestamp'])
        logger.info(f"Loaded {len(self.df):,} transactions")
        return self.df
    
    def create_account_mapping(self) -> Tuple[Dict, Dict]:
        """
        Create bidirectional mapping between accounts and node IDs.
        
        Each unique account (bank_id + account_id) gets a unique integer ID
        for efficient graph representation.
        
        Returns:
            Tuple of (account_to_id, id_to_account) dictionaries
        """
        logger.info("Creating account-to-node mapping...")
        
        # Create unique account identifiers
        sender_accounts = self.df['sender_bank'].astype(str) + '_' + \
                         self.df['sender_account'].astype(str)
        receiver_accounts = self.df['receiver_bank'].astype(str) + '_' + \
                           self.df['receiver_account'].astype(str)
        
        # Get unique accounts
        all_accounts = pd.concat([sender_accounts, receiver_accounts]).unique()
        
        # Create mappings
        account_to_id = {account: idx for idx, account in enumerate(all_accounts)}
        id_to_account = {idx: account for account, idx in account_to_id.items()}
        
        logger.info(f"Created mapping for {len(account_to_id):,} unique accounts")
        
        return account_to_id, id_to_account
    
    def compute_node_features(self, account_to_id: Dict) -> pd.DataFrame:
        """
        Compute node-level features for each account.
        
        Features include:
        - Total amount sent
        - Total amount received
        - Number of outgoing transactions
        - Number of incoming transactions
        - Average transaction amount (in/out)
        - Account activity duration
        - Laundering flag (if account involved in laundering)
        
        Args:
            account_to_id: Mapping from account to node ID
            
        Returns:
            DataFrame with node features indexed by node ID
        """
        logger.info("Computing node-level features...")
        
        # Initialize feature dictionary
        node_features = defaultdict(lambda: {
            'total_sent': 0.0,
            'total_received': 0.0,
            'num_sent': 0,
            'num_received': 0,
            'first_tx': None,
            'last_tx': None,
            'involved_in_laundering': 0
        })
        
        # Aggregate features from transactions
        for _, row in self.df.iterrows():
            sender_id = account_to_id[f"{row['sender_bank']}_{row['sender_account']}"]
            receiver_id = account_to_id[f"{row['receiver_bank']}_{row['receiver_account']}"]
            amount = row['amount']
            timestamp = row['timestamp']
            is_laundering = row['is_laundering']
            
            # Sender features
            node_features[sender_id]['total_sent'] += amount
            node_features[sender_id]['num_sent'] += 1
            if node_features[sender_id]['first_tx'] is None or timestamp < node_features[sender_id]['first_tx']:
                node_features[sender_id]['first_tx'] = timestamp
            if node_features[sender_id]['last_tx'] is None or timestamp > node_features[sender_id]['last_tx']:
                node_features[sender_id]['last_tx'] = timestamp
            if is_laundering:
                node_features[sender_id]['involved_in_laundering'] = 1
            
            # Receiver features
            node_features[receiver_id]['total_received'] += amount
            node_features[receiver_id]['num_received'] += 1
            if node_features[receiver_id]['first_tx'] is None or timestamp < node_features[receiver_id]['first_tx']:
                node_features[receiver_id]['first_tx'] = timestamp
            if node_features[receiver_id]['last_tx'] is None or timestamp > node_features[receiver_id]['last_tx']:
                node_features[receiver_id]['last_tx'] = timestamp
            if is_laundering:
                node_features[receiver_id]['involved_in_laundering'] = 1
        
        # Convert to DataFrame
        node_df = pd.DataFrame.from_dict(node_features, orient='index')
        node_df.index.name = 'node_id'
        
        # Compute derived features
        node_df['avg_sent'] = node_df['total_sent'] / (node_df['num_sent'] + 1e-6)
        node_df['avg_received'] = node_df['total_received'] / (node_df['num_received'] + 1e-6)
        node_df['total_transactions'] = node_df['num_sent'] + node_df['num_received']
        node_df['activity_days'] = (node_df['last_tx'] - node_df['first_tx']).dt.days
        node_df['balance_ratio'] = node_df['total_received'] / (node_df['total_sent'] + 1e-6)
        
        # Drop timestamp columns for ML
        node_df = node_df.drop(columns=['first_tx', 'last_tx'])
        
        logger.info(f"Computed {len(node_df.columns)} features for {len(node_df):,} nodes")
        
        return node_df
    
    def build_global_graph_igraph(self, account_to_id: Dict) -> Any:
        """
        Build global transaction graph using igraph.
        
        Args:
            account_to_id: Account to node ID mapping
            
        Returns:
            igraph.Graph object
        """
        logger.info("Building global graph with igraph...")
        
        # Create edge list
        edges = []
        edge_attributes = {
            'amount': [],
            'timestamp': [],
            'is_laundering': [],
            'payment_type': []
        }
        
        for _, row in self.df.iterrows():
            sender_id = account_to_id[f"{row['sender_bank']}_{row['sender_account']}"]
            receiver_id = account_to_id[f"{row['receiver_bank']}_{row['receiver_account']}"]
            
            edges.append((sender_id, receiver_id))
            edge_attributes['amount'].append(row['amount'])
            edge_attributes['timestamp'].append(row['timestamp'].timestamp())
            edge_attributes['is_laundering'].append(row['is_laundering'])
            edge_attributes['payment_type'].append(row['payment_type'])
        
        # Create graph
        num_nodes = len(account_to_id)
        g = ig.Graph(n=num_nodes, edges=edges, directed=True)
        
        # Add edge attributes
        for attr_name, attr_values in edge_attributes.items():
            g.es[attr_name] = attr_values
        
        logger.info(f"Created graph: {g.vcount():,} nodes, {g.ecount():,} edges")
        
        return g
    
    def build_global_graph_networkx(self, account_to_id: Dict) -> Any:
        """
        Build global transaction graph using networkx (fallback).
        
        Args:
            account_to_id: Account to node ID mapping
            
        Returns:
            networkx.DiGraph object
        """
        logger.info("Building global graph with networkx...")
        
        # Create directed graph
        g = nx.DiGraph()
        
        # Add edges with attributes
        for _, row in self.df.iterrows():
            sender_id = account_to_id[f"{row['sender_bank']}_{row['sender_account']}"]
            receiver_id = account_to_id[f"{row['receiver_bank']}_{row['receiver_account']}"]
            
            g.add_edge(
                sender_id,
                receiver_id,
                amount=row['amount'],
                timestamp=row['timestamp'].timestamp(),
                is_laundering=row['is_laundering'],
                payment_type=row['payment_type']
            )
        
        logger.info(f"Created graph: {g.number_of_nodes():,} nodes, {g.number_of_edges():,} edges")
        
        return g
    
    def extract_bank_subgraphs(self, account_to_id: Dict, id_to_account: Dict) -> Dict:
        """
        Extract individual bank subgraphs from the global graph.
        
        Each bank gets its own graph containing only accounts from that bank
        and transactions between them.
        
        Args:
            account_to_id: Account to node ID mapping
            id_to_account: Node ID to account mapping
            
        Returns:
            Dictionary mapping bank_id to graph object
        """
        logger.info("Extracting bank-specific subgraphs...")
        
        bank_graphs = {}
        unique_banks = self.df['sender_bank'].unique()
        
        for bank_id in unique_banks:
            # Filter transactions for this bank
            bank_df = self.df[
                (self.df['sender_bank'] == bank_id) &
                (self.df['receiver_bank'] == bank_id)
            ].copy()
            
            if len(bank_df) == 0:
                continue
            
            # Create bank-specific account mapping
            bank_accounts = set()
            for _, row in bank_df.iterrows():
                bank_accounts.add(f"{row['sender_bank']}_{row['sender_account']}")
                bank_accounts.add(f"{row['receiver_bank']}_{row['receiver_account']}")
            
            bank_account_to_id = {acc: idx for idx, acc in enumerate(bank_accounts)}
            
            # Build bank graph
            if USE_IGRAPH:
                edges = []
                edge_attrs = {'amount': [], 'timestamp': [], 'is_laundering': []}
                
                for _, row in bank_df.iterrows():
                    sender = f"{row['sender_bank']}_{row['sender_account']}"
                    receiver = f"{row['receiver_bank']}_{row['receiver_account']}"
                    edges.append((bank_account_to_id[sender], bank_account_to_id[receiver]))
                    edge_attrs['amount'].append(row['amount'])
                    edge_attrs['timestamp'].append(row['timestamp'].timestamp())
                    edge_attrs['is_laundering'].append(row['is_laundering'])
                
                bank_graph = ig.Graph(n=len(bank_accounts), edges=edges, directed=True)
                for attr, values in edge_attrs.items():
                    bank_graph.es[attr] = values
            else:
                bank_graph = nx.DiGraph()
                for _, row in bank_df.iterrows():
                    sender = f"{row['sender_bank']}_{row['sender_account']}"
                    receiver = f"{row['receiver_bank']}_{row['receiver_account']}"
                    bank_graph.add_edge(
                        bank_account_to_id[sender],
                        bank_account_to_id[receiver],
                        amount=row['amount'],
                        timestamp=row['timestamp'].timestamp(),
                        is_laundering=row['is_laundering']
                    )
            
            bank_graphs[str(bank_id)] = {
                'graph': bank_graph,
                'account_mapping': bank_account_to_id,
                'num_transactions': len(bank_df)
            }
        
        logger.info(f"Extracted {len(bank_graphs):,} bank subgraphs")
        
        return bank_graphs
    
    def save_graphs(self, global_graph, bank_graphs: Dict, 
                   account_to_id: Dict, id_to_account: Dict, node_features: pd.DataFrame):
        """
        Save all graph objects to disk.
        
        Args:
            global_graph: Global graph object
            bank_graphs: Dictionary of bank-specific graphs
            account_to_id: Account to node ID mapping
            id_to_account: Node ID to account mapping
            node_features: Node feature DataFrame
        """
        logger.info("Saving graph objects...")
        
        # Save global graph
        global_graph_path = self.output_path / 'global_graph.pkl'
        with open(global_graph_path, 'wb') as f:
            pickle.dump(global_graph, f)
        logger.info(f"Saved global graph to {global_graph_path}")
        
        # Save bank graphs
        bank_graphs_path = self.output_path / 'bank_graphs.pkl'
        with open(bank_graphs_path, 'wb') as f:
            pickle.dump(bank_graphs, f)
        logger.info(f"Saved {len(bank_graphs)} bank graphs to {bank_graphs_path}")
        
        # Save mappings
        mappings_path = self.output_path / 'account_mappings.pkl'
        with open(mappings_path, 'wb') as f:
            pickle.dump({'account_to_id': account_to_id, 'id_to_account': id_to_account}, f)
        logger.info(f"Saved account mappings to {mappings_path}")
        
        # Save node features
        features_path = self.output_path / 'node_features.csv'
        node_features.to_csv(features_path)
        logger.info(f"Saved node features to {features_path}")
    
    def run_graph_construction_pipeline(self) -> Tuple:
        """
        Execute the complete graph construction pipeline.
        
        Pipeline steps:
        1. Load cleaned data
        2. Create account mappings
        3. Compute node features
        4. Build global graph
        5. Extract bank subgraphs
        6. Save all graphs
        
        Returns:
            Tuple of (global_graph, bank_graphs, account_to_id, node_features)
        """
        logger.info("Starting graph construction pipeline...")
        start_time = datetime.now()
        
        # Step 1: Load data
        self.load_cleaned_data()
        
        # Step 2: Create mappings
        account_to_id, id_to_account = self.create_account_mapping()
        
        # Step 3: Compute node features
        node_features = self.compute_node_features(account_to_id)
        
        # Step 4: Build global graph
        if USE_IGRAPH:
            global_graph = self.build_global_graph_igraph(account_to_id)
        else:
            global_graph = self.build_global_graph_networkx(account_to_id)
        
        # Step 5: Extract bank subgraphs
        bank_graphs = self.extract_bank_subgraphs(account_to_id, id_to_account)
        
        # Step 6: Save graphs
        self.save_graphs(global_graph, bank_graphs, account_to_id, id_to_account, node_features)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Graph construction completed in {elapsed_time:.2f} seconds")
        
        return global_graph, bank_graphs, account_to_id, node_features


def main():
    """
    Main execution function for graph construction.
    """
    # Define paths
    data_path = 'data/data_clean/transactions_clean.csv'
    output_path = 'graphs'
    
    # Initialize constructor
    constructor = GraphConstructor(data_path, output_path)
    
    # Run pipeline
    global_graph, bank_graphs, account_to_id, node_features = \
        constructor.run_graph_construction_pipeline()
    
    logger.info("Graph construction completed successfully!")
    
    return global_graph, bank_graphs, account_to_id, node_features


if __name__ == "__main__":
    main()
