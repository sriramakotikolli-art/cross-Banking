"""
Federated Learning with Scikit-Learn (macOS Compatible)
=======================================================

Privacy-preserving federated learning across banks using sklearn MLPClassifier
instead of PyTorch to avoid macOS segfaults.

Key Innovation:
- Each bank trains locally on its transaction subgraph features
- Only model weights (numpy arrays) are shared, no raw data
- Weighted Federated Averaging aggregates local updates
- Communication costs and convergence tracked

Author: Student Research Project
Date: January 2026
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import pickle
import json
from datetime import datetime
from typing import Dict, List, Tuple
import copy
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score,
                            confusion_matrix, accuracy_score, classification_report)

# Suppress convergence warnings (expected with max_iter=1)
warnings.filterwarnings('ignore', category=Warning, module='sklearn')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SklearnBankClient:
    """
    Represents a single bank in the federated learning system.
    
    Each bank:
    - Maintains its local transaction features (graph-derived)
    - Trains sklearn MLP model locally
    - Sends only model weights to central server
    - Never shares raw transaction data
    """
    
    def __init__(self, bank_id: str, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray):
        """
        Initialize bank client.
        
        Args:
            bank_id: Unique bank identifier
            X_train: Training features (graph-derived node features)
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
        """
        self.bank_id = bank_id
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.num_samples = len(X_train)
        
        # Local model (will be initialized from global model)
        self.model = None
        
        logger.debug(f"Bank {bank_id}: {self.num_samples} training samples, "
                    f"laundering ratio: {y_train.mean():.4f}")
    
    def set_weights(self, coefs: List[np.ndarray], intercepts: List[np.ndarray]):
        """
        Receive global model weights from server.
        
        Args:
            coefs: List of weight matrices for each layer
            intercepts: List of bias vectors for each layer
        """
        if self.model is None:
            # Initialize model with same architecture
            self.model = MLPClassifier(
                hidden_layer_sizes=(64, 64),
                activation='relu',
                solver='adam',
                max_iter=1,  # We control iterations manually
                warm_start=True,
                random_state=42
            )
            # Fit once to initialize with both classes
            # Use a small sample that includes both classes if available
            init_size = min(20, len(self.X_train))
            # Ensure we have at least one of each class if possible
            if np.sum(self.y_train) > 0:  # Has laundering samples
                # Get indices of both classes
                launder_idx = np.where(self.y_train == 1)[0]
                legit_idx = np.where(self.y_train == 0)[0]
                # Sample a few of each if available
                sample_idx = []
                if len(launder_idx) > 0:
                    sample_idx.extend(launder_idx[:min(2, len(launder_idx))])
                if len(legit_idx) > 0:
                    sample_idx.extend(legit_idx[:min(init_size - len(sample_idx), len(legit_idx))])
                self.model.fit(self.X_train[sample_idx], self.y_train[sample_idx])
            else:
                # Only legitimate transactions - fit with dummy labels to force both classes
                X_init = self.X_train[:init_size]
                y_init = np.zeros(init_size, dtype=int)
                y_init[0] = 1  # Force at least one positive class
                self.model.fit(X_init, y_init)
        
        # Set weights
        self.model.coefs_ = [c.copy() for c in coefs]
        self.model.intercepts_ = [i.copy() for i in intercepts]
    
    def get_weights(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Get local model weights to send to server.
        
        Returns:
            Tuple of (coefs, intercepts)
        """
        return (
            [c.copy() for c in self.model.coefs_],
            [i.copy() for i in self.model.intercepts_]
        )
    
    def train_local(self, epochs: int = 5) -> Dict:
        """
        Train model locally on bank's private data.
        
        Args:
            epochs: Number of local training epochs
            
        Returns:
            Training metrics dict
        """
        for epoch in range(epochs):
            self.model.fit(self.X_train, self.y_train)
        
        # Evaluate on local validation set
        y_pred_proba = self.model.predict_proba(self.X_val)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_val, y_pred, average='binary', zero_division=0
        )
        
        try:
            auc = roc_auc_score(self.y_val, y_pred_proba)
        except:
            auc = 0.5
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'num_samples': self.num_samples
        }


class SklearnFederatedServer:
    """
    Central server for federated learning.
    
    Responsibilities:
    - Maintain global model
    - Aggregate client updates using weighted FedAvg
    - Track communication costs
    - Coordinate training rounds
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        """
        Initialize federated server.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden layer dimension
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Initialize global model
        self.global_model = MLPClassifier(
            hidden_layer_sizes=(hidden_dim, hidden_dim),
            activation='relu',
            solver='adam',
            max_iter=1,
            warm_start=True,
            random_state=42
        )
        
        # Initialize with dummy data that includes both classes
        dummy_X = np.random.randn(10, input_dim)
        dummy_y = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0])  # Mix of both classes
        self.global_model.fit(dummy_X, dummy_y)
        
        # Communication tracking
        self.total_bytes_sent = 0
        self.total_bytes_received = 0
        
        logger.info(f"Initialized federated server with {input_dim}D input, {hidden_dim}D hidden")
    
    def get_global_weights(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Get current global model weights."""
        return (
            [c.copy() for c in self.global_model.coefs_],
            [i.copy() for i in self.global_model.intercepts_]
        )
    
    def aggregate_weights(self, client_weights: List[Tuple[List[np.ndarray], List[np.ndarray]]],
                         client_sizes: List[int]) -> None:
        """
        Aggregate client model updates using weighted FedAvg.
        
        Args:
            client_weights: List of (coefs, intercepts) from each client
            client_sizes: Number of training samples per client
        """
        total_samples = sum(client_sizes)
        
        # Initialize aggregated weights
        num_layers = len(client_weights[0][0])
        aggregated_coefs = [np.zeros_like(self.global_model.coefs_[i]) for i in range(num_layers)]
        aggregated_intercepts = [np.zeros_like(self.global_model.intercepts_[i]) for i in range(num_layers)]
        
        # Weighted average
        for (coefs, intercepts), size in zip(client_weights, client_sizes):
            weight = size / total_samples
            
            for i in range(num_layers):
                aggregated_coefs[i] += weight * coefs[i]
                aggregated_intercepts[i] += weight * intercepts[i]
        
        # Update global model
        self.global_model.coefs_ = aggregated_coefs
        self.global_model.intercepts_ = aggregated_intercepts
        
        # Track communication (approximate)
        bytes_per_client = sum([c.nbytes for c in aggregated_coefs]) + \
                          sum([i.nbytes for i in aggregated_intercepts])
        self.total_bytes_sent += bytes_per_client * len(client_weights)
        self.total_bytes_received += bytes_per_client * len(client_weights)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate global model on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Evaluation metrics dict
        """
        y_pred_proba = self.global_model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='binary', zero_division=0
        )
        
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
        except:
            auc = 0.5
        
        accuracy = accuracy_score(y_test, y_pred)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'accuracy': accuracy,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }


class SklearnFederatedTrainer:
    """
    Orchestrates federated learning across multiple banks.
    
    Main dissertation contribution: privacy-preserving collaborative learning.
    """
    
    def __init__(self, graphs_path: str, output_path: str, num_rounds: int = 50,
                 local_epochs: int = 5, min_samples_per_bank: int = 100,
                 max_banks: int = None):
        """
        Initialize federated trainer.
        
        Args:
            graphs_path: Path to saved graphs
            output_path: Path to save results
            num_rounds: Number of federated rounds
            local_epochs: Epochs per local training round
            min_samples_per_bank: Minimum samples required per bank
            max_banks: Maximum number of banks to use (None = use all eligible)
        """
        self.graphs_path = Path(graphs_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.min_samples_per_bank = min_samples_per_bank
        self.max_banks = max_banks
        
        self.clients = []
        self.server = None
        self.X_test = None
        self.y_test = None
        
        logger.info("=" * 80)
        logger.info("SKLEARN FEDERATED LEARNING TRAINER (macOS Compatible)")
        logger.info("=" * 80)
        logger.info(f"Federated rounds: {num_rounds}")
        logger.info(f"Local epochs: {local_epochs}")
        logger.info(f"Max banks: {max_banks if max_banks else 'all eligible'}")
    
    def load_data(self):
        """Load node features and prepare bank clients."""
        logger.info("Loading graph data...")
        
        # Load node features
        node_features = pd.read_csv(self.graphs_path / 'node_features.csv', index_col='node_id')
        
        # Load bank subgraphs to get bank assignments
        with open(self.graphs_path / 'bank_graphs.pkl', 'rb') as f:
            bank_graphs = pickle.load(f)
        
        # Load account mappings
        with open(self.graphs_path / 'account_mappings.pkl', 'rb') as f:
            account_mappings = pickle.load(f)
        
        logger.info(f"Total nodes: {len(node_features)}, Total banks: {len(bank_graphs)}")
        
        # Prepare features
        y = node_features['involved_in_laundering'].values.astype(np.int64)
        feature_cols = [c for c in node_features.columns if c != 'involved_in_laundering']
        X = node_features[feature_cols].values.astype(np.float32)
        
        # Normalize
        X = np.nan_to_num(X, 0.0)
        self.feature_mean = X.mean(axis=0)
        self.feature_std = X.std(axis=0) + 1e-6
        X = (X - self.feature_mean) / self.feature_std
        
        # Create global test set (15% of all data)
        n_total = len(X)
        indices = np.random.permutation(n_total)
        test_size = int(0.15 * n_total)
        test_indices = indices[:test_size]
        train_val_indices = indices[test_size:]
        
        self.X_test = X[test_indices]
        self.y_test = y[test_indices]
        
        logger.info(f"Global test set: {len(self.X_test)} samples")
        
        # Create bank clients from remaining data
        # Map nodes to banks
        node_to_bank = {}
        for bank_id, bank_data in bank_graphs.items():
            for node_id in bank_data['account_mapping'].values():
                node_to_bank[node_id] = bank_id
        
        # Group training data by bank
        bank_data = {}
        for idx in train_val_indices:
            node_id = node_features.index[idx]
            bank_id = node_to_bank.get(node_id)
            
            if bank_id is not None:
                if bank_id not in bank_data:
                    bank_data[bank_id] = {'X': [], 'y': []}
                bank_data[bank_id]['X'].append(X[idx])
                bank_data[bank_id]['y'].append(y[idx])
        
        # Filter banks by minimum samples and select top banks
        valid_banks = {
            bank_id: data for bank_id, data in bank_data.items()
            if len(data['X']) >= self.min_samples_per_bank
        }
        
        # Sort by number of samples and take top banks (or all if max_banks is None)
        sorted_banks = sorted(valid_banks.items(), key=lambda x: len(x[1]['X']), reverse=True)
        if self.max_banks:
            selected_banks = sorted_banks[:self.max_banks]
        else:
            selected_banks = sorted_banks
        
        logger.info(f"Selected {len(selected_banks)} banks (from {len(valid_banks)} valid banks)")
        
        # Create clients
        for bank_id, data in selected_banks:
            X_bank = np.array(data['X'])
            y_bank = np.array(data['y'])
            
            # Split into train/val
            n = len(X_bank)
            train_size = int(0.85 * n)
            
            X_train = X_bank[:train_size]
            y_train = y_bank[:train_size]
            X_val = X_bank[train_size:]
            y_val = y_bank[train_size:]
            
            client = SklearnBankClient(str(bank_id), X_train, y_train, X_val, y_val)
            self.clients.append(client)
        
        logger.info(f"Created {len(self.clients)} bank clients")
        
        # Initialize server
        input_dim = X.shape[1]
        self.server = SklearnFederatedServer(input_dim)
    
    def train_federated(self):
        """Execute federated learning rounds."""
        logger.info("\n" + "=" * 80)
        logger.info("STARTING FEDERATED TRAINING")
        logger.info("=" * 80)
        
        history = {
            'rounds': [],
            'test_f1': [],
            'test_auc': [],
            'test_precision': [],
            'test_recall': [],
            'avg_local_f1': [],
            'communication_mb': []
        }
        
        for round_num in range(self.num_rounds):
            logger.info(f"\n{'='*60}")
            logger.info(f"ROUND {round_num + 1}/{self.num_rounds}")
            logger.info(f"{'='*60}")
            
            # Distribute global model to clients
            global_weights = self.server.get_global_weights()
            
            # Local training
            client_weights = []
            client_sizes = []
            local_metrics = []
            
            for client in self.clients:
                client.set_weights(*global_weights)
                metrics = client.train_local(self.local_epochs)
                local_metrics.append(metrics)
                
                weights = client.get_weights()
                client_weights.append(weights)
                client_sizes.append(client.num_samples)
            
            # Aggregate updates
            self.server.aggregate_weights(client_weights, client_sizes)
            
            # Evaluate global model
            test_metrics = self.server.evaluate(self.X_test, self.y_test)
            
            # Compute average local metrics
            avg_local_f1 = np.mean([m['f1'] for m in local_metrics])
            
            # Track communication
            comm_mb = self.server.total_bytes_sent / (1024 * 1024)
            
            # Log progress
            logger.info(f"Global Test - F1: {test_metrics['f1']:.4f}, AUC: {test_metrics['auc']:.4f}, "
                       f"Precision: {test_metrics['precision']:.4f}, Recall: {test_metrics['recall']:.4f}")
            logger.info(f"Avg Local F1: {avg_local_f1:.4f}")
            logger.info(f"Communication: {comm_mb:.2f} MB total")
            
            # Record history
            history['rounds'].append(round_num + 1)
            history['test_f1'].append(float(test_metrics['f1']))
            history['test_auc'].append(float(test_metrics['auc']))
            history['test_precision'].append(float(test_metrics['precision']))
            history['test_recall'].append(float(test_metrics['recall']))
            history['avg_local_f1'].append(float(avg_local_f1))
            history['communication_mb'].append(float(comm_mb))
        
        logger.info("\n" + "=" * 80)
        logger.info("FEDERATED TRAINING COMPLETE")
        logger.info("=" * 80)
        
        return history
    
    def save_results(self, history: Dict):
        """Save training results and model."""
        # Final evaluation
        final_metrics = self.server.evaluate(self.X_test, self.y_test)
        
        results = {
            'final_metrics': final_metrics,
            'training_history': history,
            'config': {
                'num_rounds': self.num_rounds,
                'local_epochs': self.local_epochs,
                'num_banks': len(self.clients),
                'total_communication_mb': history['communication_mb'][-1]
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Save results
        results_path = self.output_path / 'sklearn_federated_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {results_path}")
        
        # Save model
        model_path = self.output_path / 'sklearn_federated_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.server.global_model, f)
        logger.info(f"Model saved to {model_path}")
        
        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("FINAL RESULTS SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Test F1-Score: {final_metrics['f1']:.4f}")
        logger.info(f"Test ROC-AUC: {final_metrics['auc']:.4f}")
        logger.info(f"Test Precision: {final_metrics['precision']:.4f}")
        logger.info(f"Test Recall: {final_metrics['recall']:.4f}")
        logger.info(f"Number of Banks: {len(self.clients)}")
        logger.info(f"Total Communication: {history['communication_mb'][-1]:.2f} MB")
        logger.info("=" * 80)
    
    def run_federated_pipeline(self):
        """Execute complete federated learning pipeline."""
        self.load_data()
        history = self.train_federated()
        self.save_results(history)
        return history


def main():
    """Main entry point for sklearn federated training."""
    trainer = SklearnFederatedTrainer(
        graphs_path='graphs',
        output_path='models/federated_gnn',
        num_rounds=50,
        local_epochs=5,
        max_banks=100
    )
    
    trainer.run_federated_pipeline()


if __name__ == '__main__':
    main()
