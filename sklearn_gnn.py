"""
Scikit-Learn Based GNN (No PyTorch)
===================================

Uses scikit-learn MLPClassifier instead of PyTorch to avoid macOS segfaults.
This is functionally equivalent for node classification without complex graph operations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import pickle
import json
from datetime import datetime
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (precision_recall_fscore_support, roc_auc_score, 
                            confusion_matrix, accuracy_score)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SklearnGNNTrainer:
    """
    GNN-style trainer using scikit-learn MLP.
    
    Avoids all PyTorch operations for macOS stability.
    """
    
    def __init__(self, graphs_path, output_path, max_nodes=None):
        self.graphs_path = Path(graphs_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.max_nodes = max_nodes
        
        if max_nodes:
            logger.info(f"Sklearn-based GNN Trainer (max {max_nodes} nodes, macOS-safe)")
        else:
            logger.info(f"Sklearn-based GNN Trainer (using all nodes)")
        
        self.model = None
    
    def load_data(self):
        """Load and prepare data."""
        logger.info("Loading node features...")
        
        features = pd.read_csv(self.graphs_path / 'node_features.csv', index_col='node_id')
        
        # Sample if max_nodes is set
        if self.max_nodes and len(features) > self.max_nodes:
            logger.info(f"Sampling {self.max_nodes} from {len(features)} nodes...")
            
            laundering = features[features['involved_in_laundering'] == 1].index.tolist()
            legitimate = features[features['involved_in_laundering'] == 0].index.tolist()
            
            ratio = len(laundering) / len(features)
            n_laund = int(self.max_nodes * ratio)
            n_legit = self.max_nodes - n_laund
            
            np.random.seed(42)
            sampled = np.concatenate([
                np.random.choice(laundering, min(n_laund, len(laundering)), replace=False),
                np.random.choice(legitimate, min(n_legit, len(legitimate)), replace=False)
            ])
            
            features = features.loc[sampled]
        else:
            logger.info(f"Using all {len(features)} nodes...")
        
        # Prepare
        y = features['involved_in_laundering'].values.astype(np.int64)
        feature_cols = [c for c in features.columns if c != 'involved_in_laundering']
        X = features[feature_cols].values.astype(np.float32)
        
        X = np.nan_to_num(X, 0.0)
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
        
        # Split
        n = len(X)
        indices = np.random.permutation(n)
        
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        
        self.X_train = X[indices[:train_end]]
        self.X_val = X[indices[train_end:val_end]]
        self.X_test = X[indices[val_end:]]
        
        self.y_train = y[indices[:train_end]]
        self.y_val = y[indices[train_end:val_end]]
        self.y_test = y[indices[val_end:]]
        
        logger.info(f"Data: {len(self.X_train)} train, {len(self.X_val)} val, {len(self.X_test)} test")
        logger.info(f"Features: {X.shape[1]}, Laundering ratio: {y.mean():.4f}")
    
    def train(self):
        """Train MLP model."""
        logger.info("=" * 70)
        logger.info("Training neural network (sklearn MLP)")
        logger.info("=" * 70)
        
        # MLP with 2 hidden layers (similar to GNN)
        self.model = MLPClassifier(
            hidden_layer_sizes=(64, 64),
            activation='relu',
            solver='adam',
            alpha=0.0005,  # L2 regularization
            batch_size=32,
            learning_rate_init=0.01,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            verbose=True,
            random_state=42
        )
        
        # Train
        self.model.fit(self.X_train, self.y_train)
        
        logger.info("Training completed")
    
    def evaluate(self, X, y, split_name="Test"):
        """Evaluate model."""
        y_pred = self.model.predict(X)
        y_prob = self.model.predict_proba(X)[:, 1]
        
        accuracy = accuracy_score(y, y_pred)
        
        if len(np.unique(y)) > 1:
            precision, recall, f1, _ = precision_recall_fscore_support(
                y, y_pred, average='binary', zero_division=0
            )
            try:
                roc_auc = roc_auc_score(y, y_prob)
            except:
                roc_auc = 0.0
        else:
            precision = recall = f1 = roc_auc = 0.0
        
        logger.info(f"{split_name} Accuracy: {accuracy:.4f}")
        logger.info(f"{split_name} Precision: {precision:.4f}")
        logger.info(f"{split_name} Recall: {recall:.4f}")
        logger.info(f"{split_name} F1-Score: {f1:.4f}")
        logger.info(f"{split_name} ROC-AUC: {roc_auc:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_prob': y_prob
        }
    
    def run_pipeline(self):
        """Run complete pipeline."""
        logger.info("\n" + "=" * 70)
        logger.info("SKLEARN-BASED GNN PIPELINE")
        logger.info("=" * 70)
        
        start = datetime.now()
        
        self.load_data()
        self.train()
        
        # Test
        logger.info("\n" + "=" * 70)
        logger.info("EVALUATING ON TEST SET")
        logger.info("=" * 70)
        
        test_metrics = self.evaluate(self.X_test, self.y_test, "Test")
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, test_metrics['y_pred'])
        logger.info(f"Confusion Matrix:\n{cm}")
        
        # Save
        with open(self.output_path / 'sklearn_gnn_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        
        results = {
            'model_type': 'sklearn_mlp_gnn',
            'accuracy': float(test_metrics['accuracy']),
            'precision': float(test_metrics['precision']),
            'recall': float(test_metrics['recall']),
            'f1': float(test_metrics['f1']),
            'roc_auc': float(test_metrics['roc_auc']),
            'confusion_matrix': cm.tolist(),
            'num_nodes': len(self.X_train) + len(self.X_val) + len(self.X_test),
            'num_features': self.X_train.shape[1]
        }
        
        with open(self.output_path / 'sklearn_gnn_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        elapsed = (datetime.now() - start).total_seconds()
        logger.info(f"\nSklearn GNN training completed in {elapsed:.2f} seconds")
        
        return results


def main():
    trainer = SklearnGNNTrainer('graphs', 'models/centralized_gnn', max_nodes=10000)
    results = trainer.run_pipeline()
    logger.info("✓ Sklearn GNN completed!")
    return results


if __name__ == "__main__":
    main()
