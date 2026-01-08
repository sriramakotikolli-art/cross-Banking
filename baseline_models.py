"""
Baseline Machine Learning Models for AML Detection
==================================================

This module implements classical ML baselines for comparison with GNN approaches.
Models include Logistic Regression, Random Forest, and XGBoost trained on
graph-derived features.

Author: Student Research Project
Date: January 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Tuple
import pickle
import json
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, precision_recall_fscore_support)

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logging.warning("XGBoost not installed, skipping XGBoost baseline")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaselineModels:
    """
    Implements classical ML baselines for AML detection.
    
    This class trains multiple baseline models on tabular features derived
    from the transaction graph for performance comparison with GNN models.
    """
    
    def __init__(self, features_path: str, labels_path: str, output_path: str):
        """
        Initialize baseline models trainer.
        
        Args:
            features_path: Path to node features CSV
            labels_path: Path to cleaned transactions CSV (for labels)
            output_path: Directory to save models and results
        """
        self.features_path = Path(features_path)
        self.labels_path = Path(labels_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        
        logger.info(f"Initialized BaselineModels")
    
    def load_and_prepare_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load features and labels, prepare for training.
        
        Returns:
            Tuple of (X, y) arrays
        """
        logger.info("Loading features and labels...")
        
        # Load node features
        node_features = pd.read_csv(self.features_path, index_col='node_id')
        
        # For simplicity, use involved_in_laundering as target
        # In practice, this would be derived from transaction-level labels
        y = node_features['involved_in_laundering'].values
        X = node_features.drop(columns=['involved_in_laundering']).values
        
        logger.info(f"Loaded {X.shape[0]:,} samples with {X.shape[1]} features")
        logger.info(f"Class distribution: {np.sum(y)} laundering, {len(y) - np.sum(y)} legitimate")
        
        return X, y
    
    def create_train_test_split(self, X: np.ndarray, y: np.ndarray, 
                                test_size: float = 0.3) -> Tuple:
        """
        Create stratified train/test split.
        
        Args:
            X: Feature matrix
            y: Labels
            test_size: Proportion for test set
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info(f"Creating {(1-test_size)*100:.0f}/{test_size*100:.0f} train/test split...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        logger.info(f"Train set: {len(X_train):,} samples")
        logger.info(f"Test set: {len(X_test):,} samples")
        
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train, y_train) -> LogisticRegression:
        """
        Train Logistic Regression baseline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        logger.info("Training Logistic Regression...")
        
        model = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        logger.info("Logistic Regression training completed")
        return model
    
    def train_random_forest(self, X_train, y_train) -> RandomForestClassifier:
        """
        Train Random Forest baseline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        logger.info("Training Random Forest...")
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        logger.info("Random Forest training completed")
        return model
    
    def train_xgboost(self, X_train, y_train):
        """
        Train XGBoost baseline.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        if not HAS_XGBOOST:
            logger.warning("XGBoost not available, skipping")
            return None
        
        logger.info("Training XGBoost...")
        
        # Calculate scale_pos_weight for class imbalance
        scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
        
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        logger.info("XGBoost training completed")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name: str) -> Dict:
        """
        Evaluate a trained model on test set.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name for logging
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='binary', zero_division=0
        )
        
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        except:
            roc_auc = 0.0
        
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        results = {
            'model_name': model_name,
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'confusion_matrix': conf_matrix.tolist(),
            'test_accuracy': float(np.mean(y_pred == y_test))
        }
        
        # Log results
        logger.info(f"{model_name} Results:")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        logger.info(f"  ROC-AUC: {roc_auc:.4f}")
        logger.info(f"  Accuracy: {results['test_accuracy']:.4f}")
        
        return results
    
    def get_feature_importance(self, model, feature_names: list, model_name: str) -> Dict:
        """
        Extract feature importance from tree-based models.
        
        Args:
            model: Trained model
            feature_names: List of feature names
            model_name: Model identifier
            
        Returns:
            Dictionary of feature importances
        """
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            logger.info(f"{model_name} Top 5 Features:")
            for _, row in importance_df.head(5).iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.4f}")
            
            return importance_df.to_dict('records')
        
        return {}
    
    def save_models_and_results(self, models: Dict, results: Dict):
        """
        Save trained models and evaluation results.
        
        Args:
            models: Dictionary of trained models
            results: Dictionary of evaluation results
        """
        logger.info("Saving models and results...")
        
        # Save models
        for name, model in models.items():
            if model is not None:
                model_path = self.output_path / f'{name}_model.pkl'
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                logger.info(f"Saved {name} to {model_path}")
        
        # Save scaler
        scaler_path = self.output_path / 'scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save results
        results_path = self.output_path / 'baseline_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved results to {results_path}")
    
    def run_baseline_pipeline(self) -> Dict:
        """
        Execute complete baseline training and evaluation pipeline.
        
        Returns:
            Dictionary of all results
        """
        logger.info("Starting baseline pipeline...")
        start_time = datetime.now()
        
        # Load data
        X, y = self.load_and_prepare_data()
        
        # Split data
        X_train, X_test, y_train, y_test = self.create_train_test_split(X, y)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train models
        logger.info("=" * 60)
        logger.info("TRAINING BASELINE MODELS")
        logger.info("=" * 60)
        
        models = {
            'logistic_regression': self.train_logistic_regression(X_train_scaled, y_train),
            'random_forest': self.train_random_forest(X_train_scaled, y_train),
            'xgboost': self.train_xgboost(X_train_scaled, y_train)
        }
        
        # Evaluate models
        logger.info("=" * 60)
        logger.info("EVALUATING BASELINE MODELS")
        logger.info("=" * 60)
        
        results = {}
        for name, model in models.items():
            if model is not None:
                results[name] = self.evaluate_model(model, X_test_scaled, y_test, name)
        
        # Get feature importances
        node_features = pd.read_csv(self.features_path, index_col='node_id')
        feature_names = [c for c in node_features.columns if c != 'involved_in_laundering']
        
        for name, model in models.items():
            if model is not None:
                importance = self.get_feature_importance(model, feature_names, name)
                if importance:
                    results[name]['feature_importance'] = importance
        
        # Save everything
        self.save_models_and_results(models, results)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Baseline pipeline completed in {elapsed_time:.2f} seconds")
        
        return results


def main():
    """Main execution function."""
    features_path = 'graphs/node_features.csv'
    labels_path = 'data/data_clean/transactions_clean.csv'
    output_path = 'models/baselines'
    
    trainer = BaselineModels(features_path, labels_path, output_path)
    results = trainer.run_baseline_pipeline()
    
    logger.info("Baseline model training completed successfully!")
    return results


if __name__ == "__main__":
    main()
