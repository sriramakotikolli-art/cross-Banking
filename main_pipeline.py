"""
Main Pipeline for Federated GNN-based AML Detection
===================================================

This script orchestrates the complete dissertation experiment pipeline:
1. Data preprocessing
2. Graph construction  
3. Baseline model training
4. Centralized GNN training (future)
5. Federated GNN training (future)
6. Evaluation and comparison

Author: Student Research Project
Date: January 2026
"""

import sys
from pathlib import Path
import logging
import argparse
from datetime import datetime
import json

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data_preprocessing import DataPreprocessor
from src.graph_construction import GraphConstructor
from src.baseline_models import BaselineModels
from src.sklearn_gnn import SklearnGNNTrainer  # PyTorch-free GNN for macOS
from src.federated_sklearn import SklearnFederatedTrainer  # macOS-compatible federated learning
from src.evaluation import ModelEvaluator  # Evaluation and comparison
from src.data_visualization import DataAnalyzer  # Data analysis and visualization

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class AMLDetectionPipeline:
    """
    Main pipeline orchestrator for the AML detection dissertation project.
    
    This class coordinates all stages of the experiment from data loading
    through to final model evaluation and comparison.
    """
    
    def __init__(self, config: dict):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Dictionary containing pipeline configuration
        """
        self.config = config
        self.results = {}
        
        logger.info("=" * 80)
        logger.info("FEDERATED GNN FOR ANTI-MONEY LAUNDERING DETECTION")
        logger.info("Student Dissertation Project - 2026")
        logger.info("=" * 80)
    
    def run_stage_1_preprocessing(self):
        """
        Stage 1: Data Preprocessing
        
        - Load raw HI-Small transaction data
        - Clean and standardize
        - Remove duplicates and handle missing values
        - Save cleaned dataset
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 1: DATA PREPROCESSING")
        logger.info("=" * 80)
        
        preprocessor = DataPreprocessor(
            raw_data_path=self.config['raw_data_path'],
            output_path=self.config['clean_data_path']
        )
        
        df_clean, stats = preprocessor.run_preprocessing_pipeline()
        
        self.results['preprocessing'] = {
            'num_transactions': len(df_clean),
            'stats': {k: v for k, v in stats.items() 
                     if k not in ['date_range', 'amount_stats', 'currencies', 'payment_types']}
        }
        
        logger.info("✓ Stage 1 completed successfully")
        return df_clean, stats
    
    def run_stage_2_graph_construction(self):
        """
        Stage 2: Graph Construction
        
        - Build global transaction graph
        - Extract bank-specific subgraphs
        - Compute node and edge features
        - Save graph objects
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 2: GRAPH CONSTRUCTION")
        logger.info("=" * 80)
        
        constructor = GraphConstructor(
            data_path=self.config['clean_data_path'] + '/transactions_clean.csv',
            output_path=self.config['graphs_path']
        )
        
        global_graph, bank_graphs, account_to_id, node_features = \
            constructor.run_graph_construction_pipeline()
        
        self.results['graph_construction'] = {
            'num_nodes': len(account_to_id),
            'num_bank_subgraphs': len(bank_graphs),
            'num_node_features': len(node_features.columns)
        }
        
        logger.info("✓ Stage 2 completed successfully")
        
        # Generate data analysis visualizations
        logger.info("\n" + "=" * 80)
        logger.info("GENERATING DATA ANALYSIS VISUALIZATIONS")
        logger.info("=" * 80)
        
        try:
            analyzer = DataAnalyzer(
                data_path=self.config['clean_data_path'] + '/transactions_clean.csv',
                figures_dir='figures/data_analysis'
            )
            analyzer.run_full_analysis()
            logger.info("✓ Data analysis visualizations generated")
        except Exception as e:
            logger.warning(f"Could not generate visualizations: {e}")
        
        return global_graph, bank_graphs, node_features
    
    def run_stage_3_baselines(self):
        """
        Stage 3: Baseline Model Training
        
        - Train Logistic Regression
        - Train Random Forest
        - Train XGBoost
        - Evaluate all baselines
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 3: BASELINE MODEL TRAINING")
        logger.info("=" * 80)
        
        trainer = BaselineModels(
            features_path=self.config['graphs_path'] + '/node_features.csv',
            labels_path=self.config['clean_data_path'] + '/transactions_clean.csv',
            output_path=self.config['models_path'] + '/baselines'
        )
        
        baseline_results = trainer.run_baseline_pipeline()
        
        self.results['baselines'] = baseline_results
        
        logger.info("✓ Stage 3 completed successfully")
        return baseline_results
    
    def run_stage_4_centralized_gnn(self):
        """
        Stage 4: Centralized GNN Training (Upper Bound)
        
        Uses sklearn MLP (PyTorch-free) for macOS stability.
        Tries full dataset first, falls back to sample if memory issues.
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 4: CENTRALIZED GNN TRAINING")
        logger.info("=" * 80)
        
        # Try full dataset first
        try:
            logger.info("Attempting training on full dataset...")
            trainer = SklearnGNNTrainer(
                graphs_path=self.config['graphs_path'],
                output_path=self.config['models_path'] + '/centralized_gnn',
                max_nodes=None  # Use all nodes
            )
            
            gnn_results = trainer.run_pipeline()
            
            self.results['centralized_gnn'] = gnn_results
            self.results['centralized_gnn']['num_nodes'] = 'all'
            
            logger.info("✓ Stage 4 completed successfully on full dataset")
            
        except MemoryError as e:
            logger.warning(f"⚠️  Memory error on full dataset: {e}")
            logger.info("Falling back to 50K node sample...")
            
            trainer = SklearnGNNTrainer(
                graphs_path=self.config['graphs_path'],
                output_path=self.config['models_path'] + '/centralized_gnn',
                max_nodes=50000  # Fallback to sample
            )
            
            gnn_results = trainer.run_pipeline()
            
            self.results['centralized_gnn'] = gnn_results
            self.results['centralized_gnn']['num_nodes'] = 50000
            
            logger.info("✓ Stage 4 completed successfully on sample")
            
        except Exception as e:
            logger.error(f"Stage 4 failed: {e}")
            logger.info("Skipping Stage 4...")
            self.results['centralized_gnn'] = {'status': 'failed', 'error': str(e)}
    
    def run_stage_5_federated_gnn(self):
        """
        Stage 5: Federated Learning (macOS Compatible)
        
        Uses sklearn-based federated learning instead of PyTorch for macOS stability.
        Tries more banks first, falls back to fewer if needed.
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 5: FEDERATED LEARNING TRAINING (Sklearn-based)")
        logger.info("=" * 80)
        
        try:
            logger.info("Attempting training with all eligible banks...")
            trainer = SklearnFederatedTrainer(
                graphs_path=self.config['graphs_path'],
                output_path=self.config['federated_output_path'],
                num_rounds=self.config['federated_rounds'],
                local_epochs=self.config['local_epochs'],
                max_banks=None  # Use all eligible banks
            )
            
            history = trainer.run_federated_pipeline()
            
            # Load results for summary
            with open(Path(self.config['federated_output_path']) / 'sklearn_federated_results.json') as f:
                results = json.load(f)
            
            self.results['federated_learning'] = {
                'final_f1': results['final_metrics']['f1'],
                'final_auc': results['final_metrics']['auc'],
                'num_banks': results['config']['num_banks'],
                'total_communication_mb': results['config']['total_communication_mb']
            }
            
            logger.info("✓ Stage 5 completed successfully")
            
        except MemoryError as e:
            logger.warning(f"⚠️  Memory error with all banks: {e}")
            logger.info("Falling back to 50 banks...")
            
            trainer = SklearnFederatedTrainer(
                graphs_path=self.config['graphs_path'],
                output_path=self.config['federated_output_path'],
                num_rounds=self.config['federated_rounds'],
                local_epochs=self.config['local_epochs'],
                max_banks=50
            )
            
            history = trainer.run_federated_pipeline()
            
            with open(Path(self.config['federated_output_path']) / 'sklearn_federated_results.json') as f:
                results = json.load(f)
            
            self.results['federated_learning'] = {
                'final_f1': results['final_metrics']['f1'],
                'final_auc': results['final_metrics']['auc'],
                'num_banks': results['config']['num_banks'],
                'total_communication_mb': results['config']['total_communication_mb']
            }
            
            logger.info("✓ Stage 5 completed successfully on sample")
            
        except Exception as e:
            logger.error(f"Stage 5 failed: {e}")
            logger.info("Skipping Stage 5...")
            self.results['federated_learning'] = {'status': 'failed', 'error': str(e)}
    
    def run_stage_6_evaluation(self):
        """
        Stage 6: Comprehensive Evaluation
        
        - Compare all approaches
        - Generate comparison tables
        - Create visualizations
        - Compute communication costs
        - Generate explainability outputs
        """
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 6: EVALUATION AND COMPARISON")
        logger.info("=" * 80)
        
        # Save all results
        results_path = Path(self.config['results_path']) / 'pipeline_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info(f"✓ Results saved to {results_path}")
        
        # Run comprehensive evaluation
        evaluator = ModelEvaluator(
            results_dir=self.config['results_path'],
            figures_dir=self.config['figures_path']
        )
        
        evaluator.run_full_evaluation()
        
        logger.info("✓ Stage 6 completed successfully")
    
    def run_full_pipeline(self):
        """
        Execute the complete end-to-end pipeline.
        
        Returns:
            Dictionary containing all results
        """
        start_time = datetime.now()
        
        try:
            # Stage 1: Preprocessing
            if self.config.get('run_preprocessing', True):
                self.run_stage_1_preprocessing()
            
            # Stage 2: Graph Construction
            if self.config.get('run_graph_construction', True):
                self.run_stage_2_graph_construction()
            
            # Stage 3: Baselines
            if self.config.get('run_baselines', True):
                self.run_stage_3_baselines()
            
            # Stage 4: Centralized GNN (placeholder)
            if self.config.get('run_centralized_gnn', False):
                self.run_stage_4_centralized_gnn()
            
            # Stage 5: Federated GNN (placeholder)
            if self.config.get('run_federated_gnn', False):
                self.run_stage_5_federated_gnn()
            
            # Stage 6: Evaluation
            self.run_stage_6_evaluation()
            
            elapsed_time = (datetime.now() - start_time).total_seconds()
            
            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 80)
            logger.info(f"Total execution time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
            logger.info("=" * 80)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
            raise


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Federated GNN for AML Detection - Dissertation Pipeline'
    )
    
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip data preprocessing stage (Stage 1)')
    parser.add_argument('--skip-graphs', action='store_true',
                       help='Skip graph construction stage (Stage 2)')
    parser.add_argument('--skip-baselines', action='store_true',
                       help='Skip baseline training stage (Stage 3)')
    parser.add_argument('--skip-centralized', action='store_true',
                       help='Skip centralized GNN training (Stage 4)')
    parser.add_argument('--skip-federated', action='store_true',
                       help='Skip federated GNN training (Stage 5)')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Use only a sample of data for testing (number of transactions)')
    
    return parser.parse_args()


def main():
    """
    Main execution function.
    
    This function sets up the configuration and runs the pipeline.
    """
    # Parse arguments
    args = parse_arguments()
    
    # Configuration
    config = {
        'raw_data_path': 'data/raw_data/HI-Small_Trans.csv',
        'clean_data_path': 'data/data_clean',
        'graphs_path': 'graphs',
        'models_path': 'models',
        'baseline_output_path': 'models/baselines',
        'centralized_output_path': 'models/centralized_gnn',
        'federated_output_path': 'models/federated_gnn',
        'results_path': 'results',
        'figures_path': 'figures',
        'run_preprocessing': not args.skip_preprocessing,
        'run_graph_construction': not args.skip_graphs,
        'run_baselines': not args.skip_baselines,
        'run_centralized_gnn': not args.skip_centralized,  # Can now skip
        'run_federated_gnn': not args.skip_federated,      # Can now skip
        'num_federated_banks': 100,      # Number of banks in federation
        'federated_rounds': 50,          # FL training rounds
        'local_epochs': 5,               # Local training epochs per round
        'sample_size': args.sample_size
    }
    
    # Create pipeline
    pipeline = AMLDetectionPipeline(config)
    
    # Run pipeline
    results = pipeline.run_full_pipeline()
    
    return results


if __name__ == "__main__":
    results = main()
