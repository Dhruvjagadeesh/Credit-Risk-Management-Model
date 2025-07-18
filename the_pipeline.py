import pandas as pd
import numpy as np
import os
import pickle
import json
import gc
import time
from datetime import datetime
import warnings

from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, precision_recall_curve
)
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib

from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn,
    TimeRemainingColumn, TaskProgressColumn
)
from rich.table import Table
from rich.panel import Panel
import psutil

warnings.filterwarnings('ignore')
console = Console()

class MemoryUsageColumn(TextColumn):
    def render(self, task):
        memory = psutil.virtual_memory()
        return f"[bold yellow]RAM: {memory.percent}%[/bold yellow]"

def clear_memory(*args):
    console.print("\n[bold cyan]Clearing memory and collecting garbage...[/bold cyan]")
    for arg in args:
        del arg
    gc.collect()
    console.print("[green]✓ Memory cleared.[/green]")

def convert_numpy_types(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

BASE_DATA_PATH = r"E:\ML\Projects\IITH\New folder"
OUTPUT_DIR = os.path.join(BASE_DATA_PATH, "Combined_Training_Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

class CatBoostTrainer:
    def __init__(self, base_path, model_name="CatBoostClassifier"):
        self.base_path = base_path
        self.model_name = model_name
        self.model_save_path = os.path.join(OUTPUT_DIR, model_name)
        self.console = Console()
        self.model = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.latest_run_path = None
        os.makedirs(self.model_save_path, exist_ok=True)
        self.categorical_features = [
            'income_category', 'education', 'education_level', 'marital_status',
            'profession', 'house_ownership', 'device_type'
        ]
        self.target_column = 'risk_flag'

    def load_data(self):
        self.console.print("[bold blue]Loading datasets for CatBoost...[/bold blue]")
        with Progress(
            SpinnerColumn(),
            MemoryUsageColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=self.console,
        ) as progress:
            task1 = progress.add_task("Loading training data...", total=1)
            train_path = os.path.join(BASE_DATA_PATH, "train_data.csv")
            self.train_data = pd.read_csv(train_path)
            progress.update(task1, completed=1)

            task2 = progress.add_task("Loading validation data...", total=1)
            val_path = os.path.join(BASE_DATA_PATH, "validation_data.csv")
            self.val_data = pd.read_csv(val_path)
            progress.update(task2, completed=1)

            task3 = progress.add_task("Loading test data...", total=1)
            test_path = os.path.join(BASE_DATA_PATH, "test_data.csv")
            self.test_data = pd.read_csv(test_path)
            progress.update(task3, completed=1)
        self.display_dataset_info()

    def display_dataset_info(self):
        table = Table(title="CatBoost: Dataset Information")
        table.add_column("Dataset", style="cyan")
        table.add_column("Rows", style="magenta")
        table.add_column("Columns", style="green")
        table.add_column("Target Distribution", style="yellow")
        for name, data in [("Train", self.train_data), ("Validation", self.val_data), ("Test", self.test_data)]:
            target_dist = data[self.target_column].value_counts().to_dict()
            dist_str = f"0: {target_dist.get(0, 0)}, 1: {target_dist.get(1, 0)}"
            table.add_row(name, str(len(data)), str(len(data.columns)), dist_str)
        self.console.print(table)

    def prepare_data(self):
        self.console.print("\n[bold blue]Preparing CatBoost data...[/bold blue]")
        X_train = self.train_data.drop(columns=[self.target_column])
        y_train = self.train_data[self.target_column]
        X_val = self.val_data.drop(columns=[self.target_column])
        y_val = self.val_data[self.target_column]
        X_test = self.test_data.drop(columns=[self.target_column])
        y_test = self.test_data[self.target_column]
        self.train_pool = Pool(X_train, y_train, cat_features=self.categorical_features)
        self.val_pool = Pool(X_val, y_val, cat_features=self.categorical_features)
        self.test_pool = Pool(X_test, y_test, cat_features=self.categorical_features)
        self.console.print("[green]✓ Data preparation completed[/green]")

    def get_model_parameters(self):
        return {
            'iterations': 1000, 'depth': 8, 'learning_rate': 0.05, 'l2_leaf_reg': 3,
            'border_count': 128, 'objective': 'Logloss', 'eval_metric': 'AUC',
            'random_seed': 42, 'logging_level': 'Silent', 'allow_writing_files': False,
            'use_best_model': True, 'early_stopping_rounds': 50, 'task_type': 'CPU',
            'auto_class_weights': 'Balanced'
        }

    def train_model(self):
        self.console.print("\n[bold blue]Starting CatBoost training...[/bold blue]")
        params = self.get_model_parameters()
        self.model = CatBoostClassifier(**params)
        with Progress(
            SpinnerColumn(),
            MemoryUsageColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(), TimeRemainingColumn(),
            console=self.console,
        ) as progress:
            task = progress.add_task("Training CatBoost model...", total=params['iterations'])
            self.model.fit(self.train_pool, eval_set=self.val_pool, plot=False, verbose=False,
                           callbacks=[self._get_progress_callback(progress, task)])
        self.console.print("[green]✓ Training completed successfully![/green]")
    
    def _get_progress_callback(self, progress, task_id):
        class CatBoostProgressCallback:
            def after_iteration(self, info):
                progress.update(task_id, advance=1)
                return True
        return CatBoostProgressCallback()

    def evaluate_model(self):
        self.console.print("\n[bold blue]Evaluating CatBoost model...[/bold blue]")
        results = {}
        cost_fn, cost_fp = 10, 1  # Example costs: FN=10, FP=1
        for name, pool in [("Train", self.train_pool), ("Validation", self.val_pool), ("Test", self.test_pool)]:
            y_pred = self.model.predict(pool)
            y_pred_proba = self.model.predict_proba(pool)[:, 1]
            y_true = pool.get_label()
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            total_cost = (fn * cost_fn) + (fp * cost_fp)
            results[name] = {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, average='weighted'),
                'recall': recall_score(y_true, y_pred, average='weighted'),
                'f1_score': f1_score(y_true, y_pred, average='weighted'),
                'auc': roc_auc_score(y_true, y_pred_proba),
                'confusion_matrix': cm.tolist(),
                'total_cost': total_cost
            }
        
        # Cross-validation stability check
        X_train = self.train_data.drop(columns=[self.target_column])
        y_train = self.train_data[self.target_column]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=skf, scoring='roc_auc')
        results['cross_validation'] = {
            'mean_auc': cv_scores.mean(),
            'std_auc': cv_scores.std()
        }
        
        self.display_evaluation_results(results)
        self.save_evaluation_results(results)
        return results

    def display_evaluation_results(self, results):
        table = Table(title="CatBoost Model Performance")
        table.add_column("Dataset", style="cyan")
        table.add_column("Accuracy", style="magenta")
        table.add_column("Precision", style="green")
        table.add_column("Recall", style="yellow")
        table.add_column("F1-Score", style="blue")
        table.add_column("AUC", style="red")
        table.add_column("Total Cost", style="white")
        for dataset, metrics in results.items():
            if dataset != 'cross_validation':
                table.add_row(dataset, f"{metrics['accuracy']:.4f}", f"{metrics['precision']:.4f}",
                              f"{metrics['recall']:.4f}", f"{metrics['f1_score']:.4f}", f"{metrics['auc']:.4f}",
                              f"{metrics['total_cost']:.2f}")
        self.console.print(table)
        if 'cross_validation' in results:
            self.console.print(f"Cross-Validation Mean AUC: {results['cross_validation']['mean_auc']:.4f}, Std: {results['cross_validation']['std_auc']:.4f}")

    def save_evaluation_results(self, results):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.latest_run_path = os.path.join(self.model_save_path, f"run_{timestamp}")
        os.makedirs(self.latest_run_path, exist_ok=True)
        results_path = os.path.join(self.latest_run_path, "evaluation_results.json")
        with open(results_path, 'w') as f:
            json.dump(convert_numpy_types(results), f, indent=2)
        self.console.print(f"[green]✓ CatBoost evaluation results saved.[/green]")

    def save_model(self):
        if self.model is None:
            self.console.print("[red]✗ No CatBoost model to save![/red]")
            return
        model_path = os.path.join(self.latest_run_path, "catboost_model.cbm")
        self.model.save_model(model_path)
        self.console.print(f"[green]✓ CatBoost model saved successfully to {self.latest_run_path}[/green]")
        return self.latest_run_path

    def run_full_pipeline(self):
        self.console.print(Panel.fit("[bold blue]CatBoost Training Pipeline[/bold blue]", border_style="blue"))
        self.load_data()
        self.prepare_data()
        self.train_model()
        self.evaluate_model()
        model_path = self.save_model()
        clear_memory(self.train_data, self.val_data, self.test_data, self.train_pool, self.val_pool, self.test_pool)
        return model_path

class HGBTrainer:
    def __init__(self, model_name="HGBClassifier"):
        self.console = Console()
        self.label_encoders = {}
        self.model = None
        self.model_dir = os.path.join(OUTPUT_DIR, model_name, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(self.model_dir, exist_ok=True)
        self.categorical_features_names = [
            'income_category', 'education', 'education_level', 'marital_status',
            'profession', 'house_ownership', 'device_type'
        ]
        self.target_col = 'risk_flag'
        self.feature_names = None

    def load_data(self):
        datasets = {}
        self.console.print("[bold blue]Loading datasets for HGB...[/bold blue]")
        with Progress(SpinnerColumn(), MemoryUsageColumn("[progress.description]{task.description}"), BarColumn(), TimeElapsedColumn(), console=self.console) as progress:
            for ds_type in ['train', 'validation', 'test']:
                task = progress.add_task(f"Loading {ds_type} data...", total=1)
                file_path = os.path.join(BASE_DATA_PATH, f"{ds_type}_data.csv")
                datasets[ds_type] = pd.read_csv(file_path)
                progress.update(task, completed=1)
        return datasets['train'], datasets['validation'], datasets['test']

    def preprocess_data(self, train_df, val_df, test_df):
        self.console.print("\n[bold blue]Preprocessing HGB data...[/bold blue]")
        self.feature_names = [col for col in train_df.columns if col != self.target_col]
        for col in self.categorical_features_names:
            le = LabelEncoder()
            train_df[col] = le.fit_transform(train_df[col].astype(str))
            val_df[col] = val_df[col].astype(str).map(lambda s: s if s in le.classes_ else le.classes_[0])
            test_df[col] = test_df[col].astype(str).map(lambda s: s if s in le.classes_ else le.classes_[0])
            val_df[col] = le.transform(val_df[col])
            test_df[col] = le.transform(test_df[col])
            self.label_encoders[col] = le
        for df in [train_df, val_df, test_df]:
            df.fillna(0, inplace=True)
        joblib.dump(self.label_encoders, os.path.join(self.model_dir, 'label_encoders.pkl'))
        self.console.print("[green]✓ Data preprocessing and encoding complete.[/green]")
        return train_df, val_df, test_df

    def get_training_params(self):
        return {
            'loss': 'log_loss',
            'learning_rate': 0.05,
            'max_iter': 1000,
            'max_leaf_nodes': 128,
            'validation_fraction': 0.1,
            'n_iter_no_change': 50,
            'random_state': 42,
            'verbose': 0
        }

    def train_model(self, train_df, val_df):
        self.console.print("\n[bold blue]Starting HGB Training...[/bold blue]")
        X_train = train_df[self.feature_names]
        y_train = train_df[self.target_col]
        categorical_features_indices = [X_train.columns.get_loc(col) for col in self.categorical_features_names]
        params = self.get_training_params()
        self.model = HistGradientBoostingClassifier(
            categorical_features=categorical_features_indices,
            early_stopping=True,
            **params
        )
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=self.console) as progress:
            progress.add_task("Training HGB Classifier...", total=None)
            self.model.fit(X_train, y_train)
        self.console.print(f"[green]✓ HGB training completed. Best iteration: {self.model.n_iter_}[/green]")
        model_path = os.path.join(self.model_dir, 'hgb_model.pkl')
        joblib.dump(self.model, model_path)
        self.console.print(f"[green]✓ HGB model saved to {self.model_dir}[/green]")

    def evaluate_model(self, test_df):
        self.console.print("\n[bold blue]Evaluating HGB model...[/bold blue]")
        X_test = test_df[self.feature_names]
        y_test = test_df[self.target_col]
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        cost_fn, cost_fp = 10, 1
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': cm.tolist(),
            'total_cost': total_cost
        }
        
        # Cross-validation
        train_df, _, _ = self.load_data()
        X_train = train_df[self.feature_names]
        y_train = train_df[self.target_col]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=skf, scoring='roc_auc')
        metrics['cross_validation'] = {
            'mean_auc': cv_scores.mean(),
            'std_auc': cv_scores.std()
        }
        
        table = Table(title="HGB Model Performance")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        for metric, value in metrics.items():
            if metric not in ['confusion_matrix', 'cross_validation']:
                table.add_row(metric.upper(), f"{value:.4f}")
        self.console.print(table)
        self.console.print(f"Confusion Matrix: {metrics['confusion_matrix']}")
        self.console.print(f"Cross-Validation Mean AUC: {metrics['cross_validation']['mean_auc']:.4f}, Std: {metrics['cross_validation']['std_auc']:.4f}")
        results_path = os.path.join(self.model_dir, "evaluation_results.json")
        with open(results_path, 'w') as f:
                        json.dump(convert_numpy_types(metrics), f, indent=2)

    def run_full_pipeline(self):
        self.console.print(Panel.fit("[bold blue]HistGradientBoosting Training Pipeline[/bold blue]", border_style="blue"))
        train_df, val_df, test_df = self.load_data()
        train_df, val_df, test_df = self.preprocess_data(train_df, val_df, test_df)
        self.train_model(train_df, val_df)
        self.evaluate_model(test_df)
        clear_memory(train_df, val_df, test_df)
        return self.model_dir

class OptimizedXGBoostTrainer:
    def __init__(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(OUTPUT_DIR, "XGBClassifier", f"run_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.model = None
        self.label_encoders = {}
        self.scaler = None
        self.optimal_threshold = 0.5

    def load_and_preprocess_data(self):
        console.print("\n[bold blue]Loading and preprocessing data for XGBoost...[/bold blue]")
        with Progress(
            SpinnerColumn(),
            MemoryUsageColumn("[progress.description]{task.description}"),
            BarColumn(), TaskProgressColumn(), TimeRemainingColumn(), console=console
        ) as progress:
            load_task = progress.add_task("Loading datasets...", total=3)
            train_df = pd.read_csv(os.path.join(BASE_DATA_PATH, "train_data.csv")); progress.update(load_task, advance=1)
            val_df = pd.read_csv(os.path.join(BASE_DATA_PATH, "validation_data.csv")); progress.update(load_task, advance=1)
            test_df = pd.read_csv(os.path.join(BASE_DATA_PATH, "test_data.csv")); progress.update(load_task, advance=1)
            preprocess_task = progress.add_task("Preprocessing...", total=3)
            categorical_cols = ['income_category', 'education', 'education_level', 'marital_status',
                                'profession', 'house_ownership', 'device_type']
            for col in categorical_cols:
                le = LabelEncoder()
                train_df[col] = le.fit_transform(train_df[col].astype(str))
                self.label_encoders[col] = le
                val_df[col] = le.transform(val_df[col].astype(str))
                test_df[col] = le.transform(test_df[col].astype(str))
            train_df = train_df.fillna(train_df.median())
            val_df = val_df.fillna(val_df.median())
            test_df = test_df.fillna(test_df.median())
            progress.update(preprocess_task, advance=1)
            target_col = 'risk_flag'
            feature_cols = [col for col in train_df.columns if col != target_col]
            X_train, y_train = train_df[feature_cols], train_df[target_col]
            X_val, y_val = val_df[feature_cols], val_df[target_col]
            X_test, y_test = test_df[feature_cols], test_df[target_col]
            self.scaler = RobustScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
            progress.update(preprocess_task, advance=1)
            dtrain = xgb.DMatrix(X_train_scaled, label=y_train, feature_names=feature_cols)
            dval = xgb.DMatrix(X_val_scaled, label=y_val, feature_names=feature_cols)
            dtest = xgb.DMatrix(X_test_scaled, label=y_test, feature_names=feature_cols)
            progress.update(preprocess_task, advance=1)
        console.print("[green]✓ XGBoost data loaded and preprocessed.[/green]")
        return dtrain, dval, dtest, y_test, y_val

    def get_params(self, dtrain):
        y_train = dtrain.get_label()
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        gpu_available = self.check_gpu_availability()
        return {
            'objective': 'binary:logistic', 'eval_metric': ['logloss', 'auc'], 'max_depth': 8,
            'subsample': 0.8, 'colsample_bytree': 0.8, 'eta': 0.05,
            'scale_pos_weight': scale_pos_weight, 'random_state': 42,
            'tree_method': 'gpu_hist' if gpu_available else 'hist',
            'device': 'cuda:0' if gpu_available else 'cpu',
            'verbosity': 0
        }

    def check_gpu_availability(self):
        try:
            xgb.train({'tree_method': 'gpu_hist'}, xgb.DMatrix(np.random.rand(10, 10), label=np.random.rand(10)), num_boost_round=1)
            return True
        except xgb.core.XGBoostError:
            return False

    def find_optimal_threshold(self, y_true, y_pred_proba):
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
        f1_scores = np.nan_to_num(f1_scores)
        return thresholds[np.argmax(f1_scores)]

    def train_model(self, dtrain, dval, params, y_val, num_boost_round=1000):
        console.print(f"\n[bold blue]Starting XGBoost Training...[/bold blue]")
        evals = [(dtrain, 'train'), (dval, 'validation')]
        self.model = xgb.train(params, dtrain, num_boost_round, evals=evals,
                               verbose_eval=False, early_stopping_rounds=50)
        console.print(f"\n[bold green]Training completed![/bold green]")
        console.print(f"Best iteration: {self.model.best_iteration}")
        y_val_pred_proba = self.model.predict(dval, iteration_range=(0, self.model.best_iteration))
        self.optimal_threshold = self.find_optimal_threshold(y_val, y_val_pred_proba)
        console.print(f"Optimal threshold found: {self.optimal_threshold:.4f}")

    def evaluate_model(self, dtest, y_test):
        console.print(f"\n[bold blue]Evaluating XGBoost Model...[/bold blue]")
        y_pred_proba = self.model.predict(dtest, iteration_range=(0, self.model.best_iteration))
        y_pred_optimal = (y_pred_proba > self.optimal_threshold).astype(int)
        cm = confusion_matrix(y_test, y_pred_optimal)
        tn, fp, fn, tp = cm.ravel()
        cost_fn, cost_fp = 10, 1
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred_optimal),
            'precision': precision_score(y_test, y_pred_optimal, average='weighted'),
            'recall': recall_score(y_test, y_pred_optimal, average='weighted'),
            'f1_score': f1_score(y_test, y_pred_optimal, average='weighted'),
            'auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': cm.tolist(),
            'total_cost': total_cost
        }
        
        # Cross-validation
        train_df = pd.read_csv(os.path.join(BASE_DATA_PATH, "train_data.csv"))
        for col in ['income_category', 'education', 'education_level', 'marital_status', 'profession', 'house_ownership', 'device_type']:
            train_df[col] = self.label_encoders[col].transform(train_df[col].astype(str))
        train_df = train_df.fillna(train_df.median())
        X_train = self.scaler.transform(train_df.drop(columns=['risk_flag']))
        y_train = train_df['risk_flag']
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            dtrain_cv = xgb.DMatrix(X_train[train_idx], y_train.iloc[train_idx])
            dval_cv = xgb.DMatrix(X_train[val_idx], y_train.iloc[val_idx])
            model_cv = xgb.train(self.get_params(dtrain_cv), dtrain_cv, num_boost_round=self.model.best_iteration)
            cv_pred_proba = model_cv.predict(dval_cv)
            cv_scores.append(roc_auc_score(y_train.iloc[val_idx], cv_pred_proba))
        metrics['cross_validation'] = {
            'mean_auc': np.mean(cv_scores),
            'std_auc': np.std(cv_scores)
        }
        
        table = Table(title="XGBoost Model Evaluation (Optimal Threshold)")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")
        for k, v in metrics.items():
            if k not in ['confusion_matrix', 'cross_validation']:
                table.add_row(k.capitalize(), f"{v:.4f}")
        console.print(table)
        console.print(f"Confusion Matrix: {metrics['confusion_matrix']}")
        console.print(f"Cross-Validation Mean AUC: {metrics['cross_validation']['mean_auc']:.4f}, Std: {metrics['cross_validation']['std_auc']:.4f}")
        eval_path = os.path.join(self.run_dir, "evaluation_results.json")
        with open(eval_path, 'w') as f:
            json.dump(convert_numpy_types(metrics), f, indent=2)

    def save_artifacts(self):
        console.print(f"\n[bold blue]Saving XGBoost Artifacts...[/bold blue]")
        joblib.dump(self.label_encoders, os.path.join(self.run_dir, "label_encoders.pkl"))
        joblib.dump(self.scaler, os.path.join(self.run_dir, "scaler.pkl"))
        joblib.dump(self.optimal_threshold, os.path.join(self.run_dir, "optimal_threshold.pkl"))
        self.model.save_model(os.path.join(self.run_dir, "xgb_model.json"))
        console.print(f"[green]All artifacts saved successfully to {self.run_dir}[/green]")

    def run_complete_training(self):
        console.print(Panel.fit("[bold blue]Optimized XGBoost Training Pipeline[/bold blue]", border_style="blue"))
        dtrain, dval, dtest, y_test, y_val = self.load_and_preprocess_data()
        params = self.get_params(dtrain)
        self.train_model(dtrain, dval, params, y_val)
        self.evaluate_model(dtest, y_test)
        self.save_artifacts()
        clear_memory(dtrain, dval, dtest, y_test, y_val)
        return self.run_dir

def generate_stacked_predictions(cat_run_path, hgb_run_path, xgb_run_path):
    console.print(Panel.fit("[bold magenta]Stacking Phase: Generating Level-1 Predictions[/bold magenta]", border_style="magenta"))
    test_df = pd.read_csv(os.path.join(BASE_DATA_PATH, "test_data.csv"))
    X_test_orig = test_df.drop(columns=['risk_flag'])
    y_true = test_df['risk_flag']
    predictions = pd.DataFrame({'true_label': y_true})
    console.print("[cyan]Loading CatBoost model and predicting...[/cyan]")
    cat_model = CatBoostClassifier()
    cat_model.load_model(os.path.join(cat_run_path, 'catboost_model.cbm'))
    cat_pool = Pool(X_test_orig, cat_features=['income_category', 'education', 'education_level', 'marital_status', 'profession', 'house_ownership', 'device_type'])
    predictions['cat_pred'] = cat_model.predict_proba(cat_pool)[:, 1]
    console.print("[green]✓ CatBoost predictions generated.[/green]")
    console.print("[cyan]Loading HGB model and predicting...[/cyan]")
    hgb_model = joblib.load(os.path.join(hgb_run_path, 'hgb_model.pkl'))
    hgb_encoders = joblib.load(os.path.join(hgb_run_path, 'label_encoders.pkl'))
    X_test_hgb = X_test_orig.copy()
    for col, le in hgb_encoders.items():
        X_test_hgb[col] = X_test_hgb[col].astype(str).map(lambda s: s if s in le.classes_ else le.classes_[0])
        X_test_hgb[col] = le.transform(X_test_hgb[col])
    X_test_hgb.fillna(0, inplace=True)
    predictions['hgb_pred'] = hgb_model.predict_proba(X_test_hgb)[:, 1]
    console.print("[green]✓ HGB predictions generated.[/green]")
    console.print("[cyan]Loading XGBoost model and predicting...[/cyan]")
    xgb_model = xgb.Booster()
    xgb_model.load_model(os.path.join(xgb_run_path, 'xgb_model.json'))
    xgb_encoders = joblib.load(os.path.join(xgb_run_path, 'label_encoders.pkl'))
    xgb_scaler = joblib.load(os.path.join(xgb_run_path, 'scaler.pkl'))
    X_test_xgb = X_test_orig.copy()
    for col, le in xgb_encoders.items():
        X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
    X_test_xgb.fillna(X_test_xgb.median(), inplace=True)
    X_test_xgb_scaled = xgb_scaler.transform(X_test_xgb)
    dtest_xgb = xgb.DMatrix(X_test_xgb_scaled, feature_names=X_test_xgb.columns.tolist())
    predictions['xgb_pred'] = xgb_model.predict(dtest_xgb, iteration_range=(0, xgb_model.best_iteration))
    console.print("[green]✓ XGBoost predictions generated.[/green]")
    stacked_csv_path = os.path.join(OUTPUT_DIR, "stacked_train.csv")
    predictions.to_csv(stacked_csv_path, index=False)
    console.print(f"\n[bold green]✓ Stacked predictions saved to {stacked_csv_path}[/bold green]")
    console.print(predictions.head())
    return stacked_csv_path

def train_and_evaluate_meta_model(stacked_csv_path):
    console.print(Panel.fit("[bold magenta]Meta-Model Phase: Training Logistic Regression[/bold magenta]", border_style="magenta"))
    df = pd.read_csv(stacked_csv_path)
    X_meta = df[['cat_pred', 'hgb_pred', 'xgb_pred']]
    y_meta = df['true_label']
    console.print("[cyan]Training Logistic Regression on stacked predictions...[/cyan]")
    meta_model = LogisticRegression(random_state=42)
    meta_model.fit(X_meta, y_meta)
    console.print("[green]✓ Meta-model training complete.[/green]")
    y_pred_meta = meta_model.predict(X_meta)
    y_pred_proba_meta = meta_model.predict_proba(X_meta)[:, 1]
    cm_meta = confusion_matrix(y_meta, y_pred_meta)
    tn, fp, fn, tp = cm_meta.ravel()
    cost_fn, cost_fp = 10, 1
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    report_meta = classification_report(y_meta, y_pred_meta, output_dict=True)
    auc_meta = roc_auc_score(y_meta, y_pred_proba_meta)
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(meta_model, X_meta, y_meta, cv=skf, scoring='roc_auc')
    
    console.print("\n[bold]Meta-Model (Logistic Regression) Performance:[/bold]")
    console.print(f"Confusion Matrix: {cm_meta.tolist()}")
    console.print(f"Total Cost: {total_cost:.2f}")
    console.print(report_meta)
    console.print(f"[bold]Meta-Model AUC:[/bold] [red]{auc_meta:.4f}[/red]")
    console.print(f"Cross-Validation Mean AUC: {cv_scores.mean():.4f}, Std: {cv_scores.std():.4f}")
    meta_model_path = os.path.join(OUTPUT_DIR, "logistic_regression_meta_model.pkl")
    joblib.dump(meta_model, meta_model_path)
    console.print(f"\n[bold green]✓ Meta-model saved to {meta_model_path}[/bold green]")

def main():
    console.print(Panel.fit("[bold green]STARTING INTEGRATED MODEL TRAINING PIPELINE[/bold green]", border_style="green", subtitle="CatBoost -> HGB -> XGBoost -> Stacking"))
    cat_trainer = CatBoostTrainer(base_path=BASE_DATA_PATH)
    cat_run_path = cat_trainer.run_full_pipeline()
    clear_memory(cat_trainer)
    console.print(f"[bold cyan]Pausing for 20 seconds...[/bold cyan]"); time.sleep(20)
    hgb_trainer = HGBTrainer()
    hgb_run_path = hgb_trainer.run_full_pipeline()
    clear_memory(hgb_trainer)
    console.print(f"[bold cyan]Pausing for 20 seconds...[/bold cyan]"); time.sleep(20)
    xgb_trainer = OptimizedXGBoostTrainer()
    xgb_run_path = xgb_trainer.run_complete_training()
    clear_memory(xgb_trainer)
    stacked_csv_path = generate_stacked_predictions(cat_run_path, hgb_run_path, xgb_run_path)
    train_and_evaluate_meta_model(stacked_csv_path)
    console.print(Panel.fit("[bold green]INTEGRATED TRAINING AND STACKING PIPELINE COMPLETED SUCCESSFULLY[/bold green]", border_style="green"))

if __name__ == "__main__":
    main()