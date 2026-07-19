"""
Machine Learning Module (SVM)
Replaces CNN implementation with Support Vector Machine for ESP32 compatibility.
"""

import numpy as np
import os
import time
from datetime import datetime
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.decomposition import PCA

ML_AVAILABLE = True

class MLModel:
    """Wrapper for trained model and metadata"""
    def __init__(self, model, history, performance_metrics, classes, groups,
                 scaler_mean=None, scaler_scale=None, pca_mean=None, pca_components=None,
                 n_original_features=None, use_pca=False,
                 cv_predictions=None, X_processed=None, y_raw=None, cv_scores=None):
        self.model = model
        self.history = history
        self.performance_metrics = performance_metrics
        self.classes = classes
        self.groups = groups
        self.timestamp = datetime.now()
        self.model_type = "SVM"
        
        # PCA/Scaler parameters for ESP32 export
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale
        self.pca_mean = pca_mean  # Not used if scaler is applied first
        self.pca_components = pca_components
        self.n_original_features = n_original_features
        self.use_pca = use_pca
        
        # Report data
        self.cv_predictions = cv_predictions
        self.X_processed = X_processed
        self.y_raw = y_raw
        self.cv_scores = cv_scores

    def get_summary(self):
        """Get summary string"""
        pca_info = f"PCA Components: {self.pca_components.shape[0]}\n" if self.pca_components is not None else ""
        return (f"Model: SVM\n"
                f"{pca_info}"
                f"Accuracy: {self.performance_metrics.get('test_accuracy', 0):.1f}%\n"
                f"CV Score: {self.performance_metrics.get('cv_mean', 0):.1f}%\n"
                f"Training Time: {self.performance_metrics.get('training_time', 0):.2f}s")

class MLModelFactory:
    """Factory for creating SVM models"""
    
    @staticmethod
    def create_svm(kernel="linear", C=1.0, probability=True):
        """Create SVM model"""
        return SVC(kernel=kernel, C=C, probability=probability, random_state=42)

    @staticmethod
    def create_pipeline(base_model, use_pca=False, n_components=0.95, use_scaling=True):
        """Create sklearn pipeline"""
        steps = []
        if use_scaling:
            steps.append(('scaler', StandardScaler()))
        if use_pca:
            steps.append(('pca', PCA(n_components=n_components)))
            
        steps.append(('classifier', base_model))
        return Pipeline(steps)

class MLTrainer:
    """Handles model training workflow"""
    def __init__(self, preprocessor, logger=None, update_callback=None):
        self.preprocessor = preprocessor
        self.logger = logger
        self.update_callback = update_callback
        self.best_model = None
        self.best_accuracy = 0
        
        if self.preprocessor is None:
            from plotting import PreprocessingManager
            self.preprocessor = PreprocessingManager()

    def set_logger(self, logger):
        self.logger = logger

    def prepare_training_data(self, groups, data_store, fixed_points, pixel_start=0):
        """Prepare X and y for training"""
        valid_ids_all = []
        for g in groups.values():
            valid_ids_all.extend([i for i in g['ids'] if i in data_store])

        if not valid_ids_all:
            raise ValueError("No valid data found")

        # Define interpolation grid
        min_wl = min([data_store[i]['wl'].min() for i in valid_ids_all])
        max_wl = max([data_store[i]['wl'].max() for i in valid_ids_all])
        train_grid = np.linspace(min_wl, max_wl, fixed_points)

        X_raw, y_raw = [], []
        for group_name, info in groups.items():
            valid_ids = [i for i in info['ids'] if i in data_store]
            if not valid_ids:
                continue

            signals = self.preprocessor.get_interpolated_data(valid_ids, train_grid, data_store)

            for sig in signals:
                X_raw.append(sig)
                y_raw.append(group_name)

        X_raw = np.array(X_raw)
        y_raw = np.array(y_raw)

        # Trim leading noise pixels (e.g., pixel_start=1000 removes indices 0-999)
        if pixel_start > 0:
            X_raw = X_raw[:, pixel_start:]

        if len(np.unique(y_raw)) < 2:
            raise ValueError("Need at least 2 classes with data")

        return X_raw, y_raw, train_grid

    def train_model(self, X_raw, y_raw, model_type="SVM", use_pca=False, 
                   use_snv=False, use_savgol=False, savgol_window=11, 
                   savgol_order=3, test_split=0.25, cv_folds=5,
                   svm_kernel="linear", svm_c=1.0,
                   feature_method="none", feature_bins=64,
                   **kwargs): # Catch extra args from main.py intended for CNN
        """
        Train SVM model
        """
        start_time = time.time()

        # Preprocess signals (SNV, SavGol)
        X_processed = self.preprocessor.preprocess_signals(
            X_raw, use_snv=use_snv, use_savgol=use_savgol,
            savgol_window=savgol_window, savgol_order=savgol_order
        )
        
        # Feature Extraction (FFT, Band Energy)
        X_processed = self.preprocessor.extract_features(
            X_processed, method=feature_method, bins=feature_bins
        )

        # Create SVM model
        base_model = MLModelFactory.create_svm(kernel=svm_kernel, C=svm_c)

        # Create pipeline (StandardScaler is crucial for SVM)
        pipeline = MLModelFactory.create_pipeline(base_model, use_pca=use_pca, use_scaling=True)

        # Pure k-fold Cross-validation on ALL data
        cv_scores = cross_val_score(pipeline, X_processed, y_raw,
                                   cv=cv_folds, scoring='accuracy')
        
        # Get CV predictions for confusion matrix
        cv_predictions = cross_val_predict(pipeline, X_processed, y_raw, cv=cv_folds)

        # Train final model on ALL data
        pipeline.fit(X_processed, y_raw)
        training_time = time.time() - start_time

        # Store performance metrics (CV score is the primary metric now)
        performance_metrics = {
            'cv_accuracy': np.mean(cv_scores) * 100,  # Main accuracy metric
            'cv_mean': np.mean(cv_scores) * 100,
            'cv_std': np.std(cv_scores) * 100,
            'training_time': training_time,
            'n_samples': len(X_processed),
            'n_features': X_processed.shape[1]
        }

        # Update best model
        cv_acc = performance_metrics['cv_accuracy']
        if cv_acc > self.best_accuracy:
            self.best_accuracy = cv_acc
            self.best_model = ("SVM", pipeline)

        if self.logger:
            self.logger.log_operation("Model Training", f"SVM - CV Accuracy: {cv_acc:.1f}%")

        if self.update_callback:
            self.update_callback(performance_metrics)

        # Extract scaler and PCA parameters for ESP32 export
        scaler_mean, scaler_scale = None, None
        pca_components = None
        
        if 'scaler' in pipeline.named_steps:
            scaler = pipeline.named_steps['scaler']
            scaler_mean = scaler.mean_
            scaler_scale = scaler.scale_
        
        if use_pca and 'pca' in pipeline.named_steps:
            pca = pipeline.named_steps['pca']
            pca_components = pca.components_

        # Create wrapper with PCA params and report data
        ml_model = MLModel(
            model=pipeline,
            history=None,
            performance_metrics=performance_metrics,
            classes=pipeline.classes_,
            groups=None,
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
            pca_components=pca_components,
            n_original_features=X_processed.shape[1],
            use_pca=use_pca,
            cv_predictions=cv_predictions,
            X_processed=X_processed,
            y_raw=y_raw,
            cv_scores=cv_scores
        )
        return ml_model

class ESP32Exporter:
    """Exports SVM model to C header for ESP32 using micromlgen"""
    
    @staticmethod
    def generate_header(ml_model, class_names):
        """
        Generate C header file for ESP32 using micromlgen.
        Supports linear, poly, and rbf kernels.
        
        Args:
            ml_model: MLModel wrapper containing the trained pipeline
            class_names: List of class names for prediction output
            
        Returns:
            str: C code ready for ESP32
        """
        try:
            from micromlgen import port
        except ImportError:
            return "// Error: micromlgen not installed. Run: pip install micromlgen"
        
        pipeline = ml_model.model
        
        # Extract the classifier from the pipeline
        try:
            clf = pipeline.named_steps['classifier']
        except (AttributeError, KeyError):
            return "// Error: Could not extract classifier from pipeline."
        
        if not isinstance(clf, SVC):
            return "// Error: Model is not an SVM. Only SVM models are supported."
        
        # Create class mapping for micromlgen
        classmap = {i: name for i, name in enumerate(class_names)}
        
        try:
            # micromlgen requires explicit gamma value (not 'scale' or 'auto')
            # Set gamma to a numeric value if needed
            if not isinstance(clf.gamma, float):
                clf.gamma = 0.001  # Default value for micromlgen
            
            # Generate C code using micromlgen
            c_code = port(clf, classmap=classmap)
            
            # Add header comment with model info
            header_comment = f"""/**
 * ESP32 SVM Model - Auto-generated by Spectral Analyzer
 * 
 * Kernel: {clf.kernel}
 * Classes: {', '.join(class_names)}
 * Support Vectors: {clf.n_support_.sum()}
 * 
 * Usage:
 *   #include "model.h"
 *   Eloquent::ML::Port::SVM clf;
 *   int prediction = clf.predict(features);
 */

"""
            return header_comment + c_code
            
        except Exception as e:
            return f"// Error generating C code: {str(e)}"


class PCAExporter:
    """Exports PCA/Scaler parameters to C header for ESP32"""
    
    @staticmethod
    def generate_header(ml_model):
        """
        Generate C header file with preprocessing parameters.
        Includes scaler mean/scale and PCA components.
        
        Args:
            ml_model: MLModel wrapper containing scaler and PCA params
            
        Returns:
            str: C code with preprocessing parameters
        """
        if ml_model.scaler_mean is None:
            return "// Error: No scaler parameters found. Train with scaling enabled."
        
        lines = []
        lines.append("#pragma once")
        lines.append("")
        lines.append("/**")
        lines.append(" * Preprocessing Parameters for ESP32")
        lines.append(" * Auto-generated by Spectral Analyzer")
        lines.append(" *")
        lines.append(f" * Original Features: {len(ml_model.scaler_mean)}")
        if ml_model.pca_components is not None:
            lines.append(f" * PCA Components: {ml_model.pca_components.shape[0]}")
        lines.append(" */")
        lines.append("")
        
        # Constants
        n_features = len(ml_model.scaler_mean)
        lines.append(f"#define N_ORIGINAL_FEATURES {n_features}")
        
        if ml_model.pca_components is not None:
            n_components = ml_model.pca_components.shape[0]
            lines.append(f"#define N_PCA_COMPONENTS {n_components}")
        
        lines.append("")
        
        # Scaler mean
        lines.append("// StandardScaler mean values")
        lines.append(f"const float scaler_mean[{n_features}] = {{")
        mean_str = ", ".join([f"{v:.8f}f" for v in ml_model.scaler_mean])
        lines.append(f"    {mean_str}")
        lines.append("};")
        lines.append("")
        
        # Scaler scale
        lines.append("// StandardScaler scale values (std dev)")
        lines.append(f"const float scaler_scale[{n_features}] = {{")
        scale_str = ", ".join([f"{v:.8f}f" for v in ml_model.scaler_scale])
        lines.append(f"    {scale_str}")
        lines.append("};")
        lines.append("")
        
        # PCA components (if used)
        if ml_model.pca_components is not None:
            n_components = ml_model.pca_components.shape[0]
            lines.append(f"// PCA components matrix [{n_components} x {n_features}]")
            lines.append(f"const float pca_components[{n_components}][{n_features}] = {{")
            
            for i, component in enumerate(ml_model.pca_components):
                comp_str = ", ".join([f"{v:.8f}f" for v in component])
                comma = "," if i < n_components - 1 else ""
                lines.append(f"    {{{comp_str}}}{comma}")
            
            lines.append("};")
            lines.append("")
        
        # Helper function
        lines.append("/**")
        lines.append(" * Preprocess raw data for SVM inference")
        lines.append(" * @param raw_data Input array of raw sensor values")
        lines.append(" * @param output Output array for transformed data")
        lines.append(" */")
        
        if ml_model.pca_components is not None:
            n_components = ml_model.pca_components.shape[0]
            lines.append(f"void preprocess(const float* raw_data, float* output) {{")
            lines.append(f"    static float scaled[N_ORIGINAL_FEATURES];")
            lines.append(f"    ")
            lines.append(f"    // Step 1: StandardScaler transform")
            lines.append(f"    for (int i = 0; i < N_ORIGINAL_FEATURES; i++) {{")
            lines.append(f"        scaled[i] = (raw_data[i] - scaler_mean[i]) / scaler_scale[i];")
            lines.append(f"    }}")
            lines.append(f"    ")
            lines.append(f"    // Step 2: PCA transform")
            lines.append(f"    for (int c = 0; c < N_PCA_COMPONENTS; c++) {{")
            lines.append(f"        output[c] = 0;")
            lines.append(f"        for (int i = 0; i < N_ORIGINAL_FEATURES; i++) {{")
            lines.append(f"            output[c] += scaled[i] * pca_components[c][i];")
            lines.append(f"        }}")
            lines.append(f"    }}")
            lines.append(f"}}")
        else:
            lines.append(f"void preprocess(const float* raw_data, float* output) {{")
            lines.append(f"    // StandardScaler transform only")
            lines.append(f"    for (int i = 0; i < N_ORIGINAL_FEATURES; i++) {{")
            lines.append(f"        output[i] = (raw_data[i] - scaler_mean[i]) / scaler_scale[i];")
            lines.append(f"    }}")
            lines.append(f"}}")
        
        lines.append("")
        
        return "\n".join(lines)


class ReportGenerator:
    """Generates presentation-ready report figures from a trained MLModel"""
    
    @staticmethod
    def generate_all(ml_model, output_dir, groups=None, data_store=None,
                     preprocessor=None, fixed_points=3694, pixel_start=0):
        """
        Generate all report figures and save to output_dir.
        Returns list of saved file paths.
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        os.makedirs(output_dir, exist_ok=True)
        saved_files = []
        
        classes = list(ml_model.classes)
        y_true = ml_model.y_raw
        y_pred = ml_model.cv_predictions
        cv_scores = ml_model.cv_scores
        pipeline = ml_model.model
        X = ml_model.X_processed
        
        # --- 1. Confusion Matrix ---
        fig, ax = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes, ax=ax,
                    linewidths=0.5, linecolor='white',
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_xlabel('Predicted Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Class', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix (Cross-Validation)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(output_dir, '1_confusion_matrix.png')
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved_files.append(path)
        
        # --- 2. Classification Report ---
        report = classification_report(y_true, y_pred, labels=classes, output_dict=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis('off')
        
        headers = ['Class', 'Precision', 'Recall', 'F1-Score', 'Support']
        rows = []
        for cls in classes:
            r = report[cls]
            rows.append([cls, f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                        f"{r['f1-score']:.3f}", f"{int(r['support'])}"])
        
        # Add overall accuracy row
        rows.append(['', '', '', '', ''])
        rows.append(['Overall Accuracy', '', '', f"{report['accuracy']:.3f}",
                     f"{int(report['weighted avg']['support'])}"])
        
        table = ax.table(cellText=rows, colLabels=headers,
                        loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)
        
        # Style header
        for j in range(len(headers)):
            table[0, j].set_facecolor('#2563eb')
            table[0, j].set_text_props(color='white', fontweight='bold')
        
        # Alternate row colors
        for i in range(1, len(rows) + 1):
            for j in range(len(headers)):
                if i % 2 == 0:
                    table[i, j].set_facecolor('#f0f4ff')
        
        ax.set_title('Classification Report (Cross-Validation)', fontsize=14,
                     fontweight='bold', pad=20)
        plt.tight_layout()
        path = os.path.join(output_dir, '2_classification_report.png')
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved_files.append(path)
        
        # --- 3. PCA Scatter Plot ---
        if 'scaler' in pipeline.named_steps:
            scaler = pipeline.named_steps['scaler']
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        # Always compute a 2D PCA for visualization
        pca_viz = PCA(n_components=min(2, X_scaled.shape[1]))
        X_pca = pca_viz.fit_transform(X_scaled)
        
        fig, ax = plt.subplots(figsize=(9, 7))
        colors = ['#2563eb', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
                  '#ec4899', '#06b6d4', '#84cc16']
        
        for idx, cls in enumerate(classes):
            mask = np.array(y_true) == cls
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                      c=colors[idx % len(colors)], label=cls,
                      alpha=0.7, s=50, edgecolors='white', linewidth=0.5)
        
        ax.set_xlabel(f'PC1 ({pca_viz.explained_variance_ratio_[0]*100:.1f}%)',
                     fontsize=12, fontweight='bold')
        ax.set_ylabel(f'PC2 ({pca_viz.explained_variance_ratio_[1]*100:.1f}%)',
                     fontsize=12, fontweight='bold')
        ax.set_title('PCA Scatter Plot — Tea Class Separation', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(output_dir, '3_pca_scatter.png')
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved_files.append(path)
        
        # --- 4. PCA Explained Variance ---
        pca_full = PCA(n_components=min(20, X_scaled.shape[1]))
        pca_full.fit(X_scaled)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100
        n_comp = len(cum_var)
        
        ax.bar(range(1, n_comp + 1), pca_full.explained_variance_ratio_ * 100,
               color='#2563eb', alpha=0.7, label='Individual')
        ax.plot(range(1, n_comp + 1), cum_var, 'o-', color='#ef4444',
                linewidth=2, markersize=6, label='Cumulative')
        ax.axhline(y=95, color='#10b981', linestyle='--', alpha=0.7, label='95% threshold')
        
        ax.set_xlabel('Principal Component', fontsize=12, fontweight='bold')
        ax.set_ylabel('Explained Variance (%)', fontsize=12, fontweight='bold')
        ax.set_title('PCA Explained Variance', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_xticks(range(1, n_comp + 1))
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        path = os.path.join(output_dir, '4_pca_explained_variance.png')
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved_files.append(path)
        
        # --- 5. Per-Class Spectral Overlay ---
        if groups and data_store and preprocessor:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            for idx, (group_name, info) in enumerate(groups.items()):
                valid_ids = [i for i in info['ids'] if i in data_store]
                if not valid_ids:
                    continue
                
                min_wl = min([data_store[i]['wl'].min() for i in valid_ids])
                max_wl = max([data_store[i]['wl'].max() for i in valid_ids])
                grid = np.linspace(min_wl, max_wl, fixed_points)
                signals = preprocessor.get_interpolated_data(valid_ids, grid, data_store)
                
                # Trim to match pixel_start
                if pixel_start > 0:
                    signals = [s[pixel_start:] for s in signals]
                    grid = grid[pixel_start:]
                
                mean_signal = np.mean(signals, axis=0)
                std_signal = np.std(signals, axis=0)
                
                color = colors[idx % len(colors)]
                ax.plot(range(len(mean_signal)), mean_signal,
                       color=color, label=group_name, linewidth=1.5)
                ax.fill_between(range(len(mean_signal)),
                               mean_signal - std_signal,
                               mean_signal + std_signal,
                               alpha=0.15, color=color)
            
            ax.set_xlabel('Pixel Index', fontsize=12, fontweight='bold')
            ax.set_ylabel('Intensity', fontsize=12, fontweight='bold')
            ax.set_title('Mean Spectra by Tea Class (±1 SD)', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            path = os.path.join(output_dir, '5_spectra_overlay.png')
            fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            saved_files.append(path)
        
        # --- 6. CV Fold Accuracy Bar Chart ---
        fig, ax = plt.subplots(figsize=(7, 5))
        fold_nums = range(1, len(cv_scores) + 1)
        bar_colors = ['#2563eb' if s >= np.mean(cv_scores) else '#94a3b8' for s in cv_scores]
        
        bars = ax.bar(fold_nums, cv_scores * 100, color=bar_colors,
                     edgecolor='white', linewidth=1)
        ax.axhline(y=np.mean(cv_scores) * 100, color='#ef4444', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(cv_scores)*100:.1f}%')
        
        # Add value labels on bars
        for bar, score in zip(bars, cv_scores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                   f'{score*100:.1f}%', ha='center', va='bottom', fontsize=10,
                   fontweight='bold')
        
        ax.set_xlabel('CV Fold', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title('Cross-Validation Accuracy per Fold', fontsize=14, fontweight='bold')
        ax.set_xticks(fold_nums)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        path = os.path.join(output_dir, '6_cv_fold_accuracy.png')
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved_files.append(path)
        
        return saved_files

