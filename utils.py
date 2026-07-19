"""
Shared Utilities and Logging Module
"""

import logging
import os
from datetime import datetime
from dataclasses import dataclass
from typing import List
import warnings
import pandas as pd
import numpy as np
import sys
import subprocess
import random

warnings.filterwarnings('ignore')


class LoggingManager:
    """Centralized logging for the application"""
    
    def __init__(self, log_dir='logs'):
        """Initialize logging manager"""
        self.logger = logging.getLogger('SpectralAnalysis')
        self.log_dir = log_dir
        self.setup_logging()

    def setup_logging(self):
        """Setup comprehensive logging"""
        os.makedirs(self.log_dir, exist_ok=True)

        file_handler = logging.FileHandler(
            os.path.join(self.log_dir, 
                        f'spectral_analysis_{datetime.now().strftime("%Y%m%d")}.log')
        )
        file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        self.logger.setLevel(logging.DEBUG)

    def log_operation(self, operation: str, details: str = ""):
        """Log user operations"""
        self.logger.info(f"Operation: {operation} - {details}")

    def log_error(self, error_msg: str, exc_info: bool = True):
        """Log errors with traceback"""
        self.logger.error(error_msg, exc_info=exc_info)

    def log_warning(self, warning_msg: str):
        """Log warnings"""
        self.logger.warning(warning_msg)


@dataclass
class DataValidationResult:
    """Result of data validation"""
    is_valid: bool
    issues: List[str]
    warnings: List[str]
    suggestions: List[str]


class DataValidator:
    """Validate spectral data for consistency"""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame, source: str = "") -> DataValidationResult:
        """
        Validate a single dataframe
        
        Args:
            df: DataFrame to validate
            source: Source file name for logging
            
        Returns:
            DataValidationResult with validation status and issues
        """
        issues = []
        warnings = []
        suggestions = []

        if df.empty:
            issues.append("Empty dataframe")
            return DataValidationResult(False, issues, warnings, suggestions)

        if 'wl' not in df.columns or 'int' not in df.columns:
            issues.append("Missing required columns (wl, int)")

        if df.isnull().any().any():
            nan_count = df.isnull().sum().sum()
            warnings.append(f"Contains {nan_count} NaN values")
            suggestions.append("Consider using interpolation or removal")

        if df.duplicated().any():
            dup_count = df.duplicated().sum()
            warnings.append(f"Contains {dup_count} duplicate rows")
            suggestions.append("Remove duplicates to improve accuracy")

        if not df['wl'].is_monotonic_increasing:
            warnings.append("Wavelength not strictly increasing")
            suggestions.append("Sort data by wavelength")

        intensity_range = df['int'].max() - df['int'].min()
        if intensity_range < 1e-6:
            warnings.append("Very small intensity range")

        if len(df) < 10:
            warnings.append("Very few data points (<10)")
            suggestions.append("Consider higher resolution acquisition")

        is_valid = len(issues) == 0
        return DataValidationResult(is_valid, issues, warnings, suggestions)


class FileLoader:
    """Handle loading spectral files in various formats"""
    
    @staticmethod
    def load_csv(file_path):
        """Load CSV file"""
        df = pd.read_csv(file_path, header=None).iloc[:, :2]
        df.columns = ["wl", "int"]
        return df

    @staticmethod
    def load_asc(file_path):
        """Load ASC spectral file"""
        data = []
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or ':' in line:
                    continue
                try:
                    w, i = map(float, line.split()[:2])
                    data.append([w, i])
                except:
                    pass
        return pd.DataFrame(data, columns=["wl", "int"])

    @staticmethod
    def load_generic(file_path):
        """Try to load file with generic method"""
        try:
            df = pd.read_csv(file_path, sep=None, engine='python', header=None).iloc[:, :2]
            df.columns = ["wl", "int"]
            return df
        except:
            return FileLoader.load_asc(file_path)

    @staticmethod
    def load_file(file_path):
        """
        Load spectral file based on extension
        
        Args:
            file_path: Path to spectral file
            
        Returns:
            DataFrame with columns ['wl', 'int']
        """
        file_path_lower = file_path.lower()
        
        if file_path_lower.endswith(".csv"):
            return FileLoader.load_csv(file_path)
        elif file_path_lower.endswith(".asc"):
            return FileLoader.load_asc(file_path)
        else:
            return FileLoader.load_generic(file_path)


class AutoGroupDetector:
    """Automatically detect group membership from filename patterns"""
    
    PATTERNS = {
        'control': ['ctrl', 'control', 'blank', 'reference'],
        'sample': ['sample', 'test', 'specimen'],
        'calibration': ['cal', 'calibration', 'standard'],
        'buffer': ['buffer', 'background']
    }

    @staticmethod
    def detect_group(filename):
        """
        Auto-detect group from filename patterns
        
        Args:
            filename: Filename to analyze
            
        Returns:
            Group name (str)
        """
        filename_lower = filename.lower()
        
        for group, keywords in AutoGroupDetector.PATTERNS.items():
            if any(keyword in filename_lower for keyword in keywords):
                return group.capitalize()

        if '_' in filename:
            parts = filename.split('_')
            if parts[0].isalpha():
                return parts[0].capitalize()

        return "Ungrouped"


class ColorPalette:
    """Manage color assignments for groups"""
    
    DEFAULT_COLORS = [
        '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
        '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1'
    ]

    @staticmethod
    def get_random_color():
        """Get a random color from palette"""
        return random.choice(ColorPalette.DEFAULT_COLORS)

    @staticmethod
    def get_color_for_index(index):
        """Get color for specific index"""
        return ColorPalette.DEFAULT_COLORS[index % len(ColorPalette.DEFAULT_COLORS)]


class PackageInstaller:
    """Auto-install missing packages"""
    
    REQUIRED_PACKAGES = {
        'scikit-learn': 'sklearn',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'scipy': 'scipy',
        'numpy': 'numpy',
        'seaborn': 'seaborn'
    }

    @staticmethod
    def check_and_install():
        """Check for missing packages and install if needed"""
        missing = []
        for pkg, import_name in PackageInstaller.REQUIRED_PACKAGES.items():
            try:
                __import__(import_name)
            except ImportError:
                missing.append(pkg)

        if missing:
            print(f"Installing missing libraries: {missing}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
                print("Libraries installed successfully!")
                return True
            except Exception as e:
                print(f"Auto-install failed: {e}")
                return False
        return True

    @staticmethod
    def verify_ml_availability():
        """Verify ML libraries are available"""
        try:
            from sklearn.decomposition import PCA
            from sklearn.svm import SVC
            from sklearn.neural_network import MLPClassifier
            from sklearn.pipeline import make_pipeline
            from sklearn.model_selection import cross_val_score, train_test_split
            from sklearn.metrics import confusion_matrix, classification_report
            from sklearn.preprocessing import StandardScaler
            return True
        except ImportError:
            return False


class WindowManager:
    """Manage application windows and dialogs"""
    
    @staticmethod
    def center_window(root):
        """Center window on screen"""
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')

    @staticmethod
    def enable_high_dpi(root):
        """Enable high DPI support on Windows"""
        try:
            from ctypes import windll
            windll.shcore.SetProcessDpiAwareness(1)
        except:
            pass
