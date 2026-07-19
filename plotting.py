"""
Plotting and Preprocessing Module - Handles data visualization and signal processing
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from scipy.signal import savgol_filter
import matplotlib
import warnings

warnings.filterwarnings('ignore')
matplotlib.use('TkAgg')


class PlotManager:
    """Handles all plotting operations"""
    
    @staticmethod
    def create_figure(figsize=(10, 6), dpi=100):
        """Create a new figure with modern styling"""
        fig = Figure(figsize=figsize, dpi=dpi, facecolor='white')
        ax = fig.add_subplot(111)
        PlotManager.setup_modern_plot(ax, fig)
        return fig, ax

    @staticmethod
    def setup_modern_plot(ax, fig):
        """Setup modern plot styling"""
        ax.set_xlabel("Wavelength (nm)", fontsize=11, fontweight='medium')
        ax.set_ylabel("Intensity", fontsize=11, fontweight='medium')
        ax.set_title("Spectral Analysis", fontsize=13, fontweight='bold', pad=15)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_facecolor('#f8fafc')
        fig.tight_layout(pad=3.0)

    @staticmethod
    def plot_spectral_data(ax, fig, groups, data_store, fixed_points, 
                          preprocessor, show_grid=True, show_legend=True, 
                          show_confidence=True, line_width=1.5, 
                          norm_type="None", use_savgol=False, 
                          savgol_window=11, savgol_order=3):
        """
        Plot spectral data for all groups
        
        Args:
            ax: Matplotlib axis
            fig: Matplotlib figure
            groups: Dict of groups with their data
            data_store: Dict of spectral data
            fixed_points: Number of interpolation points
            preprocessor: PreprocessingManager instance
            show_grid: Boolean to show grid
            show_legend: Boolean to show legend
            show_confidence: Boolean to show confidence intervals
            line_width: Line width for plots
            norm_type: Normalization type
            use_savgol: Boolean to apply Savitzky-Golay filter
            savgol_window: Savitzky-Golay window size
            savgol_order: Savitzky-Golay order
        """
        ax.clear()
        PlotManager.setup_modern_plot(ax, fig)

        if not groups:
            return

        group_means = {}
        group_stds = {}
        grids = {}

        for group_name, info in groups.items():
            ids = [x for x in info["ids"] if x in data_store]
            if not ids:
                continue

            # Create interpolation grid
            wl_min = min([data_store[i]['wl'].min() for i in ids])
            wl_max = max([data_store[i]['wl'].max() for i in ids])
            grid = np.linspace(wl_min, wl_max, fixed_points)
            grids[group_name] = grid

            # Get interpolated data
            sample_matrix = preprocessor.get_interpolated_data(ids, grid, data_store)

            if sample_matrix.size == 0:
                continue

            # Calculate statistics
            mean_spectrum = np.nanmean(sample_matrix, axis=0)
            std_spectrum = np.nanstd(sample_matrix, axis=0)

            # Apply Savitzky-Golay filter if enabled
            if use_savgol:
                if savgol_window > savgol_order and savgol_window <= len(mean_spectrum):
                    try:
                        mean_spectrum = savgol_filter(mean_spectrum, savgol_window, savgol_order)
                    except:
                        pass

            # Apply normalization
            mean_spectrum, std_spectrum = PreprocessingManager.apply_normalization(
                mean_spectrum, std_spectrum, grid, norm_type
            )

            group_means[group_name] = mean_spectrum
            group_stds[group_name] = std_spectrum

        # Plot all groups
        for group_name in group_means:
            color = groups[group_name]["color"]
            
            # Plot mean spectrum
            ax.plot(grids[group_name], group_means[group_name],
                   label=f"{group_name} (n={len(groups[group_name]['ids'])})",
                   color=color, linewidth=line_width, zorder=3)

            # Plot confidence interval
            if show_confidence and len(groups[group_name]["ids"]) > 1:
                ax.fill_between(grids[group_name],
                               group_means[group_name] - group_stds[group_name],
                               group_means[group_name] + group_stds[group_name],
                               color=color, alpha=0.15, zorder=2)

        # Update plot style
        ax.grid(show_grid, alpha=0.3, linestyle='--', linewidth=0.5)

        if show_legend and group_means:
            ax.legend(loc='best', fontsize=9, framealpha=0.9, edgecolor='none')

        fig.tight_layout(pad=3.0)

    @staticmethod
    def update_plot_style(ax, canvas, show_grid=True, show_legend=True, line_width=1.5):
        """Update plot styling"""
        ax.grid(show_grid, alpha=0.3, linestyle='--', linewidth=0.5)

        if not show_legend:
            if ax.get_legend():
                ax.get_legend().remove()
        elif show_legend and not ax.get_legend():
            # Restore legend if valid handles exist
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc='best', fontsize=9, framealpha=0.9, edgecolor='none')

        # Update line widths
        for line in ax.get_lines():
            if line.get_linestyle() not in ['--', '-.', ':']:
                line.set_linewidth(line_width)

        canvas.draw()

    @staticmethod
    def export_plot(fig, file_path):
        """Export plot to file"""
        fig.savefig(file_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')


class PreprocessingManager:
    """Handles data preprocessing and normalization"""
    
    def __init__(self, cache_max_size=100):
        """Initialize preprocessing manager"""
        self.interpolation_cache = {}
        self.cache_max_size = cache_max_size

    def get_interpolated_data(self, id_list, grid, data_store):
        """
        Get interpolated spectral data with caching
        
        Args:
            id_list: List of data IDs
            grid: Interpolation grid
            data_store: Dict of spectral data
            
        Returns:
            numpy array of interpolated spectra
        """
        if not id_list:
            return np.array([])

        sorted_ids = tuple(sorted(id_list))
        grid_key = tuple(grid)
        cache_key = (sorted_ids, grid_key)

        if cache_key in self.interpolation_cache:
            return self.interpolation_cache[cache_key]

        from scipy.interpolate import interp1d
        
        spectra = []
        for file_id in id_list:
            if file_id not in data_store:
                continue

            df = data_store[file_id]
            if len(df) < 2:
                continue

            try:
                f = interp1d(df['wl'].values, df['int'].values,
                           bounds_error=False, fill_value=0,
                           assume_sorted=True)
                spectra.append(f(grid))
            except Exception as e:
                print(f"Interpolation error for {file_id}: {e}")
                continue

        result = np.array(spectra) if spectra else np.array([])

        # Cache result if size is reasonable
        if result.size > 0 and len(self.interpolation_cache) < self.cache_max_size:
            self.interpolation_cache[cache_key] = result

        return result

    def clear_cache(self):
        """Clear interpolation cache"""
        self.interpolation_cache.clear()

    @staticmethod
    def apply_normalization(mean_spectrum, std_spectrum, grid, norm_type="None"):
        """
        Apply normalization to spectra
        
        Args:
            mean_spectrum: Mean spectral values
            std_spectrum: Standard deviation of spectral values
            grid: Wavelength grid
            norm_type: Type of normalization ("None", "Group Max", "Area Normalize")
            
        Returns:
            Tuple of (normalized mean, normalized std)
        """
        if norm_type == "None":
            return mean_spectrum, std_spectrum
        
        elif norm_type == "Group Max":
            group_max = np.nanmax(np.abs(mean_spectrum)) if len(mean_spectrum) > 0 else 1.0
            if group_max != 0:
                return mean_spectrum / group_max, std_spectrum / group_max
        
        elif norm_type == "Area Normalize":
            area = np.trapz(np.abs(mean_spectrum), grid)
            if area != 0:
                return mean_spectrum / area, std_spectrum / area

        return mean_spectrum, std_spectrum

    @staticmethod
    def preprocess_signals(signals, use_snv=False, use_savgol=False, 
                          savgol_window=11, savgol_order=3):
        """
        Apply preprocessing to signals
        
        Args:
            signals: Input signal matrix (n_samples x n_features)
            use_snv: Apply Standard Normal Variate normalization
            use_savgol: Apply Savitzky-Golay filter
            savgol_window: Window size for Savitzky-Golay
            savgol_order: Order for Savitzky-Golay
            
        Returns:
            Preprocessed signal matrix
        """
        X_out = signals.copy()

        # Apply SNV if enabled
        if use_snv and X_out.shape[0] > 0:
            means = np.mean(X_out, axis=1, keepdims=True)
            stds = np.std(X_out, axis=1, keepdims=True)
            stds[stds == 0] = 1
            X_out = (X_out - means) / stds

        # Apply Savitzky-Golay filter if enabled
        if use_savgol:
            if savgol_window > savgol_order:
                for i in range(X_out.shape[0]):
                    if savgol_window <= len(X_out[i]):
                        try:
                            X_out[i] = savgol_filter(X_out[i], savgol_window, savgol_order)
                        except:
                            pass

        return X_out

    @staticmethod
    def extract_features(signals, method='none', bins=64):
        """
        Extract features from signals
        
        Args:
            signals: Input signal matrix (n_samples x n_features)
            method: 'none', 'fft', or 'band_energy'
            bins: Number of bins for band energy
            
        Returns:
            Feature matrix
        """
        if method == 'none':
            return signals
            
        elif method == 'fft':
            # Compute FFT magnitude (positive frequencies only)
            padding_factor = 256 # Helps with FFT resolution if needed
            fft_vals = np.abs(np.fft.rfft(signals, axis=1))
            # Remove DC component (0th index) if desired, but keeping it is strictly safer.
            # Usually DC is just mean offset. 
            return fft_vals

        elif method == 'band_energy':
            # Divide spectrum into equal bins and sum energy
            n_samples, n_points = signals.shape
            
            # Ensure bins doesn't exceed points
            bins = min(bins, n_points)
            
            # Reshape roughly to (samples, bins, points_per_bin)
            # We use array_split to handle uneven division
            X_binned = np.zeros((n_samples, bins))
            
            splits = np.array_split(signals, bins, axis=1)
            for i, chunk in enumerate(splits):
                # Sum of absolute values (area under curve approx) or Mean
                X_binned[:, i] = np.sum(np.abs(chunk), axis=1)
                
            return X_binned
            
        return signals

    @staticmethod
    def calculate_snr(df):
        """
        Calculate Signal-to-Noise Ratio
        
        Args:
            df: DataFrame with 'int' column
            
        Returns:
            SNR value
        """
        if len(df) < 2:
            return 0
        signal = np.mean(df['int'])
        noise = np.std(df['int'])
        return signal / noise if noise > 0 else 0

    @staticmethod
    def calculate_quality_score(df):
        """
        Calculate overall quality score (0-100)
        
        Args:
            df: DataFrame with spectral data
            
        Returns:
            Quality score 0-100
        """
        scores = []

        # SNR component (0-40 points)
        snr = PreprocessingManager.calculate_snr(df)
        snr_score = min(40, snr * 2)
        scores.append(snr_score)

        # Data points component (0-30 points)
        point_score = min(30, len(df) / 1000 * 30)
        scores.append(point_score)

        # Range component (0-30 points)
        wl_range = df['wl'].max() - df['wl'].min()
        range_score = min(30, wl_range / 500 * 30)
        scores.append(range_score)

        return sum(scores)
