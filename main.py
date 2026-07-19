"""
Main Application Controller - Integrates GUI, ML, and Plotting modules
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import uuid
from datetime import datetime
import numpy as np

from gui import SpectralAnalyzerGUI
from plotting import PlotManager, PreprocessingManager
from ml import MLTrainer, ESP32Exporter, PCAExporter, MLModel, ReportGenerator
from utils import (
    LoggingManager, DataValidator, FileLoader, AutoGroupDetector,
    ColorPalette, PackageInstaller, WindowManager
)


class SpectralAnalyzer:
    """Main application controller"""
    
    def __init__(self, root):
        """Initialize application"""
        self.root = root
        
        # Initialize utilities
        self.logger = LoggingManager()
        self.logger.log_operation("Application Start")
        
        # Data structures
        self.data_store = {}  # {file_id: DataFrame}
        self.groups = {}      # {group_name: {'ids': [...], 'color': '#...'}}
        self.archived_ids = set()
        
        # ML state
        self.ml_trainer = None
        self.preprocessor = PreprocessingManager()
        self.current_model = None
        self.fixed_points = 3694
        self.pixel_start = 1000     # Skip noisy pixels 0-999
        
        # GUI state variables
        self.norm_type = tk.StringVar(value="None")
        self.line_width = tk.DoubleVar(value=1.5)
        
        # Initialize GUI
        self.gui = SpectralAnalyzerGUI(root, self._get_callback_handlers())
        
        # Initialize ML trainer
        self.ml_trainer = MLTrainer(self.preprocessor, self.logger)
        
        # Initial model parameters update
        self.update_model_parameters()
        
        # Setup DPI awareness
        WindowManager.enable_high_dpi(root)
        
        self.logger.log_operation("UI Initialized")

    def _get_callback_handlers(self):
        """Get dictionary of callback handlers for GUI"""
        return {
            'upload_files': self.upload_files,
            'process_folder': self.process_folder,
            'remove_selected': self.remove_selected_files,
            'archive_selected': self.archive_selected,
            'plot_data': self.plot_data,
            'export_plot': self.export_plot,
            'update_plot_style': self.update_plot_style,
            'train_model': self.train_model,

            'update_model_params': self.update_model_parameters,
            'toggle_savgol': self.toggle_savgol,
            'export_for_esp32': self.export_for_esp32,
            'generate_report': self.generate_report,
        }

    # ================= FILE OPERATIONS =================
    
    def load_single_file(self, file_path):
        """Load and validate a single spectral file"""
        try:
            self.logger.log_operation("Load File", f"Loading: {file_path}")

            # Load file
            df = FileLoader.load_file(file_path)
            clean_df = df.dropna()

            # Validate
            validation = DataValidator.validate_dataframe(clean_df, file_path)

            if not validation.is_valid:
                self.logger.log_error(f"Validation failed for {file_path}")
                messagebox.showwarning("Validation Failed",
                                     f"{os.path.basename(file_path)}:\n" + 
                                     "\n".join(validation.issues))
                return False

            if clean_df.empty:
                return False

            # Store data
            file_id = str(uuid.uuid4())
            fname = os.path.basename(file_path)
            self.data_store[file_id] = clean_df

            # Auto-group
            group_name = AutoGroupDetector.detect_group(fname)
            if group_name not in self.groups:
                new_color = ColorPalette.get_random_color()
                self.groups[group_name] = {"ids": [file_id], "color": new_color}
            else:
                self.groups[group_name]["ids"].append(file_id)

            # Add to GUI
            self.gui.add_to_tree(file_id, fname, len(clean_df), group_name)

            self.logger.log_operation("File Loaded", f"Success: {file_path}")
            return True

        except Exception as e:
            self.logger.log_error(f"Error loading {file_path}: {e}")
            messagebox.showerror("Load Error", 
                               f"Failed to load {file_path}\n\nError: {str(e)}")
            return False

    def upload_files(self):
        """Upload files dialog"""
        files = filedialog.askopenfilenames(
            filetypes=[("Spectra", "*.csv *.asc *.txt *.dat *.prn"),
                      ("All files", "*.*")]
        )
        if not files:
            return

        self.gui.progress_var.set(0)
        total = len(files)
        success_count = 0

        for idx, f in enumerate(files):
            if self.load_single_file(f):
                success_count += 1
            self.gui.progress_var.set((idx + 1) / total * 100)
            self.root.update()

        self.gui.progress_var.set(0)
        self.gui.update_status(f"Loaded {success_count}/{total} files")
        self.plot_data()

        self.logger.log_operation("Upload Files", f"Loaded {success_count} files")

    def process_folder(self):
        """Process entire folder"""
        folder = filedialog.askdirectory(title="Select Folder")
        if not folder:
            return

        extensions = ['.csv', '.asc', '.txt', '.dat', '.prn']
        files = []

        for root_dir, _, filenames in os.walk(folder):
            for f in filenames:
                if any(f.lower().endswith(ext) for ext in extensions):
                    files.append(os.path.join(root_dir, f))

        if not files:
            messagebox.showinfo("No Files", f"No spectral files found in {folder}")
            return

        self.gui.progress_var.set(0)
        total = len(files)
        success_count = 0

        for idx, f in enumerate(files):
            if self.load_single_file(f):
                success_count += 1
            self.gui.progress_var.set((idx + 1) / total * 100)
            self.root.update()

        self.gui.progress_var.set(0)
        self.gui.update_status(f"Processed {success_count}/{total} files")
        self.plot_data()

        self.logger.log_operation("Process Folder",
                                f"Processed {success_count} files from {folder}")

    def remove_selected_files(self):
        """Remove selected files"""
        sel = self.gui.get_tree_selection()
        if not sel:
            return

        if not messagebox.askyesno("Confirm", f"Remove {len(sel)} selected files?"):
            return

        for file_id in sel:
            self._remove_single_file(file_id)

        self.gui.update_status(f"Removed {len(sel)} files")
        self.plot_data()

    def _remove_single_file(self, file_id):
        """Remove a single file"""
        if file_id in self.data_store:
            del self.data_store[file_id]

            # Remove from groups
            for group_name in list(self.groups.keys()):
                if file_id in self.groups[group_name]['ids']:
                    self.groups[group_name]['ids'].remove(file_id)
                    if not self.groups[group_name]['ids']:
                        del self.groups[group_name]

            # Remove from GUI
            self.gui.remove_from_tree(file_id)
            
            # Clear cache
            self.preprocessor.clear_cache()

    def archive_selected(self):
        """Archive selected files"""
        sel = self.gui.get_tree_selection()
        if not sel:
            return

        for fid in sel:
            self.gui.remove_from_tree(fid)
            self.archived_ids.add(fid)

        self.gui.update_status(f"Archived {len(sel)} files")

    # ================= PLOTTING =================
    
    def plot_data(self):
        """Plot spectral data"""
        if not self.groups:
            self.gui.ax.clear()
            PlotManager.setup_modern_plot(self.gui.ax, self.gui.fig)
            self.gui.canvas.draw()
            return

        PlotManager.plot_spectral_data(
            self.gui.ax, self.gui.fig,
            self.groups, self.data_store, self.fixed_points,
            self.preprocessor,
            show_grid=self.gui.show_grid.get(),
            show_legend=self.gui.show_legend.get(),
            show_confidence=self.gui.show_confidence.get(),
            line_width=self.line_width.get(),
            norm_type=self.norm_type.get(),
            use_savgol=self.gui.use_savgol.get(),
            savgol_window=self.gui.savgol_window.get(),
            savgol_order=self.gui.savgol_order.get()
        )

        self.gui.canvas.draw()
        self.gui.update_status("Plot updated")

    def update_plot_style(self):
        """Update plot styling"""
        PlotManager.update_plot_style(
            self.gui.ax, self.gui.canvas,
            show_grid=self.gui.show_grid.get(),
            show_legend=self.gui.show_legend.get(),
            line_width=self.line_width.get()
        )

    def export_plot(self):
        """Export plot to file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            initialfile=f"spectral_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

        if file_path:
            PlotManager.export_plot(self.gui.fig, file_path)
            messagebox.showinfo("Success", f"Plot saved to:\n{file_path}")
            self.logger.log_operation("Export Plot", f"Saved: {file_path}")

    def toggle_savgol(self):
        """Toggle Savitzky-Golay settings visibility"""
        if self.gui.use_savgol.get():
            self.gui.savgol_frame.pack(fill=tk.X, pady=(5, 0))
        else:
            self.gui.savgol_frame.pack_forget()

    # ================= ML METHODS =================
    
    def update_model_parameters(self):
        """Update model parameters based on selection"""
        # SVM configuration is handled statically in GUI
        pass

    def train_model(self):
        """Train the selected model"""
        if len(self.groups) < 2:
            messagebox.showerror("Error", "Need at least 2 groups to train.")
            return

        self.gui.lbl_ml_status.config(text="Status: Processing...", 
                                     foreground=self.gui.colors['warning'])
        self.root.update()

        try:
            # Prepare data
            X_raw, y_raw, grid = self.ml_trainer.prepare_training_data(
                self.groups, self.data_store, self.fixed_points, self.pixel_start
            )

            # Train model
            model_type = "SVM" # Force model type
            
            # Get parameters from GUI
            kwargs = {
                'model_type': model_type,
                'use_pca': self.gui.use_pca.get(),
                'use_snv': self.gui.use_snv.get(),
                'use_savgol': self.gui.use_savgol.get(),
                'savgol_window': self.gui.savgol_window.get(),
                'savgol_order': self.gui.savgol_order.get(),
                'test_split': self.gui.test_split_pct.get(),
                'cv_folds': self.gui.cv_folds.get(),
                'svm_kernel': self.gui.svm_kernel.get(),
                'svm_c': self.gui.svm_c.get(),
                'feature_method': self.gui.feature_method.get(),
                'feature_bins': self.gui.feature_bins.get()
            }

            ml_model = self.ml_trainer.train_model(X_raw, y_raw, **kwargs)
            self.current_model = ml_model

            # Update UI
            perf = ml_model.performance_metrics
            cv_acc = perf['cv_accuracy']
            
            self.gui.lbl_ml_status.config(
                text=f"Status: Trained ({model_type})",
                foreground=self.gui.colors['success']
            )
            self.gui.lbl_accuracy.config(text=f"CV Accuracy: {cv_acc:.1f}% (±{perf['cv_std']:.1f}%)")

            # Show results
            msg = f"""Model Training Complete!

Algorithm: {model_type}
CV Accuracy: {cv_acc:.1f}% (±{perf['cv_std']:.1f}%)
Training Time: {perf['training_time']:.1f}s
Samples: {perf['n_samples']}, Features: {perf['n_features']}

Ready for ESP32 export!"""

            messagebox.showinfo("Training Complete", msg)

        except Exception as e:
            self.logger.log_error(f"Training failed: {e}")
            messagebox.showerror("Training Failed", str(e))
            self.gui.lbl_ml_status.config(text="Status: Error", 
                                         foreground=self.gui.colors['danger'])

    # ================= ESP32 EXPORT =================
    
    def export_for_esp32(self):
        """Export model for ESP32 using micromlgen"""
        if self.current_model is None:
            messagebox.showwarning("Error", "Train a model first!")
            return

        # Get class names from the trained model
        class_names = list(self.current_model.classes)
        
        # Generate SVM C code
        c_code = ESP32Exporter.generate_header(self.current_model, class_names)
        
        # Check for errors
        if c_code.startswith("// Error"):
            messagebox.showerror("Export Error", c_code.replace("// ", ""))
            return
        
        # Ask user for save location
        file_path = filedialog.asksaveasfilename(
            defaultextension=".h",
            filetypes=[("C Header", "*.h"), ("All files", "*.*")],
            initialfile=f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.h",
            title="Save ESP32 Model"
        )
        
        if not file_path:
            return
        
        # Save the SVM model file
        try:
            with open(file_path, 'w') as f:
                f.write(c_code)
            
            saved_files = [file_path]
            
            # Also export PCA/Scaler parameters if available
            if self.current_model.scaler_mean is not None:
                pca_code = PCAExporter.generate_header(self.current_model)
                
                if not pca_code.startswith("// Error"):
                    # Save pca_params.h in same directory
                    pca_path = os.path.join(os.path.dirname(file_path), "pca_params.h")
                    with open(pca_path, 'w') as f:
                        f.write(pca_code)
                    saved_files.append(pca_path)
            
            # Calculate file sizes
            sizes = []
            for fp in saved_files:
                size_kb = os.path.getsize(fp) / 1024
                sizes.append(f"{os.path.basename(fp)}: {size_kb:.1f} KB")
            
            pca_msg = ""
            if self.current_model.pca_components is not None:
                pca_msg = f"PCA Components: {self.current_model.pca_components.shape[0]}\n"
            
            messagebox.showinfo(
                "Export Successful",
                f"ESP32 files exported:\n\n" +
                "\n".join(sizes) + "\n\n" +
                f"Classes: {', '.join(class_names)}\n" +
                pca_msg + "\n"
                "Copy these files to your ESP32 project."
            )
            self.logger.log_operation("ESP32 Export", f"Saved: {', '.join(saved_files)}")
            
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save file:\n{str(e)}")

    def generate_report(self):
        """Generate presentation-ready report figures"""
        if self.current_model is None:
            messagebox.showwarning("Error", "Train a model first!")
            return
        
        if self.current_model.cv_predictions is None:
            messagebox.showwarning("Error", "No CV predictions available. Retrain the model.")
            return
        
        # Ask user for output directory
        output_dir = filedialog.askdirectory(title="Select Folder to Save Report Figures")
        if not output_dir:
            return
        
        self.gui.update_status("Generating report...")
        self.root.update()
        
        try:
            saved_files = ReportGenerator.generate_all(
                ml_model=self.current_model,
                output_dir=output_dir,
                groups=self.groups,
                data_store=self.data_store,
                preprocessor=self.preprocessor,
                fixed_points=self.fixed_points,
                pixel_start=self.pixel_start
            )
            
            file_list = "\n".join([os.path.basename(f) for f in saved_files])
            messagebox.showinfo(
                "Report Generated",
                f"Saved {len(saved_files)} figures to:\n{output_dir}\n\n{file_list}"
            )
            self.gui.update_status(f"Report: {len(saved_files)} figures saved")
            self.logger.log_operation("Generate Report", f"Saved {len(saved_files)} figures to {output_dir}")
            
        except Exception as e:
            self.logger.log_error(f"Report generation failed: {e}")
            messagebox.showerror("Report Error", f"Failed to generate report:\n{str(e)}")


# ================= MAIN ENTRY POINT =================

def main():
    """Main entry point"""
    # Check and install packages
    PackageInstaller.check_and_install()
    
    # Create and run application
    root = tk.Tk()
    app = SpectralAnalyzer(root)
    
    # Center window
    WindowManager.center_window(root)
    
    # Start main loop
    root.mainloop()


if __name__ == "__main__":
    main()
