"""
GUI Module - Handles all user interface components
"""

import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import os
from datetime import datetime
from utils import LoggingManager


class UITheme:
    """Modern color palette and style definitions"""
    
    COLORS = {
        'primary': '#2563eb',      # Blue
        'secondary': '#64748b',    # Slate
        'success': '#10b981',      # Emerald
        'warning': '#f59e0b',      # Amber
        'danger': '#ef4444',       # Red
        'background': '#f8fafc',   # Light slate
        'card': '#ffffff',         # White
        'border': '#e2e8f0',       # Light gray
        'text': '#1e293b',         # Dark slate
        'text_light': '#64748b'    # Medium slate
    }

    @staticmethod
    def setup_styles(style):
        """Configure ttk styles"""
        style.configure('Title.TLabel', font=('Segoe UI', 12, 'bold'),
                       foreground=UITheme.COLORS['text'])
        style.configure('Subtitle.TLabel', font=('Segoe UI', 10),
                       foreground=UITheme.COLORS['text_light'])
        style.configure('Card.TFrame', background=UITheme.COLORS['card'],
                       relief='solid', borderwidth=1)
        style.configure('Primary.TButton', font=('Segoe UI', 9, 'bold'))
        style.configure('Secondary.TButton', font=('Segoe UI', 9))


class SpectralAnalyzerGUI:
    """Handles all GUI components and layout"""
    
    def __init__(self, root, callback_handlers):
        """
        Initialize GUI
        
        Args:
            root: Tkinter root window
            callback_handlers: Dict of callback functions for UI events
        """
        self.root = root
        self.root.title("Spectral Analyzer - ESP32 NN Edition")
        self.root.geometry("1600x900")
        self.callbacks = callback_handlers
        self.logger = LoggingManager()
        
        # Setup theme
        self.colors = UITheme.COLORS
        self.root.configure(bg=self.colors['background'])
        style = ttk.Style()
        UITheme.setup_styles(style)
        
        # Data structures for UI state
        self.tree = None
        self.fig = None
        self.ax = None
        self.canvas = None
        self.progress_bar = None
        self.status_bar = None
        self.progress_var = tk.DoubleVar()
        
        # ML status labels
        self.lbl_ml_status = None
        self.lbl_accuracy = None
        self.split_label = None
        
        # Model parameter frame
        self.model_params_frame = None
        self.savgol_frame = None
        
        # Build UI
        self.setup_modern_ui()
        self.setup_keyboard_shortcuts()

    def setup_modern_ui(self):
        """Setup modern, clean UI layout"""
        main_container = ttk.Frame(self.root, padding="10")
        main_container.pack(fill=tk.BOTH, expand=True)

        # Configure grid layout
        main_container.columnconfigure(0, weight=1)  # Left panel
        main_container.columnconfigure(1, weight=3)  # Center panel
        main_container.columnconfigure(2, weight=1)  # Right panel
        main_container.rowconfigure(0, weight=1)

        self._setup_left_panel(main_container)
        self._setup_center_panel(main_container)
        self._setup_right_panel(main_container)
        self._setup_status_bar()

    def _setup_left_panel(self, parent):
        """Setup left panel with file operations"""
        left_panel = ttk.Frame(parent, style='Card.TFrame', padding="10")
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # File Operations Section
        ttk.Label(left_panel, text="📁 File Operations",
                  style='Title.TLabel').pack(anchor="w", pady=(0, 10))

        btn_style = {'padding': '8', 'style': 'Primary.TButton'}
        ttk.Button(left_panel, text="Upload Files",
                   command=self.callbacks.get('upload_files'), **btn_style).pack(fill=tk.X, pady=2)
        ttk.Button(left_panel, text="Process Folder",
                   command=self.callbacks.get('process_folder'), **btn_style).pack(fill=tk.X, pady=2)

        ttk.Separator(left_panel, orient='horizontal').pack(fill=tk.X, pady=15)

        # File List
        ttk.Label(left_panel, text="📋 Active Files",
                  style='Title.TLabel').pack(anchor="w", pady=(0, 10))

        tree_frame = ttk.Frame(left_panel)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        v_scroll = ttk.Scrollbar(tree_frame)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        h_scroll = ttk.Scrollbar(tree_frame, orient="horizontal")
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.tree = ttk.Treeview(tree_frame, columns=("points", "group"),
                                yscrollcommand=v_scroll.set,
                                xscrollcommand=h_scroll.set,
                                selectmode="extended", height=15)

        self.tree.heading("#0", text="Filename", anchor="w")
        self.tree.heading("points", text="Points", anchor="center")
        self.tree.heading("group", text="Group", anchor="center")

        self.tree.column("#0", width=180, minwidth=120)
        self.tree.column("points", width=60, anchor="center")
        self.tree.column("group", width=100, anchor="center")

        self.tree.pack(fill=tk.BOTH, expand=True)
        v_scroll.config(command=self.tree.yview)
        h_scroll.config(command=self.tree.xview)

        # Treeview actions
        tree_actions = ttk.Frame(left_panel)
        tree_actions.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(tree_actions, text="Remove", command=self.callbacks.get('remove_selected'),
                   style='Secondary.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(tree_actions, text="Archive", command=self.callbacks.get('archive_selected'),
                   style='Secondary.TButton').pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))

    def _setup_center_panel(self, parent):
        """Setup center panel with plotting"""
        from plotting import PlotManager
        
        center_panel = ttk.Frame(parent, style='Card.TFrame', padding="10")
        center_panel.grid(row=0, column=1, sticky="nsew", padx=5)

        # Plot controls
        plot_controls = ttk.Frame(center_panel)
        plot_controls.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(plot_controls, text="Refresh Plot",
                   command=self.callbacks.get('plot_data'), style='Secondary.TButton').pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(plot_controls, text="Export Plot",
                   command=self.callbacks.get('export_plot'), style='Secondary.TButton').pack(side=tk.LEFT)

        # Style controls
        style_controls = ttk.Frame(plot_controls)
        style_controls.pack(side=tk.RIGHT)

        self.show_grid = tk.BooleanVar(value=True)
        self.show_legend = tk.BooleanVar(value=True)
        self.show_confidence = tk.BooleanVar(value=True)

        ttk.Checkbutton(style_controls, text="Grid", variable=self.show_grid,
                        command=self.callbacks.get('update_plot_style')).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(style_controls, text="Legend", variable=self.show_legend,
                        command=self.callbacks.get('update_plot_style')).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(style_controls, text="Confidence", variable=self.show_confidence,
                        command=self.callbacks.get('plot_data')).pack(side=tk.LEFT, padx=5)

        # Plot area
        self.fig, self.ax = PlotManager.create_figure()
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        
        self.canvas = FigureCanvasTkAgg(self.fig, center_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(center_panel)
        toolbar_frame.pack(fill=tk.X, pady=(5, 0))
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

    def _setup_right_panel(self, parent):
        """Setup right panel with ML controls"""
        right_panel = ttk.Frame(parent, style='Card.TFrame', padding="10")
        right_panel.grid(row=0, column=2, sticky="nsew", padx=(10, 0))

        # ML Section
        ttk.Label(right_panel, text="🤖 Machine Learning",
                  style='Title.TLabel').pack(anchor="w", pady=(0, 15))

        self._setup_model_selection(right_panel)
        self._setup_preprocessing(right_panel)
        self._setup_training_config(right_panel)
        self._setup_action_buttons(right_panel)
        self._setup_status_display(right_panel)
        self._setup_esp32_export(right_panel)

    def _setup_model_selection(self, parent):
        """Setup model selection controls"""
        model_frame = ttk.LabelFrame(parent, text="Model", padding="10")
        model_frame.pack(fill=tk.X, pady=(0, 15))

        self.model_type = tk.StringVar(value="SVM")
        ttk.Label(model_frame, text="Algorithm: SVM (Support Vector Machine)", 
                  font=("", 10, "bold")).pack(anchor="w")
        ttk.Label(model_frame, text="Optimized for ESP32 deployment",
                  foreground=self.colors['text_light']).pack(anchor="w", pady=(2, 0))

    def _setup_preprocessing(self, parent):
        """Setup preprocessing options"""
        preproc_frame = ttk.LabelFrame(parent, text="Preprocessing", padding="10")
        preproc_frame.pack(fill=tk.X, pady=(0, 15))

        self.use_pca = tk.BooleanVar(value=True)
        self.use_snv = tk.BooleanVar(value=False)
        self.use_savgol = tk.BooleanVar(value=False)
        self.savgol_window = tk.IntVar(value=11)
        self.savgol_order = tk.IntVar(value=3)

        ttk.Checkbutton(preproc_frame, text="Apply PCA (Dim. Red.)",
                        variable=self.use_pca).pack(anchor="w", pady=2)
        ttk.Checkbutton(preproc_frame, text="Apply SNV Normalization",
                        variable=self.use_snv).pack(anchor="w", pady=2)
        ttk.Checkbutton(preproc_frame, text="Apply Savitzky-Golay",
                        variable=self.use_savgol, 
                        command=lambda: self.callbacks.get('toggle_savgol')()).pack(anchor="w", pady=2)

        self.savgol_frame = ttk.Frame(preproc_frame)
        ttk.Label(self.savgol_frame, text="Win:").pack(side=tk.LEFT, padx=(5, 5))
        ttk.Spinbox(self.savgol_frame, from_=3, to=51, textvariable=self.savgol_window,
                    width=4).pack(side=tk.LEFT)
        ttk.Label(self.savgol_frame, text="Ord:").pack(side=tk.LEFT, padx=(5, 5))
        ttk.Spinbox(self.savgol_frame, from_=1, to=10, textvariable=self.savgol_order,
                    width=4).pack(side=tk.LEFT)

        # Feature Extraction
        ttk.Separator(preproc_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        ttk.Label(preproc_frame, text="Feature Extraction:").pack(anchor="w", pady=(0, 5))
        
        self.feature_method = tk.StringVar(value="none")
        self.feature_bins = tk.IntVar(value=64) # For band energy
        
        feat_combo = ttk.Combobox(preproc_frame, textvariable=self.feature_method,
                                 values=["none", "fft", "band_energy"], state="readonly")
        feat_combo.pack(fill=tk.X, pady=(0, 5))
        
        feat_config = ttk.Frame(preproc_frame)
        feat_config.pack(fill=tk.X)
        self.feat_bins_lbl = ttk.Label(feat_config, text="Bins:")
        self.feat_bins_lbl.pack(side=tk.LEFT, padx=(0, 5))
        self.feat_bins_spin = ttk.Spinbox(feat_config, from_=8, to=512, increment=8,
                                         textvariable=self.feature_bins, width=8)
        self.feat_bins_spin.pack(side=tk.LEFT)

        def update_feat_ui(event=None):
            if self.feature_method.get() == "band_energy":
                self.feat_bins_lbl.pack(side=tk.LEFT, padx=(0, 5))
                self.feat_bins_spin.pack(side=tk.LEFT)
            else:
                self.feat_bins_lbl.pack_forget()
                self.feat_bins_spin.pack_forget()
        
        feat_combo.bind('<<ComboboxSelected>>', update_feat_ui)
        update_feat_ui() # Initial state

    def _setup_training_config(self, parent):
        """Setup training configuration"""
        train_frame = ttk.LabelFrame(parent, text="Training Config", padding="10")
        train_frame.pack(fill=tk.X, pady=(0, 15))

        # SVM Parameters
        self.svm_kernel = tk.StringVar(value="linear")
        self.svm_c = tk.DoubleVar(value=1.0)

        self.test_split_pct = tk.DoubleVar(value=0.25)
        self.cv_folds = tk.IntVar(value=5)

        ttk.Label(train_frame, text="Test Split:").pack(anchor="w", pady=(0, 5))
        self.split_label = ttk.Label(train_frame, text=f"{self.test_split_pct.get() * 100:.0f}%")
        self.split_label.pack(anchor="e")

        def update_split_label(val):
            self.split_label.config(text=f"{float(val) * 100:.0f}%")

        split_scale = ttk.Scale(train_frame, from_=0.1, to=0.5, variable=self.test_split_pct,
                               orient='horizontal', command=update_split_label)
        split_scale.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(train_frame, text="CV Folds:").pack(anchor="w", pady=(10, 5))
        ttk.Spinbox(train_frame, from_=2, to=10, textvariable=self.cv_folds).pack(fill=tk.X)
        
        # SVM Config UI
        ttk.Separator(train_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        ttk.Label(train_frame, text="SVM Configuration", font=("", 10, "bold")).pack(anchor="w", pady=(5, 5))
        
        ttk.Label(train_frame, text="Kernel:").pack(anchor="w", pady=(0, 2))
        ttk.Combobox(train_frame, textvariable=self.svm_kernel, 
                     values=["linear", "rbf", "poly", "sigmoid"], state="readonly").pack(fill=tk.X, pady=(0, 5))
                     
        ttk.Label(train_frame, text="Regularization (C):").pack(anchor="w", pady=(0, 2))
        self.c_label = ttk.Label(train_frame, text=f"{self.svm_c.get():.1f}")
        self.c_label.pack(anchor="e")
        
        def update_c_label(val):
            self.c_label.config(text=f"{float(val):.2f}")
            
        ttk.Scale(train_frame, from_=0.1, to=10.0, variable=self.svm_c, 
                 orient='horizontal', command=update_c_label).pack(fill=tk.X, pady=(0, 5))

    def _setup_action_buttons(self, parent):
        """Setup action buttons"""
        action_frame = ttk.Frame(parent)
        action_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Button(action_frame, text="🚀 Train Model",
                   command=self.callbacks.get('train_model'), style='Primary.TButton').pack(fill=tk.X, pady=2)

    def _setup_status_display(self, parent):
        """Setup status display"""
        status_frame = ttk.LabelFrame(parent, text="Status", padding="10")
        status_frame.pack(fill=tk.X)

        self.lbl_ml_status = ttk.Label(status_frame, text="Status: Ready",
                                      foreground=self.colors['secondary'])
        self.lbl_ml_status.pack(anchor="w", pady=2)

        self.lbl_accuracy = ttk.Label(status_frame, text="Accuracy: N/A",
                                     font=('Segoe UI', 10, 'bold'))
        self.lbl_accuracy.pack(anchor="w", pady=2)

    def _setup_esp32_export(self, parent):
        """Setup ESP32 export section"""
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, pady=15)

        esp32_frame = ttk.Frame(parent)
        esp32_frame.pack(fill=tk.X)

        ttk.Button(esp32_frame, text="⚡ Export for ESP32",
                   command=self.callbacks.get('export_for_esp32'), 
                   style='Primary.TButton').pack(fill=tk.X, pady=2)
        
        ttk.Button(esp32_frame, text="📊 Generate Report",
                   command=self.callbacks.get('generate_report'), 
                   style='Primary.TButton').pack(fill=tk.X, pady=2)

    def _setup_status_bar(self):
        """Setup status bar and progress bar"""
        self.progress_bar = ttk.Progressbar(self.root, variable=self.progress_var, 
                                           maximum=100, mode='determinate')
        self.progress_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.status_bar = ttk.Label(self.root, text="Ready", relief=tk.SUNKEN, anchor=tk.W,
                                   background=self.colors['border'], foreground=self.colors['text'])
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts"""
        self.root.bind('<Control-o>', lambda e: self.callbacks.get('upload_files')())
        self.root.bind('<Control-s>', lambda e: self.callbacks.get('export_plot')())
        self.root.bind('<Control-r>', lambda e: self.callbacks.get('plot_data')())
        self.root.bind('<F5>', lambda e: self.callbacks.get('plot_data')())

    def update_status(self, message):
        """Update status bar"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.status_bar.config(text=f"[{timestamp}] {message}")

    def get_tree_selection(self):
        """Get selected items from tree"""
        return self.tree.selection()

    def add_to_tree(self, file_id, filename, points, group):
        """Add item to tree"""
        self.tree.insert("", "end", iid=file_id, text=filename,
                        values=(points, group))

    def remove_from_tree(self, file_id):
        """Remove item from tree"""
        if self.tree.exists(file_id):
            self.tree.delete(file_id)
