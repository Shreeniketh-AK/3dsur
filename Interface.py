import sys
import numpy as np
import cv2
from stl import mesh
import re  # Add this for regular expression support
from scipy.ndimage import gaussian_filter, median_filter 
from scipy.ndimage import gaussian_filter1d, binary_erosion, binary_dilation
from scipy.ndimage import label, center_of_mass
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QWidget,
    QLabel,
    QComboBox,
    QHBoxLayout,
    QSplitter,
    QDialog,
    QTableWidget,
    QTableWidgetItem,
    QGridLayout,
    QGroupBox,
    QMessageBox,
    QProgressBar,
    QStatusBar,
    QToolBar,
    QAction,
    QStyle,
    QFrame,
    QMenu,
    QToolButton,
  
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import pyvista as pv
from pyvistaqt import QtInteractor
import math
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from scipy.fft import fft, fftfreq
from scipy.interpolate import griddata
from sklearn.cluster import DBSCAN, KMeans
from sklearn.linear_model import RANSACRegressor, LinearRegression
import scipy.ndimage as nd
try:
    import trimesh
    from skimage import feature
    from scipy import ndimage
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False
    print("Warning: trimesh not available. Some tilt correction features may be limited.")


class PeakAnalysisDialog(QDialog):
    """Dialog for 3D peak analysis"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Analyse de pics")
        self.setGeometry(200, 200, 600, 400)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #f5f5f5;
            }
            QLabel {
                font-weight: bold;
                font-size: 12px;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                alternate-background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
        """
        )

        layout = QVBoxLayout()
        self.setLayout(layout)

        self.corrected_grid = None  # Store tilt-corrected grid

        # Base height label
        self.base_height_label = QLabel("Hauteur de la base : ")
        layout.addWidget(self.base_height_label)

        # Number of peaks label
        self.peaks_count_label = QLabel("Nombre de pics détectés : ")
        layout.addWidget(self.peaks_count_label)

        # Peak details table
        self.peak_table = QTableWidget()
        self.peak_table.setAlternatingRowColors(True)
        self.peak_table.setColumnCount(4)
        self.peak_table.setHorizontalHeaderLabels(
            ["Pic n°", "Hauteur (µm)", "Longueur du sommet (µm)", "Position (X, Y)"]
        )
        layout.addWidget(self.peak_table)

        # Close button
        close_btn = QPushButton("Fermer")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

    def update_analysis(self, surface_analyzer):
        """Update UI with peak analysis results"""
        # Get peak detection data
        results = surface_analyzer.detect_peaks_and_base()
        peaks = results["peaks"]
        base_height = results["base_height"]

        # Update base height
        base_height_um = base_height * surface_analyzer.scale_x * 1000
        self.base_height_label.setText(f"Hauteur de la base : {base_height_um:.4f} µm")

        # Update peaks count
        self.peaks_count_label.setText(f"Nombre de pics détectés : {len(peaks)}")

        # Clear and populate peak table
        self.peak_table.setRowCount(len(peaks))
        for i, peak_data in enumerate(peaks):
            height_um = peak_data["height"] * surface_analyzer.scale_x * 1000
            top_length_um = (
                peak_data.get("top_length", 0) * surface_analyzer.scale_x * 1000
            )
            position = peak_data.get("position", (0, 0))

            self.peak_table.setItem(i, 0, QTableWidgetItem(str(i)))
            self.peak_table.setItem(i, 1, QTableWidgetItem(f"{height_um:.4f}"))
            self.peak_table.setItem(i, 2, QTableWidgetItem(f"{top_length_um:.4f}"))
            self.peak_table.setItem(
                i, 3, QTableWidgetItem(f"({position[0]:.4f}, {position[1]:.4f})")
            )

        self.peak_table.resizeColumnsToContents()


class UnifiedInterface(QMainWindow):
    """Main application window with improved UI and plot detection"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("3DSurf")
        self.setGeometry(50, 50, 1800, 1000)

        # Initialize attributes
        self.stl_mesh = None
        self.detected_levels = []
        self.points = None
        self.binary_grid = None
        self.x_grid = None
        self.y_grid = None
        self.all_peak_results = []
        self.detected_distances = []
        self.detected_widths = []
        self.angles_data = []
        self.category_x = None
        self.barycenters = []
        self.peaks = []
        self.cavities = []
        self.scale_x = 1.0  # Default scale

        # Initialize UI
        self.setup_ui()

    def setup_ui(self):
        """Create the main UI layout with dropdown menus and fixed top progress bar"""
        # Set application style
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 4px;
                font-weight: bold;
                margin: 1px;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
            QPushButton:pressed {
                background-color: #2a66c8;
            }
            QComboBox {
                border: 1px solid #6c6c6c;
                border-radius: 3px;
                padding: 1px 18px 1px 3px;
                min-width: 6em;
            }
            QLabel {
                font-weight: bold;
            }
            QStatusBar {
                background-color: #e0e0e0;
            }
            QToolButton {
                background-color: #5a96f8;
                color: white;
                border-radius: 4px;
                font-weight: bold;
                text-align: left;
                padding: 4px;
            }
            QToolButton::menu-indicator {
                image: url(down_arrow.png);
                subcontrol-position: right center;
                subcontrol-origin: padding;
                left: -2px;
            }
            QMenu {
                background-color: #f5f5f5;
                border: 1px solid #c0c0c0;
            }
            QMenu::item {
                padding: 5px 25px 5px 30px;
            }
            QMenu::item:selected {
                background-color: #4a86e8;
                color: white;
            }
            QProgressBar {
                border: 1px solid #c0c0c0;
                border-radius: 5px;
                text-align: center;
                background-color: #f5f5f5;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;  /* Green color */
                width: 10px;
            }
            """
        )

        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(5)  # Reduce spacing
        main_layout.setContentsMargins(5, 5, 5, 5)  # Reduce margins

        # Top bar with import, detection, and progress bar
        top_bar = QHBoxLayout()
        
        # Import button
        self.import_button = QPushButton("Importer STL")
        self.import_button.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        self.import_button.clicked.connect(self.import_stl)
        top_bar.addWidget(self.import_button)

        self.show_heatmap_button = QPushButton("Carte sans pics")
        self.show_heatmap_button.setIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))
        self.show_heatmap_button.clicked.connect(self.show_heatmap_without_peaks)
        top_bar.addWidget(self.show_heatmap_button)

        # Add a button for displaying the base surface
        self.show_base_button = QPushButton("Afficher surface de base")
        self.show_base_button.setIcon(self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self.show_base_button.clicked.connect(self.display_base_surface)
        top_bar.addWidget(self.show_base_button)

        # Add tilt correction button
        self.tilt_correction_button = QPushButton("Corriger l'inclinaison")
        self.tilt_correction_button.setIcon(self.style().standardIcon(QStyle.SP_DialogResetButton))
        self.tilt_correction_button.clicked.connect(self.apply_tilt_correction)
        top_bar.addWidget(self.tilt_correction_button)
        
    # In the setup_ui method, modify the button connection:
        self.detect_plots_button = QPushButton("Détecter les plots")
        self.detect_plots_button.setIcon(self.style().standardIcon(QStyle.SP_FileDialogDetailedView))
        self.detect_plots_button.clicked.connect(self.detect_plots_from_heatmap)
        top_bar.addWidget(self.detect_plots_button)
    # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(25)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #c0c0c0;
                border-radius: 5px;
                text-align: center;
                background-color: #f5f5f5;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;  /* Green color */
                width: 10px;
            }
        """)
        top_bar.addWidget(self.progress_bar, 1)  # Give progress bar stretch factor
        main_layout.addLayout(top_bar)

        # Add splitter for displaying the graphs of 2D and 3D side by side
        splitter = QSplitter(Qt.Horizontal)

        # 3D visualization area - Increase size
        plotter_frame = QFrame()
        plotter_frame.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        plotter_layout = QVBoxLayout(plotter_frame)
        plotter_layout.setContentsMargins(0, 0, 0, 0)
        plotter_layout.setSpacing(0)

        plotter_label = QLabel("Visualisation 3D")
        plotter_label.setAlignment(Qt.AlignCenter)
        plotter_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; background-color: #4a86e8; color: white; padding: 4px;"
        )

        self.plotter = QtInteractor(plotter_frame)

        plotter_layout.addWidget(plotter_label)
        plotter_layout.addWidget(self.plotter.interactor, stretch=1)

        # 2D visualization area - Increase size
        viz_frame = QFrame()
        viz_frame.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        viz_layout = QVBoxLayout(viz_frame)
        viz_layout.setContentsMargins(0, 0, 0, 0)
        viz_layout.setSpacing(0)

        viz_label = QLabel("Analyse 2D")
        viz_label.setAlignment(Qt.AlignCenter)
        viz_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; background-color: #4a86e8; color: white; padding: 4px;"
        )

        # Increase figure size for better visualization
        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)

        viz_layout.addWidget(viz_label)
        viz_layout.addWidget(self.canvas, stretch=1)

        splitter.addWidget(plotter_frame)
        splitter.addWidget(viz_frame)

        # Set initial sizes to make visualization areas larger
        splitter.setSizes([900, 900])
        main_layout.addWidget(splitter, stretch=20)  # Increased stretch to make visualization area larger

        # Level selection area
        level_layout = QHBoxLayout()
        self.levels_label = QLabel("Niveaux détectés :")
        self.level_combo = QComboBox()
        self.level_combo.setFixedHeight(25)
        level_layout.addWidget(self.levels_label)
        level_layout.addWidget(self.level_combo, 1)  # Give combo box stretch factor
        main_layout.addLayout(level_layout)
        # Create dropdown controls layout 
        dropdown_layout = QHBoxLayout()
        dropdown_layout.setSpacing(5)

        # Grid action
        self.detect_grid_button = QPushButton("Détecter Grille", self)
        self.detect_grid_button.clicked.connect(self.detect_levels)
        self.detect_grid_button.setFixedWidth(100)
        dropdown_layout.addWidget(self.detect_grid_button)
        
        # === SIGNAL ANALYSIS DROPDOWN ===
        self.signal_menu = QMenu()
        
        # View Signal action
        view_signal_action = QAction("Afficher le signal", self)
        view_signal_action.triggered.connect(self.view_signal)
        self.signal_menu.addAction(view_signal_action)
        
        # Apply Filter action
        apply_filter_action = QAction("Appliquer le filtre", self)
        apply_filter_action.triggered.connect(self.apply_filter)
        self.signal_menu.addAction(apply_filter_action)
        
        # Analyze Periodicity action
        analyze_fft_action = QAction("Analyser la périodicité (FFT)", self)
        analyze_fft_action.triggered.connect(self.analyze_periodicity)
        self.signal_menu.addAction(analyze_fft_action)
        
        # Signal Analysis dropdown button
        self.signal_button = QToolButton()
        self.signal_button.setText("Analyse du signal")
        self.signal_button.setPopupMode(QToolButton.InstantPopup)
        self.signal_button.setMenu(self.signal_menu)
        self.signal_button.setFixedHeight(30)
        dropdown_layout.addWidget(self.signal_button)

        # === MEASUREMENTS DROPDOWN ===
        self.measurements_menu = QMenu()
        
        # Calculate Heights action
        calc_heights_action = QAction("Calculer les hauteurs de pic", self)
        calc_heights_action.triggered.connect(self.calculate_heights)
        self.measurements_menu.addAction(calc_heights_action)
        
        # Calculate Distances action
        calc_distances_action = QAction("Calculer les distances des plots", self)
        calc_distances_action.triggered.connect(self.view_profile_2)
        self.measurements_menu.addAction(calc_distances_action)
        
        # Calculate Widths action
        calc_widths_action = QAction("Calculer la largeur des plots", self)
        calc_widths_action.triggered.connect(self.show_derivative)
        self.measurements_menu.addAction(calc_widths_action)
        
        # Measurements dropdown button
        self.measurements_button = QToolButton()
        self.measurements_button.setText("Mesures")
        self.measurements_button.setPopupMode(QToolButton.InstantPopup)
        self.measurements_button.setMenu(self.measurements_menu)
        self.measurements_button.setFixedHeight(30)
        dropdown_layout.addWidget(self.measurements_button)

        # === SUMMARY DROPDOWN ===
        self.summary_menu = QMenu()
        
        # Show Heights action
        show_heights_action = QAction("Afficher toutes les hauteurs", self)
        show_heights_action.triggered.connect(self.show_all_heights)
        self.summary_menu.addAction(show_heights_action)
        
        # Show Distances action
        show_distances_action = QAction("Afficher toutes les distances", self)
        show_distances_action.triggered.connect(self.show_all_distances)
        self.summary_menu.addAction(show_distances_action)
        
        # Show Widths action
        show_widths_action = QAction("Afficher toutes les largeurs", self)
        show_widths_action.triggered.connect(self.show_all_widths)
        self.summary_menu.addAction(show_widths_action)
        
        # Summary dropdown button
        self.summary_button = QToolButton()
        self.summary_button.setText("Analyses récapitulatives")
        self.summary_button.setPopupMode(QToolButton.InstantPopup)
        self.summary_button.setMenu(self.summary_menu)
        self.summary_button.setFixedHeight(30)
        dropdown_layout.addWidget(self.summary_button)

        # === ADVANCED ANALYSIS DROPDOWN ===
        self.advanced_menu = QMenu()
        
        # Detect Slopes action
        detect_slopes_action = QAction("Detecter les pentes", self)
        detect_slopes_action.triggered.connect(self.plot_lines)
        self.advanced_menu.addAction(detect_slopes_action)
        
        # Show Angles action
        show_angles_action = QAction("Afficher tous les angles", self)
        show_angles_action.triggered.connect(self.show_angles)
        self.advanced_menu.addAction(show_angles_action)
        
        # Plot Curves action
        plot_curves_action = QAction("Tracer des courbes de mesure", self)
        plot_curves_action.triggered.connect(self.plot_measurements)
        self.advanced_menu.addAction(plot_curves_action)
        
        # Advanced Analysis dropdown button
        self.advanced_button = QToolButton()
        self.advanced_button.setText("Analyse avancée")
        self.advanced_button.setPopupMode(QToolButton.InstantPopup)
        self.advanced_button.setMenu(self.advanced_menu)
        self.advanced_button.setFixedHeight(30)
        dropdown_layout.addWidget(self.advanced_button)

        # === 3D ANALYSIS DROPDOWN ===
        self.threed_menu = QMenu()
        
        # Detect Peaks action
        detect_peaks_action = QAction("Détecter les pics 3D", self)
        detect_peaks_action.triggered.connect(self.detect_3d_peaks)
        self.threed_menu.addAction(detect_peaks_action)
        
        # Detect Cavities action
        detect_cavities_action = QAction("Détecter les cavités", self)
        detect_cavities_action.triggered.connect(self.detect_cavities)
        self.threed_menu.addAction(detect_cavities_action)
        
        # Show 3D Analysis action
        show_3d_action = QAction("Afficher l'analyse 3D", self)
        show_3d_action.triggered.connect(self.show_3d_analysis)
        self.threed_menu.addAction(show_3d_action)
        
        # 3D Analysis dropdown button
        self.threed_button = QToolButton()
        self.threed_button.setText("Analyse 3D")
        self.threed_button.setPopupMode(QToolButton.InstantPopup)
        self.threed_button.setMenu(self.threed_menu)
        self.threed_button.setFixedHeight(30)
        dropdown_layout.addWidget(self.threed_button)

        main_layout.addLayout(dropdown_layout)

        # Add status bar
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Prêt")

    def extract_height_grid(self, mesh_data, grid_size=300):
        """Convert mesh to high-resolution height grid - EXACT from your code"""
        # Extract vertices
        if isinstance(mesh_data, trimesh.Trimesh):
            vertices = np.array(mesh_data.vertices)
        else:
            # Assume numpy-stl mesh
            vertices = mesh_data.vectors.reshape(-1, 3)
        x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
        # Create grid for height analysis
        x_grid = np.linspace(x.min(), x.max(), grid_size)
        y_grid = np.linspace(y.min(), y.max(), grid_size)
        z_grid = np.zeros((grid_size, grid_size)) - 1  # Initialize with -1
        # Fill grid with maximum height values
        for i in range(len(x)):
            x_idx = np.clip(np.searchsorted(x_grid, x[i]) - 1, 0, grid_size - 1)
            y_idx = np.clip(np.searchsorted(y_grid, y[i]) - 1, 0, grid_size - 1)
            z_grid[y_idx, x_idx] = max(z_grid[y_idx, x_idx], z[i])
        # Replace unfilled areas with minimum height
        mask = z_grid < 0
        if np.any(~mask):  # If there are filled cells
            min_height = np.min(z_grid[~mask])
            z_grid[mask] = min_height
        # Apply very light smoothing
        z_grid_smooth = gaussian_filter(z_grid, sigma=0.3)
        return z_grid_smooth

    def detect_grid_for_tilt(self, height_grid):
        """Detect grid lines and analyze their orientation for tilt detection - EXACT from your code"""
        # Apply edge detection
        dx = ndimage.sobel(height_grid, axis=1)
        dy = ndimage.sobel(height_grid, axis=0)
        gradient_magnitude = np.sqrt(dx**2 + dy**2)
        # Get grid lines using adaptive threshold
        threshold = np.percentile(gradient_magnitude, 75)
        grid_lines = gradient_magnitude > threshold
        # Separate horizontal and vertical grid lines
        horizontal_kernel = np.ones((1, 5))
        vertical_kernel = np.ones((5, 1))
        # Apply morphological operations to separate h/v lines
        horizontal_lines = ndimage.binary_closing(grid_lines, structure=horizontal_kernel)
        vertical_lines = ndimage.binary_closing(grid_lines, structure=vertical_kernel)
        # Remove overlap
        horizontal_lines = horizontal_lines & ~vertical_lines
        return horizontal_lines, vertical_lines

    def import_stl(self):
        """Import STL file with progress feedback on the top progress bar"""
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Importer un fichier STL", "", "Fichiers STL (*.stl)"
        )
        if file_name:
            try:
                # Update the progress bar
                self.progress_bar.setValue(10)
                self.statusBar().showMessage(f"Chargement de {file_name}...")
                QApplication.processEvents()  # Force UI update

                # Load the STL mesh
                self.stl_mesh = mesh.Mesh.from_file(file_name)
                self.progress_bar.setValue(40)
                QApplication.processEvents()

                # Show 2D projection
                self.show_projection()
                self.progress_bar.setValue(70)
                QApplication.processEvents()

                # Show 3D view
                self.plotter.clear()
                mesh_pv = pv.read(file_name)
                self.plotter.add_mesh(
                    mesh_pv,
                    color="lightgray",
                    opacity=0.85,
                    show_edges=True,
                    edge_color="black",
                    lighting=True,
                )
                self.plotter.add_axes()
                self.plotter.reset_camera()
                self.progress_bar.setValue(100)
                QApplication.processEvents()

                # Done
                self.statusBar().showMessage(f"Chargé {file_name}")

                # Reset progress bar after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setValue(0))

            except Exception as e:
                QMessageBox.critical(self, "Erreur lors du chargement de STL", f"Erreur: {str(e)}")
                self.statusBar().showMessage("Échec du chargement du fichier STL")
                self.progress_bar.setValue(0)

    def show_projection(self):
        """Affiche une projection 2D avec détection automatique des pics et filtrage de la base"""
        if self.stl_mesh is None:
            return
        # Store the original mesh for tilt correction
        self.original_mesh_data = self.stl_mesh
        # Extraction des points
        points = self.stl_mesh.points.reshape(-1, 3)
        x, y, z = points[:, 0] * 1000, points[:, 1] * 1000, points[:, 2] * 1000
        self.points = np.column_stack((x, y, z))
        # Générer une grille haute résolution pour une meilleure visualisation
        grid_size = 400  # Résolution augmentée
        x_grid = np.linspace(x.min(), x.max(), grid_size)
        y_grid = np.linspace(y.min(), y.max(), grid_size)
        z_grid = np.zeros((grid_size, grid_size))
        self.x_grid = x_grid
        self.y_grid = y_grid
        # Remplir la grille avec les valeurs Z maximales
        for i in range(len(x)):
            x_idx = np.clip(np.searchsorted(x_grid, x[i]) - 1, 0, grid_size - 1)
            y_idx = np.clip(np.searchsorted(y_grid, y[i]) - 1, 0, grid_size - 1)
            z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z[i])
        # Appliquer un léger filtre gaussien pour réduire le bruit
        z_grid_smoothed = gaussian_filter(z_grid, sigma=0.8)
        # Détection automatique de la base
        # Analyse de l'histogramme pour trouver la valeur dominante (la base)
        z_values = z_grid_smoothed.flatten()
        hist, bin_edges = np.histogram(z_values, bins=50)
        base_index = np.argmax(hist)
        base_height = (bin_edges[base_index] + bin_edges[base_index + 1]) / 2
        
        # Déterminer le seuil pour isoler les pics (au-dessus de la base)
        # Utiliser un percentile élevé pour capturer uniquement les pics
        height_threshold = np.percentile(z_values, 70)  # Ajuster ce percentile selon besoin
        
        # Créer un masque pour les valeurs au-dessus du seuil
        peaks_mask = z_grid_smoothed > height_threshold
        
        # Créer une nouvelle grille avec uniquement les pics
        z_grid_peaks = np.copy(z_grid_smoothed)
        z_grid_peaks[~peaks_mask] = height_threshold  # Mettre la base à une valeur constante
        
        # Normaliser la grille des pics pour la visualisation
        # Pour augmenter le contraste sur les pics uniquement
        z_min_peaks = height_threshold
        z_max_peaks = np.max(z_grid_peaks)
        z_grid_normalized = (z_grid_peaks - z_min_peaks) / (z_max_peaks - z_min_peaks)
        # Création de la figure avec la projection
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        # Utiliser la colormap "viridis" qui va du violet au jaune
        img = ax.imshow(
            z_grid_normalized.T,
            cmap="viridis",  # Utiliser "viridis" pour violet-jaune ou "plasma" pour une autre option
            origin="lower",
            extent=[x.min(), x.max(), y.min(), y.max()],
            aspect="auto",
        )
        # Ajout d'une barre de couleur avec style amélioré
        colorbar = self.figure.colorbar(img, ax=ax)
        colorbar.set_label("Hauteur (normalisée)", fontsize=12)
        colorbar.ax.tick_params(labelsize=10)
        # Titre et étiquettes améliorés (en français)
        ax.set_title("Projection cartographique de hauteur 2D", fontsize=14, fontweight="bold")
        ax.set_xlabel("X (μm)", fontsize=12)
        ax.set_ylabel("Y (μm)", fontsize=12)
        ax.grid(visible=False)  # Pas de grille visible
        # Définir les limites des axes
        ax.set_xlim(0, x.max())
        ax.set_ylim(0, y.max())
        self.figure.tight_layout()
        self.canvas.draw()

    def show_heatmap_without_peaks(self):
        """Generate and display a detailed 2D heatmap with unique colors for each cavity to show depth variance"""
        if self.stl_mesh is None:
            self.statusBar().showMessage("Please load an STL file first")
            return
            
        try:
            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")
            QApplication.processEvents()
            
            # Extract vertices from the STL mesh
            vertices = self.stl_mesh.points.reshape(-1, 3)
            x, y, z = vertices[:, 0] * 1000, vertices[:, 1] * 1000, vertices[:, 2] * 1000
            
            self.progress_bar.setValue(10)
            
            # Create a high-resolution grid for detailed visualization
            grid_size = 600
            x_grid = np.linspace(x.min(), x.max(), grid_size)
            y_grid = np.linspace(y.min(), y.max(), grid_size)
            xx, yy = np.meshgrid(x_grid, y_grid)
            
            # Interpolate the height data onto the grid with linear interpolation
            from scipy.interpolate import griddata
            z_grid = griddata(
                (x, y), z, 
                (xx, yy), 
                method='linear',
                fill_value=np.nan
            )
            
            # Fill any NaN values with nearest valid points
            mask = np.isnan(z_grid)
            if np.any(mask):
                z_grid_filled = griddata(
                    (xx[~mask], yy[~mask]), 
                    z_grid[~mask], 
                    (xx[mask], yy[mask]), 
                    method='nearest'
                )
                z_grid[mask] = z_grid_filled
            
            self.progress_bar.setValue(30)
            
            # Apply smoothing to reduce noise while preserving structure
            z_grid_smooth = gaussian_filter(z_grid, sigma=0.6)
            
            # Calculate detailed height percentiles
            height_percentiles = np.percentile(z_grid_smooth, 
                                              [1, 5, 10, 25, 50, 75, 80, 85, 90, 95])
            
            # Use 80th percentile as the cutoff for peaks
            peak_threshold = height_percentiles[7]  # 80th percentile
            
            # Calculate the base range - focus on the green areas
            # The green areas are typically between 25th and 75th percentiles
            base_min = height_percentiles[3]  # 25th percentile
            base_max = height_percentiles[5]  # 75th percentile
            
            # Identify base areas (the green regions in original)
            base_mask = (z_grid_smooth >= base_min) & (z_grid_smooth <= base_max)
            
            # Dilate the base mask slightly to ensure coverage
            from scipy.ndimage import binary_dilation
            base_mask = binary_dilation(base_mask, iterations=1)
            
            # Create a depth map focusing only on the base regions
            base_depth_map = np.copy(z_grid_smooth)
            
            # Invert the values for the base height map to show deeper areas as darker
            # Higher values (peaks) correspond to lower depths
            max_z = np.max(z_grid_smooth)
            min_z = np.min(z_grid_smooth)
            base_depth_map = max_z - base_depth_map
            
            # Create a consistent mask - we want to show only the base cells
            # Instead of using NaN, we'll set non-base areas to a specific value
            non_base_mask = ~base_mask
            base_depth_map[non_base_mask] = np.min(base_depth_map)
            
            # Normalize the base depth map to enhance subtle variations
            depth_min = np.min(base_depth_map[base_mask])
            depth_max = np.max(base_depth_map[base_mask])
            
            # Normalize to [0, 1] range for consistent colormapping
            depth_map_norm = np.copy(base_depth_map)
            if depth_max > depth_min:
                depth_map_norm[base_mask] = (base_depth_map[base_mask] - depth_min) / (depth_max - depth_min)
            
            # Set non-base areas to white (1.0) for clean visualization
            depth_map_norm[non_base_mask] = 1.0
            
            self.progress_bar.setValue(50)
            
            # NEW PART: Segment the cavities to assign unique colors
            from scipy.ndimage import label, find_objects
            
            # Threshold to identify cavity regions
            cavity_threshold = 0.5  # Adjust as needed
            cavity_mask = depth_map_norm < cavity_threshold
            
            # Remove small noise
            from scipy.ndimage import binary_opening
            cavity_mask = binary_opening(cavity_mask, iterations=1)
            
            # Label connected components (cavities)
            labeled_cavities, num_cavities = label(cavity_mask)
            
            self.progress_bar.setValue(70)
            
            # Create visualization
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # Create a custom colormap for distinct cavity visualization
            from matplotlib.colors import ListedColormap, BoundaryNorm
            import matplotlib.pyplot as plt
            
            # Create a colormap with distinct colors for each cavity + background
            # Use a perceptually uniform colormap with distinct hues
            base_cmap = plt.cm.tab20(np.linspace(0, 1, num_cavities))
            
            # Add white for the background (non-cavity areas)
            colors = np.vstack(([1, 1, 1, 1], base_cmap))
            
            # Create custom colormap
            cavity_cmap = ListedColormap(colors)
            
            # Create boundaries for the norm - one for each cavity plus background
            bounds = np.arange(num_cavities + 2) - 0.5
            norm = BoundaryNorm(bounds, cavity_cmap.N)
            
            # Create visualization map where each cavity has a unique color
            # Start with all white (value = num_cavities+1 for background)
            cavity_viz = np.ones_like(labeled_cavities) * (num_cavities + 1)
            
            # For each cavity, map its depth to color intensity within its assigned color
            for cavity_id in range(1, num_cavities + 1):
                # Find cavity bounds
                cavity_region = labeled_cavities == cavity_id
                
                if np.any(cavity_region):
                    # Use original depth information to show variance within each cavity
                    cavity_depths = depth_map_norm.copy()
                    
                    # Only keep this cavity's depth information
                    cavity_depths[~cavity_region] = 1.0
                    
                    # Normalize depth within this cavity to [0,1] range
                    cavity_min = np.min(cavity_depths[cavity_region])
                    cavity_max = np.max(cavity_depths[cavity_region])
                    
                    if cavity_max > cavity_min:
                        # Scale to [0.3, 1.0] range to ensure visibility
                        cavity_depths[cavity_region] = 0.3 + 0.7 * (cavity_depths[cavity_region] - cavity_min) / (cavity_max - cavity_min)
                    
                    # Assign this cavity ID to the visualization
                    cavity_viz[cavity_region] = cavity_id
            
            # Display the visualization
            im = ax.imshow(
                cavity_viz.T,  # Transpose for correct orientation
                cmap=cavity_cmap,
                norm=norm,
                origin='lower',
                extent=[x.min(), x.max(), y.min(), y.max()],
                aspect='auto',
                interpolation='nearest'  # Use nearest for discrete colors
            )
            
            # Add depth visualization - use a separate colorbar
            # Create a secondary visualization for depth information
            alpha_mask = (labeled_cavities > 0).T  # Transparency mask
            depth_img = ax.imshow(
                depth_map_norm.T,  # Transpose for correct orientation
                cmap='viridis',    # Use a different colormap for depth
                alpha=0.7 * alpha_mask,  # Apply transparency to non-cavity areas
                origin='lower',
                extent=[x.min(), x.max(), y.min(), y.max()],
                aspect='auto',
                interpolation='bicubic'  # Smoother interpolation for depths
            )
            
            # Add colorbar for depth
            colorbar = self.figure.colorbar(depth_img, ax=ax)
            colorbar.set_label('Profondeur relative de la base', fontsize=12)
            
            # Configure plot
            ax.set_title("Carte de profondeur de la base", fontsize=16, fontweight="bold")
            ax.set_xlabel("X (μm)", fontsize=12)
            ax.set_ylabel("Y (μm)", fontsize=12)
            
            # Clean up the plot - no grid lines for a cleaner look
            ax.grid(False)
        
            
            # Adjust layout for maximum plot area
            self.figure.tight_layout()
            
            # Draw the canvas
            self.canvas.draw()
            
            # Store the processed data for potential future use
            self.base_depth_map = depth_map_norm
            self.cavity_map = labeled_cavities
            self.base_mask = base_mask
            
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            
            # Reset progress bar
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
            
            # Update status
            depth_range_um = (depth_max - depth_min) * 1000  # Convert to micrometers
            self.statusBar().showMessage(f"Carte des profondeurs générée avec {num_cavities} cavités distinctes (variation: {depth_range_um:.2f} µm)")
            
        except Exception as e:
            self.statusBar().showMessage(f"Error generating depth map: {str(e)}")
            import traceback
            traceback.print_exc()
            self.progress_bar.setValue(0)

    def display_base_surface(self):
        """Display the STL with peaks removed but wall structures preserved"""
        if self.stl_mesh is None:
            self.statusBar().showMessage("Please load an STL file first")
            return
            
        try:
            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")
            QApplication.processEvents()
            
            # Extract vertices from the STL mesh
            vertices = self.stl_mesh.points.reshape(-1, 3)
            x, y, z = vertices[:, 0] * 1000, vertices[:, 1] * 1000, vertices[:, 2] * 1000
            
            self.progress_bar.setValue(10)
            
            # Create a high-resolution grid for better wall preservation
            grid_size = 400
            x_grid = np.linspace(x.min(), x.max(), grid_size)
            y_grid = np.linspace(y.min(), y.max(), grid_size)
            xx, yy = np.meshgrid(x_grid, y_grid)
            
            # Interpolate the height data onto the grid
            from scipy.interpolate import griddata
            z_grid = griddata(
                (x, y), z, 
                (xx, yy), 
                method='linear',
                fill_value=np.nan
            )
            
            # Fill any NaN values with nearest valid points
            mask = np.isnan(z_grid)
            if np.any(mask):
                z_grid_filled = griddata(
                    (xx[~mask], yy[~mask]), 
                    z_grid[~mask], 
                    (xx[mask], yy[mask]), 
                    method='nearest'
                )
                z_grid[mask] = z_grid_filled
            
            self.progress_bar.setValue(30)
            
            # ======= HEIGHT ANALYSIS FOR WALL/PEAK SEPARATION =======
            # We need to differentiate between peaks and walls
            
            # Apply gentle smoothing to reduce noise
            z_grid_smooth = gaussian_filter(z_grid, sigma=0.5)
            
            # Calculate gradient magnitude to detect edges (walls)
            from scipy.ndimage import sobel
            dx = sobel(z_grid_smooth, axis=0)
            dy = sobel(z_grid_smooth, axis=1)
            gradient_magnitude = np.sqrt(dx**2 + dy**2)
            
            # Normalize gradient magnitude
            gradient_magnitude = gradient_magnitude / np.max(gradient_magnitude)
            
            # Identify potential wall locations (high gradient)
            wall_threshold = np.percentile(gradient_magnitude, 80)  # Top 20% gradient values
            potential_walls = gradient_magnitude > wall_threshold
            
            self.progress_bar.setValue(50)
            
            # ======= HEIGHT THRESHOLDING =======
            # Analyze height distribution to separate base, walls, and peaks
            
            # Calculate height histogram for automatic thresholding
            hist, bin_edges = np.histogram(z_grid_smooth, bins=100)
            
            # Find dominant height modes
            # First mode is likely the base height
            base_indices = np.argsort(hist)[-3:]  # Top 3 most common heights
            
            # Get the lower percentiles for base height
            height_percentiles = np.percentile(z_grid_smooth, [5, 25, 50, 75, 95])
            
            # Set base height to the 25th percentile
            base_height = height_percentiles[1]  # 25th percentile
            
            # Set wall top height to 75th percentile
            wall_top_height = height_percentiles[3]  # 75th percentile
            
            # Everything above wall_top_height is considered a peak
            peak_mask = z_grid_smooth > wall_top_height
            
            # Create a height-limited surface
            z_grid_limited = np.copy(z_grid_smooth)
            
            # For peak locations, adjust height to wall_top_height, preserving wall structure
            z_grid_limited[peak_mask] = wall_top_height
            
            self.progress_bar.setValue(70)
            
            # ======= CREATE MODIFIED MESH =======
            import pyvista as pv
            
            # Create a structured grid from the modified height field
            grid = pv.StructuredGrid(xx, yy, z_grid_limited)
            
            # Convert to a surface
            surface = grid.extract_surface()
            
            # Update 3D visualization
            self.plotter.clear()
            
            # Add modified surface with wireframe to highlight wall structure
            self.plotter.add_mesh(
                surface,
                color='gray',
                show_edges=True,
                edge_color='black',
                lighting=True,
                opacity=1.0,
                cmap='viridis',  # Color by height
                scalar_bar_args={'title': 'Hauteur (μm)'}
            )
            
            # Add axes for reference
            self.plotter.add_axes(
                xlabel='X (μm)',
                ylabel='Y (μm)',
                zlabel='Z (μm)',
                line_width=2,
                labels_off=False
            )
            
            # Reset camera to a good viewing angle
            self.plotter.camera_position = 'xz'
            self.plotter.reset_camera()
            
            self.progress_bar.setValue(90)
            
            # Show statistics about the processing
            stats_text = f"Hauteur de la base : {base_height:.6f} μm\n"
            stats_text += f"Hauteur du haut du mur : {wall_top_height:.6f} μm\n"
            
            self.plotter.add_text(
                stats_text,
                position='upper_left',
                font_size=12,
                color='black',
                shadow=True
            )
            
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            
            # Update status
            self.statusBar().showMessage("Les pics ont été supprimés tout en préservant les structures des murs")
            
            # Reset progress bar
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
            
        except Exception as e:
            self.statusBar().showMessage(f"Error processing surface: {str(e)}")
            import traceback
            traceback.print_exc()
            self.progress_bar.setValue(0)

    def apply_gradient_padding_correction(self, grid):
        """
        Apply proper gradient padding correction to remove tilt
        """
        rows, cols = grid.shape
        
        # Calculate row and column means to detect gradients
        row_means = np.mean(grid, axis=1)  # Average of each row
        col_means = np.mean(grid, axis=0)  # Average of each column
        
        print(f"Original row gradient range: {np.min(row_means):.6f} to {np.max(row_means):.6f}")
        print(f"Original col gradient range: {np.min(col_means):.6f} to {np.max(col_means):.6f}")
        
        # Create coordinate arrays
        row_coords = np.arange(rows)
        col_coords = np.arange(cols)
        
        # Fit linear trends to detect tilt
        row_slope = np.polyfit(row_coords, row_means, 1)[0]
        col_slope = np.polyfit(col_coords, col_means, 1)[0]
        
        print(f"Detected row slope: {row_slope:.8f}")
        print(f"Detected col slope: {col_slope:.8f}")
        
        # Create correction surface
        correction_surface = np.zeros_like(grid)
        
        for i in range(rows):
            for j in range(cols):
                # Remove both row and column gradients
                row_correction = -row_slope * (i - rows/2)
                col_correction = -col_slope * (j - cols/2)
                correction_surface[i, j] = row_correction + col_correction
        
        # Apply correction
        corrected_grid = grid + correction_surface
        
        # Apply gradient padding at borders
        padding_width = 20
        
        # Top and bottom borders
        for i in range(min(padding_width, rows//4)):
            # Top border - blend with interior values
            blend_factor = i / padding_width
            interior_value = np.mean(corrected_grid[padding_width:padding_width+5, :], axis=0)
            corrected_grid[i, :] = corrected_grid[i, :] * blend_factor + interior_value * (1 - blend_factor)
            
            # Bottom border
            bottom_i = rows - 1 - i
            interior_value = np.mean(corrected_grid[rows-padding_width-5:rows-padding_width, :], axis=0)
            corrected_grid[bottom_i, :] = corrected_grid[bottom_i, :] * blend_factor + interior_value * (1 - blend_factor)
        
        # Left and right borders
        for j in range(min(padding_width, cols//4)):
            # Left border
            blend_factor = j / padding_width
            interior_value = np.mean(corrected_grid[:, padding_width:padding_width+5], axis=1)
            corrected_grid[:, j] = corrected_grid[:, j] * blend_factor + interior_value * (1 - blend_factor)
            
            # Right border
            right_j = cols - 1 - j
            interior_value = np.mean(corrected_grid[:, cols-padding_width-5:cols-padding_width], axis=1)
            corrected_grid[:, right_j] = corrected_grid[:, right_j] * blend_factor + interior_value * (1 - blend_factor)
        
        # Verify correction
        corrected_row_means = np.mean(corrected_grid, axis=1)
        corrected_col_means = np.mean(corrected_grid, axis=0)
        
        corrected_row_slope = np.polyfit(row_coords, corrected_row_means, 1)[0]
        corrected_col_slope = np.polyfit(col_coords, corrected_col_means, 1)[0]
        
        print(f"After correction row slope: {corrected_row_slope:.8f}")
        print(f"After correction col slope: {corrected_col_slope:.8f}")
        
        row_improvement = abs(corrected_row_slope) < abs(row_slope) * 0.1
        col_improvement = abs(corrected_col_slope) < abs(col_slope) * 0.1
        
        print(f"Row tilt corrected: {row_improvement}")
        print(f"Col tilt corrected: {col_improvement}")
        
        return corrected_grid

    def apply_tilt_correction(self):
        """Apply GEOMETRIC tilt correction to make grid lines perfectly straight"""
        if self.stl_mesh is None:
            self.statusBar().showMessage("Please load an STL file first")
            return
        
        try:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(" %p%")
            QApplication.processEvents()
            
            # Extract vertices from the STL mesh
            vertices = self.stl_mesh.points.reshape(-1, 3)
            x, y, z = vertices[:, 0] * 1000, vertices[:, 1] * 1000, vertices[:, 2] * 1000 

            # Create high-resolution grid (coordinates in micrometers)
            grid_size = 400
            x_grid = np.linspace(x.min(), x.max(), grid_size)  # μm
            y_grid = np.linspace(y.min(), y.max(), grid_size)  # μm
            
            self.progress_bar.setValue(20)
            
            # Create high-resolution grid
            grid_size = 400
            x_grid = np.linspace(x.min(), x.max(), grid_size)
            y_grid = np.linspace(y.min(), y.max(), grid_size)
            self.x_grid = x_grid
            self.y_grid = y_grid
            
            # Create height grid using maximum values in each cell
            z_grid = np.zeros((grid_size, grid_size))
            for i in range(len(x)):
                x_idx = np.clip(np.searchsorted(x_grid, x[i]) - 1, 0, grid_size - 1)
                y_idx = np.clip(np.searchsorted(y_grid, y[i]) - 1, 0, grid_size - 1)
                z_grid[y_idx, x_idx] = max(z_grid[y_idx, x_idx], z[i])
            
            self.progress_bar.setValue(40)
            
            # Apply minimal smoothing
            z_grid_smooth = gaussian_filter(z_grid, sigma=0.2)
            
            # GRID-BASED GEOMETRIC CORRECTION
            print("Starting grid-based geometric tilt correction...")
            
            # First detect the grid pattern to understand the distortion
            # Create a rough binary to find grid structure
            threshold = np.percentile(z_grid_smooth[z_grid_smooth > 0], 70)
            rough_binary = z_grid_smooth > threshold
            
            # Find projections to detect grid lines
            x_projection = np.sum(rough_binary, axis=0)
            y_projection = np.sum(rough_binary, axis=1)
            
            # Find peaks in projections (grid lines)
            from scipy.signal import find_peaks
            
            x_peaks, _ = find_peaks(x_projection, height=np.max(x_projection) * 0.3, distance=15)
            y_peaks, _ = find_peaks(y_projection, height=np.max(y_projection) * 0.3, distance=15)
            
            print(f"Detected {len(x_peaks)} vertical lines, {len(y_peaks)} horizontal lines")
            
            self.progress_bar.setValue(60)
            
            # POLYNOMIAL DETRENDING for each row and column
            rows, cols = z_grid_smooth.shape
            z_corrected = z_grid_smooth.copy()
            
            # Correct each row (horizontal detrending)
            for i in range(rows):
                row_data = z_grid_smooth[i, :]
                valid_mask = row_data > 0
                
                if np.sum(valid_mask) > 10:  # Need enough points
                    valid_cols = np.where(valid_mask)[0]
                    valid_values = row_data[valid_mask]
                    
                    # Fit quadratic polynomial to remove curvature
                    if len(valid_values) > 3:
                        coeffs = np.polyfit(valid_cols, valid_values, 2)
                        poly_curve = np.polyval(coeffs, valid_cols)
                        
                        # Remove the curve, keep only the mean level
                        mean_level = np.mean(valid_values)
                        z_corrected[i, valid_mask] = valid_values - poly_curve + mean_level
            
            # Correct each column (vertical detrending)
            for j in range(cols):
                col_data = z_corrected[:, j]
                valid_mask = col_data > 0
                
                if np.sum(valid_mask) > 10:  # Need enough points
                    valid_rows = np.where(valid_mask)[0]
                    valid_values = col_data[valid_mask]
                    
                    # Fit quadratic polynomial to remove curvature
                    if len(valid_values) > 3:
                        coeffs = np.polyfit(valid_rows, valid_values, 2)
                        poly_curve = np.polyval(coeffs, valid_rows)
                        
                        # Remove the curve, keep only the mean level
                        mean_level = np.mean(valid_values)
                        z_corrected[valid_mask, j] = valid_values - poly_curve + mean_level
            
            self.progress_bar.setValue(80)
            
            # MODIFIED PADDING - Apply reduced padding that preserves edge plots
            padding_width = 15  # Reduced from 30 to preserve edge plots
            z_padded = z_corrected.copy()
            
            # Apply softer gradient padding only at extreme edges
            edge_width = 5  # Only pad the very edges
            
            # Top and bottom edges - soft gradient
            for i in range(edge_width):
                # Top edge
                blend_factor = i / edge_width
                interior_value = np.mean(z_corrected[edge_width:edge_width+5, :], axis=0)
                z_padded[i, :] = z_corrected[i, :] * blend_factor + interior_value * (1 - blend_factor)
                
                # Bottom edge
                bottom_i = rows - 1 - i
                interior_value = np.mean(z_corrected[rows-edge_width-5:rows-edge_width, :], axis=0)
                z_padded[bottom_i, :] = z_corrected[bottom_i, :] * blend_factor + interior_value * (1 - blend_factor)
            
            # Left and right edges - soft gradient
            for j in range(edge_width):
                # Left edge
                blend_factor = j / edge_width
                interior_value = np.mean(z_corrected[:, edge_width:edge_width+5], axis=1)
                z_padded[:, j] = z_corrected[:, j] * blend_factor + interior_value * (1 - blend_factor)
                
                # Right edge
                right_j = cols - 1 - j
                interior_value = np.mean(z_corrected[:, cols-edge_width-5:cols-edge_width], axis=1)
                z_padded[:, right_j] = z_corrected[:, right_j] * blend_factor + interior_value * (1 - blend_factor)
            
            # Store the corrected grid
            self.corrected_grid = z_padded
            
            # Create clean binary image with resolution-specific threshold handling
            valid_data = z_padded[z_padded > 0]
            if len(valid_data) > 0:
                # Use resolution-specific thresholds
                resolution_category = self.calculate_resolution()
    
                resolution_thresholds = {
                    "*2.5": 95,
                    "*5": 95,
                    "*10": 97,
                    "*25": 97
                }
    
                threshold_percentile = resolution_thresholds.get(resolution_category, 95)  # Default fallback
                high_threshold = np.percentile(valid_data, threshold_percentile)
                binary_image = z_padded > high_threshold
    
                print(f"Using {threshold_percentile}th percentile threshold for resolution {resolution_category}")
                
                from scipy.ndimage import binary_opening, binary_closing, binary_erosion, label
                
                # Special noise filtering for *25 resolution
                if resolution_category == "*25":
                    # Light morphological opening to remove small noise
                    binary_image = binary_opening(binary_image, iterations=1)
        
                    # Keep only the largest connected component
                    labeled_components, num_components = label(binary_image)
        
                    if num_components > 0:
                        # Find the largest component
                        component_sizes = []
                        for i in range(1, num_components + 1):
                            size = np.sum(labeled_components == i)
                            component_sizes.append((i, size))
            
                        # Keep only the largest component
                        largest_component = max(component_sizes, key=lambda x: x[1])
                        largest_id = largest_component[0]
            
                        # Create new binary image with only the largest component
                        binary_image = (labeled_components == largest_id)
            
                        print(f"*25 resolution: Filtered to largest component (size: {largest_component[1]} pixels)")
                # More conservative morphological cleaning for other resolutions
                else:
                    binary_image = binary_opening(binary_image, iterations=1)
                    binary_image = binary_closing(binary_image, iterations=1)
            else:
                binary_image = z_padded > 0
            
            # Store the binary grid
            self.binary_grid = binary_image
            
            # Display the corrected result
            self.show_geometric_corrected_projection(binary_image, z_padded)
            
            self.progress_bar.setValue(100)
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
            
            self.statusBar().showMessage(
                f"Geometric tilt correction applied! Grid lines should now be straight."
            )
            
        except Exception as e:
            self.statusBar().showMessage(f"Error applying tilt correction: {str(e)}")
            import traceback
            traceback.print_exc()
            self.progress_bar.setValue(0)

    def calculate_tilt_metrics(self, grid):
        """Calculate tilt metrics for comparison"""
        try:
            rows, cols = grid.shape
            corner_size = 20
            
            # Extract corner regions (avoiding zero padding areas)
            margin = 25  # Avoid padded areas
            
            if rows > 2*margin and cols > 2*margin:
                # Four corners avoiding padded edges
                top_left = np.mean(grid[margin:margin+corner_size, margin:margin+corner_size])
                top_right = np.mean(grid[margin:margin+corner_size, -margin-corner_size:-margin])
                bottom_left = np.mean(grid[-margin-corner_size:-margin, margin:margin+corner_size])
                bottom_right = np.mean(grid[-margin-corner_size:-margin, -margin-corner_size:-margin])
                
                # Calculate differences
                horizontal_diff = abs(top_left - top_right) + abs(bottom_left - bottom_right)
                vertical_diff = abs(top_left - bottom_left) + abs(top_right - bottom_right)
                max_diff = max(horizontal_diff, vertical_diff)
                
                return {
                    'top_left': top_left,
                    'top_right': top_right,
                    'bottom_left': bottom_left,
                    'bottom_right': bottom_right,
                    'horizontal_diff': horizontal_diff,
                    'vertical_diff': vertical_diff,
                    'max_diff': max_diff
                }
            else:
                return {'max_diff': 0}
                
        except Exception as e:
            print(f"Error calculating tilt metrics: {e}")
            return {'max_diff': 0}

    def show_geometric_corrected_projection(self, binary_image, corrected_grid):
        """Display geometrically corrected projection with clean appearance"""
        
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        # Create clean visualization
        display_image = binary_image.astype(float)
        
        # Display the corrected image
        im = ax.imshow(
            display_image,
            cmap='gray',
            origin='lower',
            extent=[self.x_grid.min(), self.x_grid.max(), self.y_grid.min(), self.y_grid.max()],
            aspect='auto',
            interpolation='nearest',
            vmin=0,
            vmax=1
        )
        
        # Clean appearance
        ax.set_facecolor('black')
        self.figure.patch.set_facecolor('white')
        
        # Title and labels
        ax.set_title("Image corrigée", 
                    fontsize=14, fontweight="bold")
        ax.set_xlabel("X (mm)", fontsize=12)
        ax.set_ylabel("Y (mm)", fontsize=12)
        
        self.figure.tight_layout()
        self.canvas.draw()

    def apply_advanced_gradient_correction(self, grid):
        """Apply advanced gradient correction with zero padding"""
        rows, cols = grid.shape
        
        # Create a mask for valid (non-zero) data
        valid_mask = grid > 0
        
        if np.sum(valid_mask) < 100:
            return grid
        
        # Calculate gradients only on valid data
        valid_indices = np.where(valid_mask)
        
        # Fit 2D polynomial surface to remove systematic gradients
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import LinearRegression
        
        # Create coordinate arrays for valid points
        row_coords, col_coords = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
        
        X_valid = col_coords[valid_mask].reshape(-1, 1)
        Y_valid = row_coords[valid_mask].reshape(-1, 1)
        Z_valid = grid[valid_mask]
        
        # Create polynomial features (up to degree 2)
        poly = PolynomialFeatures(degree=2)
        XY_poly = poly.fit_transform(np.column_stack([X_valid.ravel(), Y_valid.ravel()]))
        
        # Fit polynomial surface
        model = LinearRegression()
        model.fit(XY_poly, Z_valid)
        
        # Create correction surface for all points
        XY_all = np.column_stack([col_coords.ravel(), row_coords.ravel()])
        XY_all_poly = poly.transform(XY_all)
        correction_surface = model.predict(XY_all_poly).reshape(rows, cols)
        
        # Apply correction only to valid areas
        corrected_grid = grid.copy()
        corrected_grid[valid_mask] = grid[valid_mask] - correction_surface[valid_mask]
        
        # Restore mean level
        mean_level = np.mean(grid[valid_mask])
        corrected_grid[valid_mask] = corrected_grid[valid_mask] + mean_level
        
        return corrected_grid
    
    def check_corner_heights(self, grid):
        """Check the heights at the four corners of the grid"""
        rows, cols = grid.shape
        corner_size = 20  # Average over 20x20 pixel regions at corners
        
        # Four corners
        top_left = np.mean(grid[:corner_size, :corner_size])
        top_right = np.mean(grid[:corner_size, -corner_size:])
        bottom_left = np.mean(grid[-corner_size:, :corner_size])
        bottom_right = np.mean(grid[-corner_size:, -corner_size:])
        
        return {
            'top_left': top_left,
            'top_right': top_right, 
            'bottom_left': bottom_left,
            'bottom_right': bottom_right
        }
    
    def show_corrected_projection(self, binary_image, corrected_grid):
        """Display the corrected projection showing the tilt correction results"""
        
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        # Display as pure black and white
        im = ax.imshow(
            binary_image.astype(float),
            cmap='gray',
            origin='lower',
            extent=[self.x_grid.min(), self.x_grid.max(), self.y_grid.min(), self.y_grid.max()],
            aspect='auto',
            interpolation='nearest',
            vmin=0,
            vmax=1
        )
        
        # Clean appearance - no grid
        ax.grid(False)
        
        # Set title and labels
        ax.set_title("Image corrigée", fontsize=14, fontweight="bold")
        ax.set_xlabel("X (µm)", fontsize=12)
        ax.set_ylabel("Y (µm)", fontsize=12)
        
        # Check if tilt was actually corrected
        corners = self.check_corner_heights(corrected_grid)
        
        # Calculate corner differences to show tilt correction
        horizontal_diff = abs(corners['top_left'] - corners['top_right']) + abs(corners['bottom_left'] - corners['bottom_right'])
        vertical_diff = abs(corners['top_left'] - corners['bottom_left']) + abs(corners['top_right'] - corners['bottom_right'])
        
        peak_pixels = np.sum(binary_image)
        
        stats_text = f"Correction d'inclinaison:\n"
        stats_text += f"Différence horizontale: {horizontal_diff:.6f}\n"
        stats_text += f"Différence verticale: {vertical_diff:.6f}\n"
        stats_text += f"Pics détectés: {peak_pixels:.0f} pixels"
        
        ax.text(
            0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(facecolor='white', alpha=0.9, boxstyle="round,pad=0.5", edgecolor='black')
        )
        
        # Set clean white background
        self.figure.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        self.figure.tight_layout()
        self.canvas.draw()

    def analyze_tilt_strong(self, height_grid, resolution_category):
        """
        STRONG tilt analysis that actually corrects the tilt properly
        """
        grid_size = height_grid.shape[0]
        
        # Apply minimal smoothing to preserve structure
        height_grid_smooth = gaussian_filter(height_grid, sigma=0.2)
        
        # Calculate tilt using edge analysis (more robust)
        # Get the four corner regions
        corner_size = grid_size // 8
        
        # Top-left corner
        tl = np.mean(height_grid_smooth[:corner_size, :corner_size])
        # Top-right corner  
        tr = np.mean(height_grid_smooth[:corner_size, -corner_size:])
        # Bottom-left corner
        bl = np.mean(height_grid_smooth[-corner_size:, :corner_size])
        # Bottom-right corner
        br = np.mean(height_grid_smooth[-corner_size:, -corner_size:])
        
        # Calculate tilt angles using corner differences
        # X-axis tilt (left-right difference)
        left_avg = (tl + bl) / 2
        right_avg = (tr + br) / 2
        x_tilt_raw = np.arctan2(right_avg - left_avg, grid_size) * 180 / np.pi
        
        # Y-axis tilt (top-bottom difference) 
        top_avg = (tl + tr) / 2
        bottom_avg = (bl + br) / 2
        y_tilt_raw = np.arctan2(bottom_avg - top_avg, grid_size) * 180 / np.pi
        
        # Apply strong scaling based on resolution
        scaling_factors = {
            "*2.5": 2.0,   # Very strong correction
            "*5": 1.8,     # Strong correction
            "*10": 1.5,    # Good correction
            "*25": 1.2     # Moderate correction
        }
        
        scale = scaling_factors.get(resolution_category, 1.5)
        
        angle_x = x_tilt_raw * scale
        angle_y = y_tilt_raw * scale
        angle_z = 0  # Keep simple
        
        print(f"Strong tilt analysis for {resolution_category}:")
        print(f"  Raw X-tilt: {x_tilt_raw:.3f}° -> Scaled: {angle_x:.3f}° (scale={scale})")
        print(f"  Raw Y-tilt: {y_tilt_raw:.3f}° -> Scaled: {angle_y:.3f}° (scale={scale})")
        
        return angle_x, angle_y, angle_z

    def detect_grid_for_tilt_resolution_aware(self, height_grid, params):
        """Detect grid lines with resolution-aware parameters"""
        # Apply edge detection with resolution-appropriate parameters
        dx = ndimage.sobel(height_grid, axis=1)
        dy = ndimage.sobel(height_grid, axis=0)
        gradient_magnitude = np.sqrt(dx**2 + dy**2)
        
        # Use resolution-aware threshold
        threshold_percentile = params["grid_line_threshold"] * 100
        threshold = np.percentile(gradient_magnitude, threshold_percentile)
        grid_lines = gradient_magnitude > threshold
        
        # Morphological operations with resolution-aware kernels
        if params["grid_line_threshold"] > 0.6:  # Higher resolution
            horizontal_kernel = np.ones((1, 3))  # Smaller kernel
            vertical_kernel = np.ones((3, 1))
        else:  # Lower resolution  
            horizontal_kernel = np.ones((1, 5))  # Larger kernel
            vertical_kernel = np.ones((5, 1))
        
        horizontal_lines = ndimage.binary_closing(grid_lines, structure=horizontal_kernel)
        vertical_lines = ndimage.binary_closing(grid_lines, structure=vertical_kernel)
        
        # Remove overlap
        horizontal_lines = horizontal_lines & ~vertical_lines
        
        return horizontal_lines, vertical_lines

    def apply_enhanced_tilt_correction_resolution_aware(self, input_mesh, angle_x, angle_y, angle_z, resolution_category):
        """Apply enhanced tilt correction with resolution scaling"""
        if not TRIMESH_AVAILABLE:
            return input_mesh
            
        if isinstance(input_mesh, trimesh.Trimesh):
            mesh_data = input_mesh.copy()
        else:
            vertices = input_mesh.vectors.reshape(-1, 3)
            faces = np.arange(len(vertices) // 3).reshape(-1, 1) * 3
            faces = np.hstack([faces, faces + 1, faces + 2])
            mesh_data = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Convert to radians
        angle_x_rad = -np.radians(angle_x)
        angle_y_rad = -np.radians(angle_y)  
        angle_z_rad = -np.radians(angle_z)
        
        rotation_x = trimesh.transformations.rotation_matrix(angle_x_rad, [1, 0, 0])
        rotation_y = trimesh.transformations.rotation_matrix(angle_y_rad, [0, 1, 0])
        rotation_z = trimesh.transformations.rotation_matrix(angle_z_rad, [0, 0, 1])
        
        transform = trimesh.transformations.concatenate_matrices(rotation_z, rotation_y, rotation_x)
        mesh_data.apply_transform(transform)
        
        return mesh_data

    def apply_aggressive_gradient_correction_with_padding(self, grid, resolution_category):
        """
        Enhanced gradient correction with gradient border padding for better visualization
        """
        rows, cols = grid.shape
        
        # Save original average brightness
        original_mean = np.mean(grid)
        
        print(f"Enhanced gradient correction with padding for {resolution_category}:")
        print(f"  Original average brightness: {original_mean:.6f}")
        
        # Analyze brightness profile column by column AND row by row
        column_means = np.mean(grid, axis=0)
        row_means = np.mean(grid, axis=1)
        
        # Create very aggressive correction for columns (left-right gradient)
        x_positions = np.arange(cols)
        A = np.vstack([x_positions, np.ones(len(x_positions))]).T
        col_slope, col_intercept = np.linalg.lstsq(A, column_means, rcond=None)[0]
        
        # Create very aggressive correction for rows (top-bottom gradient)  
        y_positions = np.arange(rows)
        A = np.vstack([y_positions, np.ones(len(y_positions))]).T
        row_slope, row_intercept = np.linalg.lstsq(A, row_means, rcond=None)[0]
        
        print(f"  Column gradient slope: {col_slope:.8f}")
        print(f"  Row gradient slope: {row_slope:.8f}")
        
        # Apply very strong correction (amplify by 3x-5x)
        strength_factors = {
            "*2.5": 5.0,   # Very strong
            "*5": 4.0,     # Strong  
            "*10": 3.5,    # Good
            "*25": 3.0     # Moderate
        }
        
        strength = strength_factors.get(resolution_category, 3.5)
        
        # Create correction grid with enhanced padding
        correction_grid = np.zeros_like(grid)
        for i in range(rows):
            for j in range(cols):
                # Correct both column and row gradients
                col_correction = -col_slope * (j - cols//2) * strength
                row_correction = -row_slope * (i - rows//2) * strength
                correction_grid[i, j] = col_correction + row_correction
        
        # Apply very strong smoothing to the correction
        correction_grid = gaussian_filter(correction_grid, sigma=25)
        
        # Apply correction
        corrected = grid + correction_grid
        
        # Maintain original average brightness
        corrected_mean = np.mean(corrected)
        brightness_offset = original_mean - corrected_mean
        corrected = corrected + brightness_offset
        
        # ENHANCED GRADIENT BORDER PADDING
        # Create gradient padding at edges to smooth transitions
        padding_width = min(20, rows//10, cols//10)  # Adaptive padding width
        
        # Top and bottom padding
        for i in range(padding_width):
            # Top edge - blend with edge values
            blend_factor = i / padding_width
            edge_value = corrected[padding_width, :]
            corrected[i, :] = edge_value * blend_factor + corrected[i, :] * (1 - blend_factor)
            
            # Bottom edge
            bottom_i = rows - 1 - i
            edge_value = corrected[rows - 1 - padding_width, :]
            corrected[bottom_i, :] = edge_value * blend_factor + corrected[bottom_i, :] * (1 - blend_factor)
        
        # Left and right padding
        for j in range(padding_width):
            # Left edge
            blend_factor = j / padding_width
            edge_value = corrected[:, padding_width]
            corrected[:, j] = edge_value * blend_factor + corrected[:, j] * (1 - blend_factor)
            
            # Right edge
            right_j = cols - 1 - j
            edge_value = corrected[:, cols - 1 - padding_width]
            corrected[:, right_j] = edge_value * blend_factor + corrected[:, right_j] * (1 - blend_factor)
        
        # Final verification
        final_column_means = np.mean(corrected, axis=0)
        final_row_means = np.mean(corrected, axis=1)
        
        left_avg = np.mean(final_column_means[:cols//4])
        right_avg = np.mean(final_column_means[3*cols//4:])
        top_avg = np.mean(final_row_means[:rows//4])
        bottom_avg = np.mean(final_row_means[3*rows//4:])
        
        print(f"  After correction with padding (strength={strength}):")
        print(f"    Left-Right difference: {left_avg - right_avg:.8f}")
        print(f"    Top-Bottom difference: {top_avg - bottom_avg:.8f}")
        
        return corrected

    def calculate_resolution(self):
        """
        CORRECTED resolution detection based on physical dimensions with better thresholds
        """
        try:
            # Get physical dimensions from grid
            if not hasattr(self, 'x_grid') or not hasattr(self, 'y_grid') or \
               self.x_grid is None or self.y_grid is None:
                return "*10"  # Default if no grid data
            
            physical_extent = [
                self.x_grid.min(),
                self.x_grid.max(),
                self.y_grid.min(),
                self.y_grid.max()
            ]
            
            # Calculate physical dimensions
            physical_width = physical_extent[1] - physical_extent[0]
            physical_height = physical_extent[3] - physical_extent[2]
            
            if physical_width <= 0 or physical_height <= 0:
                return "*10"  # Default if invalid dimensions
            
            # Calculate total physical area
            total_area = physical_width * physical_height
            
            # Print debug info
            print(f"Physical dimensions: W={physical_width:.4f}mm, H={physical_height:.4f}mm, Area={total_area:.6f}mm²")
            
            # CORRECTED resolution classification based on total area:
            # Smaller area = higher magnification (more zoomed in)
            if total_area < 0.05:      # Very small area < 0.05 mm²
                category = "*25"       # Highest magnification  
            elif total_area < 0.4:     # Small area < 0.4 mm²  
                category = "*10"       # High magnification
            elif total_area < 1.5:     # Medium area < 1.5 mm²
                category = "*5"        # Medium magnification
            else:                      # Large area >= 1.5 mm²
                category = "*2.5"      # Lowest magnification
            
            print(f"Detected resolution category: {category}")
            self.category_x = category
            return category
            
        except Exception as e:
            print(f"Error in resolution calculation: {str(e)}")
            return "*10"  # Default fallback

    def detect_plots_from_heatmap(self):
        """
        Detect plots from heatmap - uses corrected data if available with improved edge detection
        """
        try:
            # Check if we have tilt-corrected data first
            if hasattr(self, 'corrected_grid') and self.corrected_grid is not None:
                self.statusBar().showMessage("Using tilt-corrected data for plot detection")
                
                # Use the corrected binary image if available
                if hasattr(self, 'binary_grid') and self.binary_grid is not None:
                    binary_image = self.binary_grid
                else:
                    # Create binary from corrected grid with better edge preservation
                    high_threshold = np.percentile(self.corrected_grid[self.corrected_grid > 0], 70)
                    binary_image = self.corrected_grid > high_threshold
                    
                    # Minimal cleanup to preserve edge plots
                    from scipy.ndimage import binary_opening, binary_closing
                    binary_image = binary_opening(binary_image, iterations=1)
                    binary_image = binary_closing(binary_image, iterations=1)
                
                x_min, x_max = self.x_grid.min(), self.x_grid.max()
                y_min, y_max = self.y_grid.min(), self.y_grid.max()
                
            else:
                # Fall back to original STL processing
                if self.points is None:
                    self.statusBar().showMessage("Please load an STL file first")
                    return
                
                self.statusBar().showMessage("No tilt correction applied, using original STL data")
                
                # Create progress indicator
                self.progress_bar.setValue(0)
                self.progress_bar.setFormat("%p%")
                QApplication.processEvents()
                
                # Extract data from the STL
                points = self.points
                x_points, y_points, z_points = points[:, 0], points[:, 1], points[:, 2]
                
                # Generate grid
                grid_size = 400
                x_grid = np.linspace(x_points.min(), x_points.max(), grid_size)
                y_grid = np.linspace(y_points.min(), y_points.max(), grid_size)
                z_grid = np.zeros((grid_size, grid_size))
                
                self.x_grid = x_grid
                self.y_grid = y_grid
                
                # Fill grid
                for i in range(len(x_points)):
                    x_idx = np.clip(np.searchsorted(x_grid, x_points[i]) - 1, 0, grid_size - 1)
                    y_idx = np.clip(np.searchsorted(y_grid, y_points[i]) - 1, 0, grid_size - 1)
                    z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z_points[i])
                
                # Apply smoothing
                z_grid_smooth = gaussian_filter(z_grid, sigma=0.5)
                
                # Create binary image
                high_threshold = np.percentile(z_grid_smooth, 75)
                binary_image = z_grid_smooth > high_threshold
                
                # Clean up
                from scipy.ndimage import binary_opening, binary_closing
                binary_image = binary_opening(binary_image, iterations=1)
                binary_image = binary_closing(binary_image, iterations=1)
                
                x_min, x_max = x_points.min(), x_points.max()
                y_min, y_max = y_points.min(), y_points.max()
            
            # IMPROVED PROJECTION-BASED DETECTION
            # Project binary image to find peaks with edge consideration
            
            # Weight the projections to emphasize edge regions
            rows, cols = binary_image.shape
            
            # Create weight matrices that give more importance to edge regions
            row_weights = np.ones(rows)
            col_weights = np.ones(cols)
            
            # Boost edge regions (first and last 20% of each dimension)
            edge_boost = 1.5
            edge_size_rows = max(1, rows // 5)
            edge_size_cols = max(1, cols // 5)
            
            row_weights[:edge_size_rows] *= edge_boost
            row_weights[-edge_size_rows:] *= edge_boost
            col_weights[:edge_size_cols] *= edge_boost
            col_weights[-edge_size_cols:] *= edge_boost
            
            # Apply weighted projections
            x_projection = np.sum(binary_image * row_weights[:, np.newaxis], axis=0)
            y_projection = np.sum(binary_image * col_weights[np.newaxis, :], axis=1)
            
            # Find peaks in projections
            from scipy.signal import find_peaks
            
            # Get expected grid dimensions
            resolution_category = self.calculate_resolution()
            expected_rows, expected_cols = self.get_expected_plots(resolution_category)
            
            # Calculate parameters with edge consideration
            min_distance_x = max(5, binary_image.shape[1] // (expected_cols + 3))  # More lenient
            min_distance_y = max(5, binary_image.shape[0] // (expected_rows + 3))  # More lenient
            
            # Find peaks with lower thresholds to catch edge plots
            x_height_threshold = np.max(x_projection) * 0.15  # Reduced from 0.25
            y_height_threshold = np.max(y_projection) * 0.15  # Reduced from 0.25
            
            x_peaks, _ = find_peaks(x_projection, height=x_height_threshold, distance=min_distance_x)
            y_peaks, _ = find_peaks(y_projection, height=y_height_threshold, distance=min_distance_y)
            
            # Convert to physical coordinates
            if len(x_peaks) > 0 and len(y_peaks) > 0:
                x_positions = x_min + (x_peaks / (binary_image.shape[1] - 1)) * (x_max - x_min)
                y_positions = y_min + (y_peaks / (binary_image.shape[0] - 1)) * (y_max - y_min)
                
                # Create grid intersections
                self.barycenters = []
                for x_pos in x_positions:
                    for y_pos in y_positions:
                        self.barycenters.append((x_pos, y_pos))
            else:
                self.barycenters = []
            
            # Visualize
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # Display binary image
            im = ax.imshow(
                binary_image.astype(float),
                cmap='gray',
                origin='lower',
                extent=[x_min, x_max, y_min, y_max],
                aspect='auto',
                interpolation='nearest',
                vmin=0,
                vmax=1
            )
            
            # Mark detected centroids
            if self.barycenters:
                centroid_x = [p[0] for p in self.barycenters]
                centroid_y = [p[1] for p in self.barycenters]
                ax.scatter(centroid_x, centroid_y, color='red', marker='x', s=80, linewidths=2.5)
            
            ax.grid(False)
            
            # Title shows correction status
            correction_status = " (Tilt Corrected)" if hasattr(self, 'corrected_grid') and self.corrected_grid is not None else ""
            ax.set_title(f"Pics détectés: {len(self.barycenters)}", fontsize=14, fontweight="bold")
            ax.set_xlabel("X (μm)", fontsize=12)
            ax.set_ylabel("Y (μm)", fontsize=12)
            
            self.figure.patch.set_facecolor('white')
            ax.set_facecolor('white')
            self.figure.tight_layout()
            self.canvas.draw()
            
            correction_note = " (using tilt-corrected data)" if hasattr(self, 'corrected_grid') and self.corrected_grid is not None else ""
            self.statusBar().showMessage(f"Détectés {len(self.barycenters)} pics")
            
        except Exception as e:
            self.statusBar().showMessage(f"Error in plot detection: {str(e)}")
            import traceback
            traceback.print_exc()

    def get_expected_plots(self, resolution_category):
        """Get expected number of plots based on corrected resolution categories"""
        if resolution_category == "*2.5":
            return (8, 10)  # 8 rows x 10 cols = 80 plots (large area, low mag)
        elif resolution_category == "*5":  
            return (5, 6)   # 5 rows x 6 cols = 30 plots (medium area)
        elif resolution_category == "*10":
            return (3, 3)   # 3 rows x 3 cols = 9 plots (small area, high mag)
        elif resolution_category == "*25":
            return (1, 1)   # 1 row x 1 col = 1 plot (very small area, highest mag)
        else:
            return (6, 8)   # Default
        
    def generate_regular_grid(self, resolution_category):
        """Generate a regular grid of plot positions"""
        expected_rows, expected_cols = self.get_expected_plots(resolution_category)
        
        x_min, x_max = self.x_grid.min(), self.x_grid.max()
        y_min, y_max = self.y_grid.min(), self.y_grid.max()
        
        # Create margins
        x_margin = (x_max - x_min) * 0.05
        y_margin = (y_max - y_min) * 0.05
        
        # Calculate step sizes
        x_step = (x_max - x_min - 2 * x_margin) / (expected_cols - 1) if expected_cols > 1 else 0
        y_step = (y_max - y_min - 2 * y_margin) / (expected_rows - 1) if expected_rows > 1 else 0
        
        # Generate grid points
        barycenters = []
        for col in range(expected_cols):
            for row in range(expected_rows):
                x_pos = x_min + x_margin + col * x_step
                y_pos = y_min + y_margin + row * y_step
                barycenters.append((x_pos, y_pos))
        
        return barycenters
    
    def detect_levels(self):
        """Improved grid detection to identify X and Y levels that align with detected plots"""
        if self.binary_grid is None or self.points is None:
            self.statusBar().showMessage("Erreur : Grille binaire ou points manquants.")
            return

        if not hasattr(self, "barycenters") or not self.barycenters:
            self.statusBar().showMessage(
                "Aucun barycentre détecté. Veuillez d'abord exécuter la détection de plot."
            )
            return

        # Create progress indicator
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Détection de grille: %p%")
        QApplication.processEvents()

        try:
            # Extract the barycenters into x and y arrays
            if len(self.barycenters) > 0 and isinstance(self.barycenters[0], tuple):
                # Barycenters are stored as tuples
                centers_x = [p[0] for p in self.barycenters]
                centers_y = [p[1] for p in self.barycenters]
            elif len(self.barycenters) > 0 and isinstance(
                self.barycenters[0], np.ndarray
            ):
                # Barycenters are stored as numpy arrays
                centers_x = [p[0] for p in self.barycenters]
                centers_y = [p[1] for p in self.barycenters]
            else:
                self.statusBar().showMessage("Format de barycentre non valide.")
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            print(f"Traitement des barycentres {len(centers_x)} pour la détection de grille")
            self.progress_bar.setValue(20)

            # STEP 1: Identify unique X and Y coordinates from barycenters
            # Function to cluster nearby values
            def cluster_coordinates(coords, tolerance=0.005):
                if not coords:
                    return []
                    
                # Sort coordinates
                sorted_coords = sorted(coords)
                
                # Initialize clusters with the first coordinate
                clusters = [[sorted_coords[0]]]
                
                # Cluster similar coordinates
                for coord in sorted_coords[1:]:
                    # If close to the last cluster, add to it
                    if abs(coord - clusters[-1][-1]) < tolerance:
                        clusters[-1].append(coord)
                    else:
                        # Otherwise, start a new cluster
                        clusters.append([coord])
                
                # Calculate the average for each cluster
                cluster_centers = [sum(cluster) / len(cluster) for cluster in clusters]
                
                return cluster_centers
            
            # Get unique X and Y coordinates by clustering
            unique_x = cluster_coordinates(centers_x)
            unique_y = cluster_coordinates(centers_y)
            
            self.progress_bar.setValue(40)
            
            # STEP 2: Create grid lines using these unique coordinates
            y_levels = []  # Format will be [(a, b), ...] where y = ax + b
            x_levels = []  # Format will be [(a, b), ...] where x = ay + b
            
            # For each unique Y coordinate, create a horizontal line (y = ax + b)
            for y_coord in unique_y:
                # For a horizontal line, a=0, b=y_coord
                y_levels.append((0, y_coord))
            
            # For each unique X coordinate, create a vertical line (x = ay + b)
            for x_coord in unique_x:
                # For a vertical line, a=0, b=x_coord
                x_levels.append((0, x_coord))
            
            self.progress_bar.setValue(60)
            
            # Store the detected levels
            self.detected_levels = {"y_levels": y_levels, "x_levels": x_levels}

            # Update the UI
            self.level_combo.clear()
            self.level_combo.addItems(
                [
                    f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                    for i, (a, b) in enumerate(y_levels)
                ]
                + [
                    f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                    for i, (a, b) in enumerate(x_levels)
                ]
            )

            self.progress_bar.setValue(80)
            
            # VISUALIZATION SECTION - Using axhline and axvline for SINGLE LINES
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor('black')
            self.figure.patch.set_facecolor('black')

            # Get data bounds
            x_min, x_max = self.points[:, 0].min(), self.points[:, 0].max()
            y_min, y_max = self.points[:, 1].min(), self.points[:, 1].max()
            
            # Set the axes limits
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

            # Plot Y levels (horizontal blue lines) - Using axhline for EACH LEVEL
            for a, b in y_levels:
                # b is the y-coordinate
                ax.axhline(y=b, color='blue', linewidth=2.5)
                
            # Plot X levels (vertical green lines) - Using axvline for EACH LEVEL  
            for a, b in x_levels:
                # b is the x-coordinate
                ax.axvline(x=b, color='green', linewidth=2.5)

            # Plot the barycenters (the plots)
            ax.scatter(
                centers_x, 
                centers_y, 
                color="red", 
                s=60, 
                label="Barycentres de plots"
            )

            # Set title and labels
            ax.set_title(
                "Grille détectée (niveaux X et Y)",
                fontsize=14,
                fontweight="bold",
                color="white"
            )
            ax.set_xlabel("X (μm)", fontsize=12, color="white")
            ax.set_ylabel("Y (μm)", fontsize=12, color="white")
            ax.tick_params(colors="white")

            # Create legend with better visibility
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D(
                    [0],
                    [0],
                    color="red",
                    marker="o",
                    linestyle="",
                    markersize=10,
                    markeredgecolor='white',
                    label="Barycentres de plots",
                ),
                Line2D([0], [0], color="blue", linestyle="-", linewidth=2.5, label="Niveaux Y"),
                Line2D([0], [0], color="green", linestyle="-", linewidth=2.5, label="Niveaux X"),
            ]
            legend = ax.legend(handles=legend_elements, loc="upper right", framealpha=0.9)
            for text in legend.get_texts():
                text.set_color("black")

            self.canvas.draw()
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

            self.statusBar().showMessage(
                f"{len(y_levels)} niveaux Y et {len(x_levels)} niveaux X détectés"
            )

        except Exception as e:
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
            self.statusBar().showMessage(f"Erreur dans la détection de la grille : {str(e)}")
            print(f"Erreur dans la détection de la grille : {str(e)}")
            import traceback
            traceback.print_exc()

    def view_signal(self):
        """Display signal profile without height and width calculations"""
        try:
            # VALIDATION
            if self.points is None or len(self.points) == 0:
                self.statusBar().showMessage("Veuillez d'abord charger les données STL !")
                return
                
            # PARSE LEVEL
            level_text = self.level_combo.currentText()
            match = re.search(r'A=([-\d.]+).*B=([-\d.]+)', level_text)
            if not match:
                self.statusBar().showMessage("Format de niveau invalide")
                return
                
            a, b = float(match.group(1)), float(match.group(2))
            
            # Extract level name and parameters for status and UI updates
            if "Ligne en Y" in level_text:
                base_text = f"Ligne en Y {level_text.split('Ligne en Y')[1].split(':')[0].strip()}"
            elif "Ligne en X" in level_text:
                base_text = f"Ligne en X {level_text.split('Ligne en X')[1].split(':')[0].strip()}"
            elif "Line in Y" in level_text:
                base_text = f"Line in Y {level_text.split('Line in Y')[1].split(':')[0].strip()}"
            elif "Line in X" in level_text:
                base_text = f"Line in X {level_text.split('Line in X')[1].split(':')[0].strip()}"
            else:
                base_text = level_text
                
            # Include A and B parameters
            title_text = f"{base_text} (A={a:.4f}, B={b:.4f})"
            
            # Update the viz_label text (this label was added in setup_ui)
            try:
                # First check if the label exists, if not, create it
                if not hasattr(self, 'viz_label'):
                    # Find the viz_frame that contains the plotting canvas
                    for child in self.findChildren(QFrame):
                        if hasattr(child, 'layout') and child.layout() is not None:
                            for i in range(child.layout().count()):
                                item = child.layout().itemAt(i)
                                if item is not None and item.widget() == self.canvas:
                                    # This is the viz_frame, find the viz_label position
                                    viz_label_exists = False
                                    for j in range(child.layout().count()):
                                        item = child.layout().itemAt(j)
                                        if item is not None and item.widget() is not None and isinstance(item.widget(), QLabel) and "Analyse 2D" in item.widget().text():
                                            viz_label_exists = True
                                            # Create our title label
                                            self.viz_label = QLabel(f"Profil du signal: {title_text}")
                                            self.viz_label.setAlignment(Qt.AlignCenter)
                                            self.viz_label.setStyleSheet(
                                                "font-size: 14px; font-weight: bold; color: black; padding: 4px;"
                                            )
                                            # Insert it after the "Analyse 2D" label
                                            child.layout().insertWidget(j+1, self.viz_label)
                                            break
                                    
                                    # If viz_label doesn't exist, add it at the top as fallback
                                    if not viz_label_exists:
                                        self.viz_label = QLabel(f"Profil du signal: {title_text}")
                                        self.viz_label.setAlignment(Qt.AlignCenter)
                                        self.viz_label.setStyleSheet(
                                            "font-size: 14px; font-weight: bold; color: black; padding: 4px;"
                                        )
                                        child.layout().insertWidget(0, self.viz_label)
                                    break
                else:
                    # Update existing label
                    self.viz_label.setText(f"Profil du signal: {title_text}")
                    
                    # Try to ensure it's below the Analyse 2D label if it exists
                    parent = self.viz_label.parent()
                    if parent and hasattr(parent, 'layout') and parent.layout() is not None:
                        layout = parent.layout()
                        viz_label_index = -1
                        analyse_label_index = -1
                        
                        # Find the indices of our labels
                        for i in range(layout.count()):
                            item = layout.itemAt(i)
                            if item and item.widget() == self.viz_label:
                                viz_label_index = i
                            elif item and item.widget() and isinstance(item.widget(), QLabel) and "Analyse 2D" in item.widget().text():
                                analyse_label_index = i
                        
                        # If our label is before the Analyse 2D label, move it
                        if viz_label_index >= 0 and analyse_label_index >= 0 and viz_label_index < analyse_label_index:
                            widget = layout.takeAt(viz_label_index).widget()
                            layout.insertWidget(analyse_label_index + 1, widget)
            except Exception as label_error:
                print(f"Error updating viz_label: {str(label_error)}")
                # Continue even if updating the label fails
                pass
            
            # DATA EXTRACTION
            if "Ligne en Y" in level_text or "Line in Y" in level_text:
                x = self.points[:, 0]
                z = self.points[:, 2]
                distances = np.abs(self.points[:, 1] - (a * x + b))
                axis_label = "X (µm)"
                mode = "Y"
            else:  # X line
                y = self.points[:, 1]
                z = self.points[:, 2]
                distances = np.abs(self.points[:, 0] - (a * y + b))
                axis_label = "Y (µm)"
                mode = "X"
                
            # FILTERING - Use more points for better visualization
            tolerance = 0.2  # Increased tolerance to get more points
            mask = distances <= tolerance
            
            if mode == "Y":
                filtered_axis = x[mask]
            else:
                filtered_axis = y[mask]
                
            filtered_z = z[mask]
            
            if len(filtered_axis) == 0:
                self.statusBar().showMessage("Aucun point trouvé près du niveau sélectionné")
                return
                
            # Sort points by axis position
            sort_indices = np.argsort(filtered_axis)
            filtered_axis = filtered_axis[sort_indices]
            filtered_z = filtered_z[sort_indices]
            
            # Convert to micrometers
            filtered_axis_um = filtered_axis * 1000  # mm to µm
            filtered_z_um = filtered_z * 1000  # mm to µm
            
            # BINNING to create a cleaner signal
            bin_count = 500  # High resolution
            axis_min = np.min(filtered_axis_um)
            axis_max = np.max(filtered_axis_um)
            
            bins = np.linspace(axis_min, axis_max, bin_count + 1)
            bin_centers = (bins[:-1] + bins[1:]) / 2
            
            binned_z = np.zeros(bin_count)
            binned_counts = np.zeros(bin_count)
            
            # Accumulate Z values into bins
            for i in range(len(filtered_axis_um)):
                bin_idx = np.clip(int((filtered_axis_um[i] - axis_min) / (axis_max - axis_min) * bin_count), 0, bin_count - 1)
                binned_z[bin_idx] += filtered_z_um[i]
                binned_counts[bin_idx] += 1
            
            # Calculate average Z for each bin, handle empty bins
            mask = binned_counts > 0
            binned_z[mask] = binned_z[mask] / binned_counts[mask]
            
            # Handle empty bins by interpolation
            if np.any(~mask) and np.any(mask):
                valid_indices = np.where(mask)[0]
                empty_indices = np.where(~mask)[0]
                
                # Only interpolate if we have enough valid points
                if len(valid_indices) > 1:
                    from scipy.interpolate import interp1d
                    
                    # Create interpolator from valid data
                    f = interp1d(bin_centers[valid_indices], binned_z[valid_indices], 
                                  bounds_error=False, fill_value="extrapolate")
                    
                    # Fill empty bins
                    binned_z[empty_indices] = f(bin_centers[empty_indices])
            
            # Apply light smoothing to reduce noise but preserve key features
            from scipy.ndimage import gaussian_filter1d
            smoothed_z = gaussian_filter1d(binned_z, sigma=1.0)
            
            # PLOTTING
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            # Find the main signal region (exclude the drops at the beginning and end)
            z_threshold = np.percentile(smoothed_z, 15)  # Use 15th percentile to identify baseline
            valid_signal = smoothed_z > z_threshold
            
            if np.any(valid_signal):
                valid_indices = np.where(valid_signal)[0]
                start_idx = max(0, valid_indices[0] - 5)  # Add small margin
                end_idx = min(len(smoothed_z) - 1, valid_indices[-1] + 5)
                
                # Plot only the valid signal portion
                ax.plot(bin_centers[start_idx:end_idx], smoothed_z[start_idx:end_idx], 'b-', lw=1.5)
                
                # Adjust axis limits to focus on the valid signal
                x_min = bin_centers[start_idx]
                x_max = bin_centers[end_idx-1]
                margin_x = (x_max - x_min) * 0.05
                ax.set_xlim(x_min - margin_x, x_max + margin_x)
            else:
                # If no valid signal found, plot everything
                ax.plot(bin_centers, smoothed_z, 'b-', lw=1.5)
            
            # Configure grid
            ax.grid(True, linestyle='-', alpha=0.3, color='lightgray')
            
            # Set z limits with reasonable margins
            valid_z = smoothed_z[valid_signal] if np.any(valid_signal) else smoothed_z
            z_min = np.min(valid_z) - (np.max(valid_z) - np.min(valid_z)) * 0.1
            z_max = np.max(valid_z) + (np.max(valid_z) - np.min(valid_z)) * 0.05
            ax.set_ylim(z_min, z_max)
            
            # Label axes
            ax.set_xlabel(axis_label, fontsize=12)
            ax.set_ylabel("Z (µm)", fontsize=12)
            
            # Use tight layout to maximize plot area since we're not using matplotlib title
            self.figure.tight_layout()
            
            # Draw the canvas
            self.canvas.draw()
            
            # Update status bar
            self.statusBar().showMessage(f"Profil du signal affiché pour {title_text}")
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur lors de l'affichage du signal : {str(e)}")
            import traceback
            traceback.print_exc()

    def apply_filter(self):
        """Apply enhanced robust Gaussian filter while preserving signal structure"""
        selected_level = self.level_combo.currentText()
        if not selected_level or not hasattr(self, "points") or self.points is None:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            # Parse level parameters
            import re
            match = re.search(r'A=([-\d.]+).*B=([-\d.]+)', selected_level)
            if match:
                a = float(match.group(1))
                b = float(match.group(2))
            else:
                self.statusBar().showMessage(f"Impossible d'analyser le niveau : {selected_level}")
                return

            # Determine mode from level string
            if "Line in Y" in selected_level or "Ligne en Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level or "Ligne en X" in selected_level:
                mode = "X"
            else:
                self.statusBar().showMessage(f"Format de niveau non reconnu : {selected_level}")
                return

            # Extract points
            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances based on mode
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            # Filter points near the level
            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("Aucun point trouvé pour le niveau sélectionné")
                return

            # Process points based on mode with binning approach
            if mode == "Y":
                # Sort the points by x coordinate
                sorted_indices = np.argsort(x_filtered)
                sorted_x = x_filtered[sorted_indices]
                sorted_z = z_filtered[sorted_indices]

                # Bin the points to ensure we get data at regular intervals
                bin_size = 0.005  # Smaller bins for higher resolution
                x_min, x_max = sorted_x.min(), sorted_x.max()
                num_bins = int((x_max - x_min) / bin_size) + 1

                bin_x = []
                bin_z = []

                for i in range(num_bins):
                    bin_start = x_min + i * bin_size
                    bin_end = x_min + (i + 1) * bin_size

                    mask = (sorted_x >= bin_start) & (sorted_x < bin_end)
                    if np.any(mask):
                        bin_values = sorted_z[mask]
                        bin_x.append((bin_start + bin_end) / 2)
                        bin_z.append(np.mean(bin_values))  # Use mean for regular signal

                axis_values = np.array(bin_x)
                original_signal = np.array(bin_z)

            elif mode == "X":
                # Similar processing for X mode
                sorted_indices = np.argsort(y_filtered)
                sorted_y = y_filtered[sorted_indices]
                sorted_z = z_filtered[sorted_indices]

                bin_size = 0.005  # Smaller bins
                y_min, y_max = sorted_y.min(), sorted_y.max()
                num_bins = int((y_max - y_min) / bin_size) + 1

                bin_y = []
                bin_z = []

                for i in range(num_bins):
                    bin_start = y_min + i * bin_size
                    bin_end = y_min + (i + 1) * bin_size

                    mask = (sorted_y >= bin_start) & (sorted_y < bin_end)
                    if np.any(mask):
                        bin_values = sorted_z[mask]
                        bin_y.append((bin_start + bin_end) / 2)
                        bin_z.append(np.mean(bin_values))  # Use mean for regular signal

                axis_values = np.array(bin_y)
                original_signal = np.array(bin_z)

            # Apply selective Gaussian filter that preserves peaks
            def selective_gaussian_filter(signal, sigma=0.3):
                from scipy.ndimage import gaussian_filter1d
                from scipy.signal import find_peaks
                
                # Detect peaks in the signal
                peaks, _ = find_peaks(signal, prominence=0.001, distance=10)
                
                # Create a mask for regions near peaks
                peak_mask = np.zeros_like(signal, dtype=bool)
                for peak in peaks:
                    # Mark region around peak to preserve
                    radius = 5  # Number of points to preserve around peak
                    start = max(0, peak - radius)
                    end = min(len(signal), peak + radius + 1)
                    peak_mask[start:end] = True
                
                # Apply regular Gaussian filter
                smooth_signal = gaussian_filter1d(signal, sigma=sigma)
                
                # Create hybrid signal - keep original at peaks, filtered elsewhere
                hybrid_signal = np.copy(signal)
                hybrid_signal[~peak_mask] = smooth_signal[~peak_mask]
                
                return hybrid_signal, peak_mask
            
            # Apply targeted filtering
            filtered_signal, peak_mask = selective_gaussian_filter(original_signal, sigma=0.3)

            # Display results
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            # Plot original signal with lower opacity
            ax.plot(
                axis_values,
                original_signal,
                "b-",
                linewidth=1.5,
                alpha=0.5,
                label="Signal original",
            )

            # Plot filtered signal with higher opacity
            ax.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=1.5,
                label=f"Signal filtré (σ=0.3)",
            )

            if mode == "Y":
                ax.set_xlabel("X (mm)", fontsize=12)
                ax.set_ylabel("Z (mm)", fontsize=12)
                ax.set_title(
                    f"Signal filtré pour Y = {a:.2f}X + {b:.2f}", fontsize=14, fontweight="bold"
                )
            elif mode == "X":
                ax.set_xlabel("Y (mm)", fontsize=12)
                ax.set_ylabel("Z (mm)", fontsize=12)
                ax.set_title(
                    f"Signal filtré pour X = {a:.2f}Y + {b:.2f}", fontsize=14, fontweight="bold"
                )

            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)

            self.figure.tight_layout()
            self.canvas.draw()
            self.statusBar().showMessage("Filtre robuste gaussien appliqué avec succès")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur lors de l'application du filtre : {str(e)}")
            import traceback
            traceback.print_exc()

    def analyze_periodicity(self):
        """Analyze periodicity using FFT with enhanced visualization"""
        selected_level = self.level_combo.currentText()
        if not selected_level or not hasattr(self, "points") or self.points is None:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            # Parse level parameters
            parts = selected_level.split(":")
            level_params = parts[1].strip().split(", ")
            a = float(level_params[0].replace("A=", ""))
            b = float(level_params[1].replace("B=", ""))

            # Determine mode
            if "Line in Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level:
                mode = "X"
            else:
                return

            # Get sigma based on resolution category
            sigma_map = {
                "*2.5": 0.8,
                "*5": 2,
                "*10": 3,
                "*15": 4,
                "*25": 5,
                "*50": 8,
                "*75": 9,
                "*100": 10,
            }
            sigma = sigma_map.get(self.category_x, 0.8)

            # Get filtered signal
            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("Aucun point trouvé pour le niveau sélectionné")
                return

            # Extract unique values and max Z
            if mode == "X":
                unique_y = np.unique(y_filtered)
                max_z = np.array(
                    [z_filtered[y_filtered == val].max() for val in unique_y]
                )
                axis_values = unique_y
            elif mode == "Y":
                unique_x = np.unique(x_filtered)
                max_z = np.array(
                    [z_filtered[x_filtered == val].max() for val in unique_x]
                )
                axis_values = unique_x

            # Function to correct outliers
            def correct_outliers(signal, threshold=1.5):
                q1, q3 = np.percentile(signal, [25, 75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

                corrected = signal.copy()
                outliers = (signal < lower) | (signal > upper)
                corrected[outliers] = np.nan

                # Handle all NaN case
                if np.all(np.isnan(corrected)):
                    return signal

                # Interpolate NaN values
                valid = ~np.isnan(corrected)
                indices = np.arange(len(corrected))
                corrected = np.interp(indices, indices[valid], corrected[valid])
                return corrected

            corrected_signal = correct_outliers(max_z)
            filtered_signal = gaussian_filter(corrected_signal, sigma=sigma)

            # Fourier Transform
            N = len(filtered_signal)
            T = axis_values[1] - axis_values[0] if len(axis_values) > 1 else 1.0
            yf = fft(filtered_signal)
            freqs = fftfreq(N, d=T)
            magnitude = np.abs(yf)

            # Get positive frequencies
            positive_freqs = freqs[freqs > 0]
            positive_magnitude = magnitude[freqs > 0]

            # Find dominant frequency
            if len(positive_magnitude) == 0:
                self.statusBar().showMessage("Aucune fréquence positive trouvée")
                return

            dominant_freq = positive_freqs[np.argmax(positive_magnitude)]
            period = 1 / dominant_freq if dominant_freq > 0 else float("inf")

            # Calculate number of plots
            signal_length = axis_values[-1] - axis_values[0]
            num_plots = math.ceil(signal_length / period)

            self.statusBar().showMessage(
                f"Fréquence dominante : {dominant_freq:.4f} Hz, Période : {period:.4f} mm, Plots : {num_plots}"
            )

            # Plot results
            self.figure.clear()

            # Time domain plot
            ax1 = self.figure.add_subplot(211)
            ax1.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=1.5,
                label="Signal filtré",
            )
            ax1.set_title(
                "Signal filtré (domaine temporel)", fontsize=14, fontweight="bold"
            )
            ax1.set_xlabel("Y (mm)" if mode == "X" else "X (mm)", fontsize=12)
            ax1.set_ylabel("Z (mm)", fontsize=12)
            ax1.legend()
            ax1.grid(True, linestyle="--", alpha=0.5)

            # Add period markers
            if period < signal_length:
                current_pos = axis_values[0]
                while current_pos < axis_values[-1]:
                    ax1.axvline(x=current_pos, color="green", alpha=0.3)
                    current_pos += period

            # Frequency domain plot
            ax2 = self.figure.add_subplot(212)
            ax2.plot(
                positive_freqs,
                positive_magnitude,
                "b-",
                linewidth=1.5,
                label="Spectre de magnitude",
            )
            ax2.set_title("Spectre de fréquences", fontsize=14, fontweight="bold")
            ax2.set_xlabel("Fréquence (Hz)", fontsize=12)
            ax2.set_ylabel("Magnitude", fontsize=12)
            ax2.axvline(
                x=dominant_freq,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Fréquence dominante : {dominant_freq:.4f} Hz",
            )
            ax2.legend()
            ax2.grid(True, linestyle="--", alpha=0.5)

            # Add periodicity info
            periodicity_info = f"Analyse de périodicité :\n"
            periodicity_info += f"Fréquence dominante : {dominant_freq:.4f} Hz\n"
            periodicity_info += f"Période : {period:.4f} mm\n"
            periodicity_info += f"Longueur du signal : {signal_length:.4f} mm\n"
            periodicity_info += f"Plots estimées : {num_plots}"

            ax2.text(
                0.62,
                0.65,
                periodicity_info,
                transform=ax2.transAxes,
                fontsize=10,
                bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"),
            )

            self.figure.tight_layout()
            self.canvas.draw()

            # Store results
            self.last_periodicity = period * 1000  # mm to μm
            self.last_num_plots = num_plots

        except Exception as e:
            self.statusBar().showMessage(f"Erreur lors de l'analyse de la périodicité : {str(e)}")

    def calculate_heights(self):
        """Calculate peak heights with advanced baseline detection"""
        selected_level = self.level_combo.currentText()

        # Fix this line to properly check the numpy array
        if not selected_level or not hasattr(self, "points") or self.points is None:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Calcul des hauteurs: %p%")
            QApplication.processEvents()

            # Parse level parameters
            parts = selected_level.split(":")
            level_params = parts[1].strip().split(", ")
            a = float(level_params[0].replace("A=", ""))
            b = float(level_params[1].replace("B=", ""))

            # Determine mode
            if "Line in Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level:
                mode = "X"
            else:
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            # Get sigma based on resolution category
            sigma_map = {
                "*2.5": 0.8,
                "*5": 2,
                "*10": 3,
                "*15": 4,
                "*25": 5,
                "*50": 8,
                "*75": 9,
                "*100": 10,
            }
            sigma = sigma_map.get(self.category_x, 0.8)
            self.progress_bar.setValue(10)

            # Get filtered signal (same as in analyze_periodicity)
            from scipy.signal import find_peaks

            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("Aucun point trouvé pour le niveau sélectionné")
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            self.progress_bar.setValue(20)

            # Extract unique values and max Z
            if mode == "X":
                unique_y = np.unique(y_filtered)
                max_z = np.array(
                    [z_filtered[y_filtered == val].max() for val in unique_y]
                )
                axis_values = unique_y
            elif mode == "Y":
                unique_x = np.unique(x_filtered)
                max_z = np.array(
                    [z_filtered[x_filtered == val].max() for val in unique_x]
                )
                axis_values = unique_x

            self.progress_bar.setValue(40)

            # Correct outliers and apply Gaussian filter
            def correct_outliers(signal, threshold=1.5):
                q1, q3 = np.percentile(signal, [25, 75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

                corrected = signal.copy()
                outliers = (signal < lower) | (signal > upper)
                corrected[outliers] = np.nan

                # Handle all NaN case
                if np.all(np.isnan(corrected)):
                    return signal

                # Interpolate NaN values
                valid = ~np.isnan(corrected)
                indices = np.arange(len(corrected))
                corrected = np.interp(indices, indices[valid], corrected[valid])
                return corrected

            corrected_signal = correct_outliers(max_z)
            filtered_signal = gaussian_filter(corrected_signal, sigma=sigma)
            self.progress_bar.setValue(60)

            # Detect peaks with adaptive parameters
            # First try with standard parameters
            peaks, properties = find_peaks(
                filtered_signal, prominence=0.01, height=0.21, distance=10
            )

            # If too few peaks found, try with more lenient parameters
            if len(peaks) < 3:
                # Calculate adaptive prominence and height thresholds based on signal stats
                signal_range = np.max(filtered_signal) - np.min(filtered_signal)
                prominence_threshold = max(0.005, signal_range * 0.03)
                height_threshold = np.percentile(filtered_signal, 60)  # 60th percentile

                peaks, properties = find_peaks(
                    filtered_signal,
                    prominence=prominence_threshold,
                    height=height_threshold,
                    distance=5,
                )

                self.statusBar().showMessage(
                    f"Utilisation de la détection de pic adaptative ({len(peaks)} pics trouvés)"
                )

            self.progress_bar.setValue(70)

            # Detect minima for baseline calculation
            inverted_signal = -filtered_signal
            minima, _ = find_peaks(inverted_signal, prominence=0.001, distance=1)
            minima_z = filtered_signal[minima]

            # Use 80% of the lowest minima for regression
            percentile_80 = np.percentile(minima_z, 80)
            valid_minima = [
                idx for idx in minima if filtered_signal[idx] <= percentile_80
            ]

            if len(valid_minima) < 2:
                self.statusBar().showMessage(
                    "Minimums valides insuffisants pour la régression. Utilisation de la méthode de secours."
                )
                # Fallback: use lowest 20% of points for baseline
                sorted_indices = np.argsort(filtered_signal)
                num_baseline_points = max(2, int(len(filtered_signal) * 0.2))
                valid_minima = sorted_indices[:num_baseline_points]

            valid_minima = np.array(valid_minima)
            minima_values = axis_values[valid_minima]
            minima_z_filtered = filtered_signal[valid_minima]

            self.progress_bar.setValue(80)

            # Calculate regression line
            coefficients = np.polyfit(minima_values, minima_z_filtered, 1)
            regression_line = np.poly1d(coefficients)

            # Calculate peak heights relative to regression line
            peak_heights = []
            for peak in peaks:
                x_peak = axis_values[peak]
                z_peak = filtered_signal[peak]
                baseline = regression_line(x_peak)
                height = (z_peak - baseline) * 1000.0  # mm to μm

                peak_heights.append(height)

                # Store in all_peak_results
                self.all_peak_results.append(
                    {"level": selected_level, "height": height}
                )

            self.progress_bar.setValue(90)

            # Plot results
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            ax.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=1.5,
                label="Filtered Signal",
            )
            ax.scatter(
                axis_values[peaks],
                filtered_signal[peaks],
                color="blue",
                s=50,
                label="Detected Peaks",
            )
            ax.plot(
                axis_values,
                regression_line(axis_values),
                "g--",
                linewidth=2,
                label="Regression Line (Minima 80%)",
            )

            # Add peak height annotations
            for peak, height in zip(peaks, peak_heights):
                ax.annotate(
                    f"{height:.2f}μm",
                    (axis_values[peak], filtered_signal[peak]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=9,
                    color="blue",
                )

            ax.set_title(
                f"Peak Heights for {selected_level}", fontsize=14, fontweight="bold"
            )
            ax.set_xlabel("X (mm)" if mode == "Y" else "Y (mm)", fontsize=12)
            ax.set_ylabel("Z (mm)", fontsize=12)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)

            # Add summary statistics
            if peak_heights:
                height_stats = f"Peak Height Statistics:\n"
                height_stats += f"Mean: {np.mean(peak_heights):.2f} μm\n"
                height_stats += f"Max: {np.max(peak_heights):.2f} μm\n"
                height_stats += f"Min: {np.min(peak_heights):.2f} μm\n"
                height_stats += f"Std Dev: {np.std(peak_heights):.2f} μm\n"
                height_stats += f"Count: {len(peak_heights)}"

                ax.text(
                    0.02,
                    0.02,
                    height_stats,
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"),
                )

            self.figure.tight_layout()
            self.canvas.draw()
            self.progress_bar.setValue(100)
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

            self.statusBar().showMessage(
                f"Calculated {len(peak_heights)} peak heights. Mean height: {np.mean(peak_heights):.2f} μm"
            )

        except Exception as e:
            self.statusBar().showMessage(f"Error calculating peak heights: {str(e)}")
            if "progress" in locals():
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

    def view_profile_2(self):
        """Calculate distances between peaks with enhanced visualization"""
        selected_level = self.level_combo.currentText()
        if not selected_level or not self.points:
            self.statusBar().showMessage(
                "No level selected. Please detect levels first."
            )
            return

        try:
            # Parse level parameters
            parts = selected_level.split(":")
            level_params = parts[1].strip().split(", ")
            a = float(level_params[0].replace("A=", ""))
            b = float(level_params[1].replace("B=", ""))

            # Determine mode
            if "Line in Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level:
                mode = "X"
            else:
                return

            # Get sigma based on resolution category
            sigma_map = {
                "*2.5": 0.8,
                "*5": 2,
                "*10": 3,
                "*15": 4,
                "*25": 5,
                "*50": 8,
                "*75": 9,
                "*100": 10,
            }
            sigma = sigma_map.get(self.category_x, 0.8)

            # Get filtered signal
            from scipy.signal import find_peaks

            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("No points found for selected level")
                return

            # Extract unique values and max Z
            if mode == "X":
                unique_y = np.unique(y_filtered)
                max_z = np.array(
                    [z_filtered[y_filtered == val].max() for val in unique_y]
                )
                axis_values = unique_y
            elif mode == "Y":
                unique_x = np.unique(x_filtered)
                max_z = np.array(
                    [z_filtered[x_filtered == val].max() for val in unique_x]
                )
                axis_values = unique_x

            # Correct outliers and apply filter
            def correct_outliers(signal, threshold=1.5):
                q1, q3 = np.percentile(signal, [25, 75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

                corrected = signal.copy()
                outliers = (signal < lower) | (signal > upper)
                corrected[outliers] = np.nan

                # Handle all NaN case
                if np.all(np.isnan(corrected)):
                    return signal

                # Interpolate NaN values
                valid = ~np.isnan(corrected)
                indices = np.arange(len(corrected))
                corrected = np.interp(indices, indices[valid], corrected[valid])
                return corrected

            corrected_signal = correct_outliers(max_z)
            filtered_signal = gaussian_filter(corrected_signal, sigma=sigma)

            # Detect peaks with adaptive parameters
            # First try with standard parameters
            peaks, peak_properties = find_peaks(
                filtered_signal, prominence=0.01, height=0.199, distance=3
            )

            # If too few peaks found, try with more lenient parameters
            if len(peaks) < 3:
                # Calculate adaptive prominence and height thresholds
                signal_range = np.max(filtered_signal) - np.min(filtered_signal)
                prominence_threshold = max(0.005, signal_range * 0.03)
                height_threshold = np.percentile(filtered_signal, 60)

                peaks, peak_properties = find_peaks(
                    filtered_signal,
                    prominence=prominence_threshold,
                    height=height_threshold,
                    distance=3,
                )

            # Detect valleys (for baseline)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=0.01, distance=5)

            # Calculate baseline regression
            if len(valleys) > 1:
                valley_x = axis_values[valleys]
                valley_z = filtered_signal[valleys]
                baseline_coefficients = np.polyfit(valley_x, valley_z, 1)
            else:
                baseline_coefficients = np.polyfit(axis_values, filtered_signal, 1)

            baseline_regression = np.poly1d(baseline_coefficients)

            # Find peak endpoints
            peak_end_points = []
            tolerance = 1e-6

            for peak_index in peaks:
                peak_pos = axis_values[peak_index]
                peak_height = filtered_signal[peak_index]
                peak_prominence = peak_properties["prominences"][
                    np.where(peaks == peak_index)[0][0]
                ]

                # Scan for left base point
                left_index = peak_index
                while left_index > 0:
                    current_baseline = baseline_regression(axis_values[left_index])
                    current_signal = filtered_signal[left_index]

                    drop_condition = (
                        (current_signal <= current_baseline + tolerance)
                        or (peak_height - current_signal > peak_prominence * 0.9)
                        or (peak_index - left_index > len(filtered_signal) // 4)
                    )

                    if drop_condition:
                        break

                    left_index -= 1

                # Scan for right base point
                right_index = peak_index
                while right_index < len(filtered_signal) - 1:
                    current_baseline = baseline_regression(axis_values[right_index])
                    current_signal = filtered_signal[right_index]

                    drop_condition = (
                        (current_signal <= current_baseline + tolerance)
                        or (peak_height - current_signal > peak_prominence * 0.9)
                        or (right_index - peak_index > len(filtered_signal) // 4)
                    )

                    if drop_condition:
                        break

                    right_index += 1

                # Ensure base points are distinct
                if left_index == right_index:
                    if left_index > 0:
                        left_index -= 1
                    elif right_index < len(axis_values) - 1:
                        right_index += 1

                # Calculate base point details
                left_point = axis_values[left_index]
                right_point = axis_values[right_index]
                left_regression_value = baseline_regression(left_point)
                right_regression_value = baseline_regression(right_point)

                peak_end_points.append(
                    {
                        "left_point": left_point,
                        "right_point": right_point,
                        "peak_pos": peak_pos,
                        "peak_height": peak_height,
                        "left_regression_value": left_regression_value,
                        "right_regression_value": right_regression_value,
                        "width": abs(right_point - left_point),
                        "prominence": peak_prominence,
                        "left_index": left_index,
                        "right_index": right_index,
                    }
                )

            # Calculate distances between peaks
            distances = []
            for i in range(len(peak_end_points) - 1):
                current_peak = peak_end_points[i]
                next_peak = peak_end_points[i + 1]

                x1 = current_peak["right_point"]
                x2 = next_peak["left_point"]
                y1 = current_peak["right_regression_value"]
                y2 = next_peak["left_regression_value"]

                # Calculate Euclidean distance in micrometers
                distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) * 1000

                distances.append(
                    {
                        "peak_pair": (i, i + 1),
                        "distance": distance,
                        "start_point": (x1, y1),
                        "end_point": (x2, y2),
                    }
                )

            # Store distances
            self.detected_distances = distances

            # Plot results
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            # Plot the filtered signal
            ax.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=1.5,
                label="Filtered Signal",
            )

            # Plot the baseline regression line
            ax.plot(
                axis_values,
                baseline_regression(axis_values),
                "g--",
                linewidth=2,
                label="Linear Regression",
            )

            # Mark the peak end points
            for point in peak_end_points:
                ax.scatter(
                    [point["left_point"], point["right_point"]],
                    [point["left_regression_value"], point["right_regression_value"]],
                    color="red",
                    marker="o",
                    s=40,
                )

            # Mark the peaks
            ax.scatter(
                axis_values[peaks],
                filtered_signal[peaks],
                color="green",
                s=60,
                label="Peaks",
            )

            # Plot distances between peaks
            for dist_info in distances:
                start_x, start_y = dist_info["start_point"]
                end_x, end_y = dist_info["end_point"]

                # Plot the distance line
                ax.plot([start_x, end_x], [start_y, end_y], "k--", alpha=0.5)

                # Add distance label
                mid_x = (start_x + end_x) / 2
                mid_y = (start_y + end_y) / 2
                ax.annotate(
                    f'{dist_info["distance"]:.2f}µm',
                    (mid_x, mid_y),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color="blue",
                    bbox=dict(facecolor="white", alpha=0.7, pad=2),
                )

            # Set labels and title
            ax.set_xlabel("Y (mm)" if mode == "X" else "X (mm)", fontsize=12)
            ax.set_ylabel("Z (mm)", fontsize=12)
            ax.set_title(
                f"Distance measurement for {selected_level}",
                fontsize=14,
                fontweight="bold",
            )

            # Ensure proper x-axis scaling
            ax.set_xlim(axis_values.min(), axis_values.max())

            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.5)

            # Add distance statistics if available
            if distances:
                dist_values = [d["distance"] for d in distances]

                stats_text = f"Distance Statistics:\n"
                stats_text += f"Mean: {np.mean(dist_values):.2f} μm\n"
                stats_text += f"Min: {np.min(dist_values):.2f} μm\n"
                stats_text += f"Max: {np.max(dist_values):.2f} μm\n"
                stats_text += f"Count: {len(dist_values)}"

                ax.text(
                    0.02,
                    0.02,
                    stats_text,
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"),
                )

            self.figure.tight_layout()
            self.canvas.draw()

            self.statusBar().showMessage(
                f"Calculated {len(distances)} distances. Mean distance: {np.mean([d['distance'] for d in distances]):.2f} μm"
                if distances
                else "No distances calculated."
            )

        except Exception as e:
            self.statusBar().showMessage(f"Error calculating distances: {str(e)}")

    def show_derivative(self):
        """Calculate widths of plots with improved accuracy"""
        selected_level = self.level_combo.currentText()
        if not selected_level or not self.points:
            self.statusBar().showMessage(
                "No level selected. Please detect levels first."
            )
            return

        try:
            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Calculating Widths: %p%")
            QApplication.processEvents()

            # Parse level parameters
            parts = selected_level.split(":")
            level_params = parts[1].strip().split(", ")
            a = float(level_params[0].replace("A=", ""))
            b = float(level_params[1].replace("B=", ""))

            # Determine mode
            if "Line in Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level:
                mode = "X"
            else:
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            self.progress_bar.setValue(10)

            # Get sigma based on resolution category
            sigma_map = {
                "*2.5": 0.8,
                "*5": 2,
                "*10": 3,
                "*15": 4,
                "*25": 5,
                "*50": 8,
                "*75": 9,
                "*100": 10,
            }
            sigma = sigma_map.get(self.category_x, 0.8)

            # Get filtered signal
            from scipy.signal import find_peaks
            from sklearn.cluster import DBSCAN

            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("No points found for selected level")
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            self.progress_bar.setValue(20)

            # Extract unique values and max Z
            if mode == "X":
                unique_y = np.unique(y_filtered)
                max_z = np.array(
                    [z_filtered[y_filtered == val].max() for val in unique_y]
                )
                axis_values = unique_y
            elif mode == "Y":
                unique_x = np.unique(x_filtered)
                max_z = np.array(
                    [z_filtered[x_filtered == val].max() for val in unique_x]
                )
                axis_values = unique_x

            self.progress_bar.setValue(30)

            # Correct outliers and apply filter
            def correct_outliers(signal, threshold=1.5):
                q1, q3 = np.percentile(signal, [25, 75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

                corrected = signal.copy()
                outliers = (signal < lower) | (signal > upper)
                corrected[outliers] = np.nan

                # Handle all NaN case
                if np.all(np.isnan(corrected)):
                    return signal

                # Interpolate NaN values
                valid = ~np.isnan(corrected)
                indices = np.arange(len(corrected))
                corrected = np.interp(indices, indices[valid], corrected[valid])
                return corrected

            corrected_signal = correct_outliers(max_z)
            filtered_signal = gaussian_filter(corrected_signal, sigma=sigma)

            self.progress_bar.setValue(40)

            # Find zmin and zmax values
            z_min = np.min(filtered_signal)
            z_max = np.max(filtered_signal)

            # Define threshold range
            threshold_min = z_min
            threshold_max = z_min + 0.002

            # Find start point in the threshold range
            level_start_idx = np.argmax(
                (filtered_signal >= threshold_min) & (filtered_signal <= threshold_max)
            )

            self.progress_bar.setValue(50)

            # Detect periodicity using FFT
            N = len(filtered_signal)
            T = axis_values[1] - axis_values[0] if len(axis_values) > 1 else 1.0
            yf = fft(filtered_signal)
            freqs = fftfreq(N, d=T)
            positive_freqs = freqs[freqs > 0]

            if len(positive_freqs) == 0:
                self.statusBar().showMessage("No positive frequencies found")
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
                return

            dominant_freq = positive_freqs[np.argmax(np.abs(yf[freqs > 0]))]
            period = 1 / dominant_freq if dominant_freq > 0 else float("inf")

            self.progress_bar.setValue(60)

            # Divide signal into segments based on period
            segments = []
            start_idx = level_start_idx

            while start_idx < len(axis_values):
                end_idx = np.searchsorted(axis_values, axis_values[start_idx] + period)
                segments.append((start_idx, min(end_idx, len(axis_values))))
                start_idx = end_idx

            self.progress_bar.setValue(70)

            # Calculate widths for each segment
            self.detected_widths = []
            z_min_period = z_max - 0.005
            z_max_period = z_max

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            colors = plt.cm.get_cmap("tab20", len(segments))

            for i, (start, end) in enumerate(segments):
                segment_values = axis_values[start:end]
                segment_z = filtered_signal[start:end]

                if len(segment_values) == 0:
                    self.detected_widths.append(0)
                    continue

                # Filter segments within range [z_max - 0.005, z_max]
                if not (
                    np.max(segment_z) <= z_max_period
                    and np.max(segment_z) >= z_min_period
                ):
                    self.detected_widths.append(0)
                    continue

                # Find max Z in segment and points near it
                z_max_segment = np.max(segment_z)
                mask_z = (segment_z >= z_max_segment - 0.003) & (
                    segment_z <= z_max_segment
                )
                candidate_values = segment_values[mask_z]
                candidate_z = segment_z[mask_z]

                if len(candidate_values) == 0:
                    self.detected_widths.append(0)
                    continue

                # Use DBSCAN to cluster points by Z only
                points = np.column_stack((candidate_z, np.zeros_like(candidate_z)))
                dbscan = DBSCAN(eps=0.002, min_samples=5)
                clusters = dbscan.fit_predict(points)

                # Find cluster with maximum points
                best_cluster = None
                max_points = 0

                for cluster_id in set(clusters):
                    if cluster_id == -1:  # Skip noise
                        continue

                    cluster_points = candidate_z[clusters == cluster_id]
                    num_points = len(cluster_points)

                    if num_points > max_points:
                        cluster_mask = clusters == cluster_id
                        best_cluster = {
                            "Z mean": np.mean(cluster_points),
                            "Min": np.min(candidate_values[cluster_mask]),
                            "Max": np.max(candidate_values[cluster_mask]),
                            "Points": num_points,
                        }
                        max_points = num_points

                # Calculate width in μm
                width = (
                    (best_cluster["Max"] - best_cluster["Min"]) * 1000
                    if best_cluster
                    else 0
                )

                # Skip if width exceeds 50μm
                if width > 50:
                    self.statusBar().showMessage(
                        f"Width {width:.2f} μm exceeds 50 μm. Segment ignored."
                    )
                    self.detected_widths.append(0)
                    continue

                self.detected_widths.append(width)

                # Plot segment and cluster
                ax.plot(
                    segment_values, segment_z, color=colors(i), label=f"Period {i+1}"
                )

                if best_cluster:
                    ax.hlines(
                        best_cluster["Z mean"],
                        best_cluster["Min"],
                        best_cluster["Max"],
                        colors="r",
                        linestyles="-",
                        linewidth=2,
                    )

                    # Add width annotation
                    ax.annotate(
                        f"{width:.2f} μm",
                        (
                            (best_cluster["Min"] + best_cluster["Max"]) / 2,
                            best_cluster["Z mean"],
                        ),
                        xytext=(0, 10),
                        textcoords="offset points",
                        ha="center",
                        fontsize=9,
                        color="blue",
                        bbox=dict(facecolor="white", alpha=0.7, pad=2),
                    )

            self.progress_bar.setValue(90)

            # Configure plot
            ax.set_xlabel("Y (mm)" if mode == "X" else "X (mm)", fontsize=12)
            ax.set_ylabel("Z (mm)", fontsize=12)
            ax.set_title(
                f"Width calculation for {selected_level}",
                fontsize=14,
                fontweight="bold",
            )
            ax.grid(True, linestyle="--", alpha=0.5)

            # Add width statistics if available
            valid_widths = [w for w in self.detected_widths if w > 0]
            if valid_widths:
                stats_text = f"Width Statistics:\n"
                stats_text += f"Mean: {np.mean(valid_widths):.2f} μm\n"
                stats_text += f"Min: {np.min(valid_widths):.2f} μm\n"
                stats_text += f"Max: {np.max(valid_widths):.2f} μm\n"
                stats_text += f"Count: {len(valid_widths)}"

                ax.text(
                    0.02,
                    0.02,
                    stats_text,
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"),
                )

                self.statusBar().showMessage(
                    f"Calculated {len(valid_widths)} widths. Mean width: {np.mean(valid_widths):.2f} μm"
                )
            else:
                self.statusBar().showMessage("No valid widths detected")

            # Legend with limited entries to avoid overcrowding
            if len(segments) > 10:
                # Create a custom legend with fewer entries
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:5], labels[:5], loc="best", title="First 5 segments")
            else:
                ax.legend(loc="best")

            self.figure.tight_layout()
            self.canvas.draw()
            self.progress_bar.setValue(100)
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

        except Exception as e:
            self.statusBar().showMessage(f"Error calculating widths: {str(e)}")
            if "progress" in locals():
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

    def plot_lines(self):
        """Calculate angles between slopes with enhanced detection"""
        selected_level = self.level_combo.currentText()
        if not selected_level or not self.points:
            self.statusBar().showMessage(
                "No level selected. Please detect levels first."
            )
            return

        try:
            # Parse level parameters
            parts = selected_level.split(":")
            level_params = parts[1].strip().split(", ")
            a = float(level_params[0].replace("A=", ""))
            b = float(level_params[1].replace("B=", ""))

            # Determine mode
            if "Line in Y" in selected_level:
                mode = "Y"
            elif "Line in X" in selected_level:
                mode = "X"
            else:
                return

            # Get sigma based on resolution category
            sigma_map = {
                "*2.5": 0.8,
                "*5": 2,
                "*10": 3,
                "*15": 4,
                "*25": 5,
                "*50": 8,
                "*75": 9,
                "*100": 10,
            }
            sigma = sigma_map.get(self.category_x, 0.8)

            # Get filtered signal
            from scipy.signal import find_peaks
            import numpy as np
            from sklearn.linear_model import LinearRegression

            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

            # Calculate distances
            tolerance = 0.01
            if mode == "X":
                distances = np.abs(x - (a * y + b))
            elif mode == "Y":
                distances = np.abs(y - (a * x + b))

            mask = distances <= tolerance
            x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]

            if len(x_filtered) == 0:
                self.statusBar().showMessage("No points found for selected level")
                return

            # Extract unique values and max Z
            if mode == "X":
                unique_y = np.unique(y_filtered)
                max_z = np.array(
                    [z_filtered[y_filtered == val].max() for val in unique_y]
                )
                axis_values = unique_y
            elif mode == "Y":
                unique_x = np.unique(x_filtered)
                max_z = np.array(
                    [z_filtered[x_filtered == val].max() for val in unique_x]
                )
                axis_values = unique_x

            # Correct outliers and apply filter
            def correct_outliers(signal, threshold=1.5):
                q1, q3 = np.percentile(signal, [25, 75])
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr

                corrected = signal.copy()
                outliers = (signal < lower) | (signal > upper)
                corrected[outliers] = np.nan

                # Handle all NaN case
                if np.all(np.isnan(corrected)):
                    return signal

                # Interpolate NaN values
                valid = ~np.isnan(corrected)
                indices = np.arange(len(corrected))
                corrected = np.interp(indices, indices[valid], corrected[valid])
                return corrected

            corrected_signal = correct_outliers(max_z)
            filtered_signal = gaussian_filter(corrected_signal, sigma=sigma)

            # Calculate gradients
            gradients = np.gradient(filtered_signal, axis_values)

            # Detect significant gradients (above 85th percentile)
            significant_indices = np.where(
                np.abs(gradients) > np.percentile(np.abs(gradients), 85)
            )[0]

            if len(significant_indices) == 0:
                self.statusBar().showMessage("No significant gradients detected")
                return

            # Find zero-gradient regions
            zero_tolerance = 0.1
            zero_gradient_indices = np.where(np.abs(gradients) < zero_tolerance)[0]

            # Helper function to check for zero gradient between indices
            def has_zero_gradient_between(i1, i2):
                start, end = min(i1, i2), max(i1, i2)
                return np.any(
                    (zero_gradient_indices > start) & (zero_gradient_indices < end)
                )

            # Group significant indices by slopes
            grouped_indices = []
            current_group = [significant_indices[0]]

            for i in range(1, len(significant_indices)):
                prev_idx = significant_indices[i - 1]
                curr_idx = significant_indices[i]

                if has_zero_gradient_between(prev_idx, curr_idx):
                    grouped_indices.append(current_group)
                    current_group = [curr_idx]
                else:
                    current_group.append(curr_idx)

            if current_group:
                grouped_indices.append(current_group)

            # Plot results
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            ax.plot(
                axis_values,
                filtered_signal,
                "b-",
                linewidth=1.5,
                label="Filtered Signal",
            )

            # Calculate slopes for each group
            colors = ["r", "g", "c", "m", "y"]
            slopes_list = []
            self.angles_data = []

            for i, group in enumerate(grouped_indices):
                group_x = axis_values[group]
                group_y = filtered_signal[group]

                if len(group_x) < 3:
                    continue

                # Linear regression for this slope
                regressor = LinearRegression()
                regressor.fit(group_x.reshape(-1, 1), group_y)
                slope = regressor.coef_[0]
                intercept = regressor.intercept_
                slopes_list.append(slope)

                # Plot the slope
                line_x = np.linspace(group_x.min(), group_x.max(), 100)
                line_y = slope * line_x + intercept
                color = colors[i % len(colors)]
                ax.plot(
                    line_x,
                    line_y,
                    linestyle="--",
                    color=color,
                    linewidth=2,
                    label=f"Slope {i + 1}: {slope:.4f}",
                )
                ax.scatter(group_x, group_y, color=color, s=30)

            # Detect minima for global regression line
            inverted_signal = -filtered_signal
            minima, _ = find_peaks(inverted_signal, prominence=0.001, distance=1)

            if len(minima) == 0:
                self.statusBar().showMessage("No minima detected")
                return

            # Use 80% of the lowest minima
            minima_x_all = axis_values[minima]
            minima_z_all = filtered_signal[minima]

            percentile_80 = np.percentile(minima_z_all, 80)
            valid_minima = [
                idx for idx in minima if filtered_signal[idx] <= percentile_80
            ]

            if len(valid_minima) < 2:
                self.statusBar().showMessage("Not enough valid minima for regression")
                return

            valid_minima = np.array(valid_minima)
            minima_x = axis_values[valid_minima]
            minima_z = filtered_signal[valid_minima]

            # Calculate regression line
            coeffs = np.polyfit(minima_x, minima_z, 1)
            regression_line = np.poly1d(coeffs)
            regression_slope = coeffs[0]

            ax.plot(
                axis_values,
                regression_line(axis_values),
                "g--",
                linewidth=2,
                label=f"Base Line: Slope {regression_slope:.4f}",
            )

            # Calculate angles between slopes and regression line
            for i, slope_pente in enumerate(slopes_list, start=1):
                angle_radians = np.arctan(
                    abs(
                        (slope_pente - regression_slope)
                        / (1 + slope_pente * regression_slope)
                    )
                )
                angle_degrees = np.degrees(angle_radians)

                self.angles_data.append(
                    {"level": selected_level, "plot": i, "angle": angle_degrees}
                )

                # Add angle annotation to the plot
                mid_x = np.mean(axis_values)
                mid_y = regression_line(mid_x)
                y_offset = (
                    (i - 1) * 0.05 * (np.max(filtered_signal) - np.min(filtered_signal))
                )

                ax.text(
                    mid_x,
                    mid_y + y_offset,
                    f"Angle {i}: {angle_degrees:.2f}°",
                    ha="center",
                    fontsize=9,
                    color=colors[(i - 1) % len(colors)],
                    bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.2"),
                )

                self.statusBar().showMessage(
                    f"Angle Slope {i} vs. global regression: {angle_degrees:.2f}°"
                )

            # Configure plot
            ax.set_title(
                f"Angle calculation for {selected_level}",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_xlabel("Y (mm)" if mode == "X" else "X (mm)", fontsize=12)
            ax.set_ylabel("Z (mm)", fontsize=12)
            ax.grid(True, linestyle="--", alpha=0.5)

            # Adjust legend for better visibility
            if len(slopes_list) > 4:
                # Create a custom legend with limited entries
                handles, labels = ax.get_legend_handles_labels()
                # Include signal, base line and first three slopes
                ax.legend(handles[:5], labels[:5], loc="best", fontsize="small")
            else:
                ax.legend(loc="best")

            # Add angle statistics if available
            if self.angles_data:
                angles = [
                    data["angle"]
                    for data in self.angles_data
                    if data["level"] == selected_level
                ]
                if angles:
                    stats_text = f"Angle Statistics:\n"
                    stats_text += f"Mean: {np.mean(angles):.2f}°\n"
                    stats_text += f"Min: {np.min(angles):.2f}°\n"
                    stats_text += f"Max: {np.max(angles):.2f}°\n"
                    stats_text += f"Count: {len(angles)}"

                    ax.text(
                        0.02,
                        0.02,
                        stats_text,
                        transform=ax.transAxes,
                        fontsize=9,
                        bbox=dict(
                            facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"
                        ),
                    )

            self.figure.tight_layout()
            self.canvas.draw()

        except Exception as e:
            self.statusBar().showMessage(f"Error calculating angles: {str(e)}")

    def show_all_heights(self):
        """Display all heights in a table with enhanced styling"""
        if not self.all_peak_results:
            self.statusBar().showMessage("No peak heights calculated yet.")
            return

        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("All Peak Heights")
        dialog.setGeometry(300, 200, 600, 400)
        dialog.setStyleSheet(
            """
            QDialog {
                background-color: #f5f5f5;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                alternate-background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
            QHeaderView::section {
                background-color: #4a86e8;
                color: white;
                padding: 5px;
                font-weight: bold;
            }
        """
        )

        layout = QVBoxLayout(dialog)

        # Add header label
        header = QLabel("Peak Heights Summary")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # Create table
        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.setRowCount(len(self.all_peak_results))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Level", "Height (μm)"])

        # Fill table
        for i, result in enumerate(self.all_peak_results):
            table.setItem(i, 0, QTableWidgetItem(result["level"]))
            table.setItem(i, 1, QTableWidgetItem(f"{result['height']:.4f}"))

        # Calculate statistics
        heights = [result["height"] for result in self.all_peak_results]
        stats_layout = QGridLayout()

        stats_layout.addWidget(QLabel("Count:"), 0, 0)
        stats_layout.addWidget(QLabel(f"{len(heights)}"), 0, 1)

        stats_layout.addWidget(QLabel("Mean Height:"), 0, 2)
        stats_layout.addWidget(QLabel(f"{np.mean(heights):.4f} μm"), 0, 3)

        stats_layout.addWidget(QLabel("Min Height:"), 1, 0)
        stats_layout.addWidget(QLabel(f"{np.min(heights):.4f} μm"), 1, 1)

        stats_layout.addWidget(QLabel("Max Height:"), 1, 2)
        stats_layout.addWidget(QLabel(f"{np.max(heights):.4f} μm"), 1, 3)

        stats_layout.addWidget(QLabel("Std. Deviation:"), 2, 0)
        stats_layout.addWidget(QLabel(f"{np.std(heights):.4f} μm"), 2, 1)

        # Create stats group box
        stats_group = QGroupBox("Statistics")
        stats_group.setLayout(stats_layout)

        # Add to layout
        layout.addWidget(table)
        layout.addWidget(stats_group)

        # Add export button
        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(
            lambda: self.export_table_to_csv(table, "peak_heights.csv")
        )

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.close)

        # Button layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(export_btn)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)

        table.resizeColumnsToContents()
        dialog.setLayout(layout)
        dialog.exec_()

    def show_all_distances(self):
        """Display all distances in a table with enhanced styling"""
        if not self.detected_distances:
            self.statusBar().showMessage("No distances calculated yet.")
            return

        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("All Distances Between Plots")
        dialog.setGeometry(300, 200, 800, 400)
        dialog.setStyleSheet(
            """
            QDialog {
                background-color: #f5f5f5;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                alternate-background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
            QHeaderView::section {
                background-color: #4a86e8;
                color: white;
                padding: 5px;
                font-weight: bold;
            }
        """
        )

        layout = QVBoxLayout(dialog)

        # Add header label
        header = QLabel("Plot Distances Summary")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # Create table
        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.setRowCount(len(self.detected_distances))
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Level", "Plots", "Distance (μm)"])

        # Get current level
        current_level = self.level_combo.currentText()

        # Fill table
        for i, distance in enumerate(self.detected_distances):
            peak_pair = distance["peak_pair"]
            distance_value = distance["distance"]

            table.setItem(i, 0, QTableWidgetItem(current_level))
            table.setItem(
                i, 1, QTableWidgetItem(f"{peak_pair[0] + 1} --> {peak_pair[1] + 1}")
            )
            table.setItem(i, 2, QTableWidgetItem(f"{distance_value:.4f}"))

        # Calculate statistics
        distances = [dist["distance"] for dist in self.detected_distances]
        stats_layout = QGridLayout()

        stats_layout.addWidget(QLabel("Count:"), 0, 0)
        stats_layout.addWidget(QLabel(f"{len(distances)}"), 0, 1)

        stats_layout.addWidget(QLabel("Mean Distance:"), 0, 2)
        stats_layout.addWidget(QLabel(f"{np.mean(distances):.4f} μm"), 0, 3)

        stats_layout.addWidget(QLabel("Min Distance:"), 1, 0)
        stats_layout.addWidget(QLabel(f"{np.min(distances):.4f} μm"), 1, 1)

        stats_layout.addWidget(QLabel("Max Distance:"), 1, 2)
        stats_layout.addWidget(QLabel(f"{np.max(distances):.4f} μm"), 1, 3)

        stats_layout.addWidget(QLabel("Std. Deviation:"), 2, 0)
        stats_layout.addWidget(QLabel(f"{np.std(distances):.4f} μm"), 2, 1)

        # Create stats group box
        stats_group = QGroupBox("Statistics")
        stats_group.setLayout(stats_layout)

        # Add to layout
        layout.addWidget(table)
        layout.addWidget(stats_group)

        # Add export button
        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(
            lambda: self.export_table_to_csv(table, "plot_distances.csv")
        )

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.close)

        # Button layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(export_btn)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)

        table.resizeColumnsToContents()
        dialog.setLayout(layout)
        dialog.exec_()

    def show_all_widths(self):
        """Display all widths in a table with enhanced styling"""
        if not self.detected_widths:
            self.statusBar().showMessage("No widths calculated yet.")
            return

        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("All Plot Widths")
        dialog.setGeometry(300, 200, 600, 400)
        dialog.setStyleSheet(
            """
            QDialog {
                background-color: #f5f5f5;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                alternate-background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
            QHeaderView::section {
                background-color: #4a86e8;
                color: white;
                padding: 5px;
                font-weight: bold;
            }
        """
        )

        layout = QVBoxLayout(dialog)

        # Add header label
        header = QLabel("Plot Widths Summary")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # Create table
        table = QTableWidget()
        table.setAlternatingRowColors(True)

        # Filter out zero values
        valid_widths = [
            (i, width) for i, width in enumerate(self.detected_widths) if width > 0
        ]

        table.setRowCount(len(valid_widths))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Period", "Width (μm)"])

        # Fill table
        for row, (i, width) in enumerate(valid_widths):
            table.setItem(row, 0, QTableWidgetItem(f"Period {i+1}"))
            table.setItem(row, 1, QTableWidgetItem(f"{width:.4f}"))

        # Calculate statistics from non-zero widths
        widths = [width for width in self.detected_widths if width > 0]

        if widths:
            stats_layout = QGridLayout()

            stats_layout.addWidget(QLabel("Count:"), 0, 0)
            stats_layout.addWidget(QLabel(f"{len(widths)}"), 0, 1)

            stats_layout.addWidget(QLabel("Mean Width:"), 0, 2)
            stats_layout.addWidget(QLabel(f"{np.mean(widths):.4f} μm"), 0, 3)

            stats_layout.addWidget(QLabel("Min Width:"), 1, 0)
            stats_layout.addWidget(QLabel(f"{np.min(widths):.4f} μm"), 1, 1)

            stats_layout.addWidget(QLabel("Max Width:"), 1, 2)
            stats_layout.addWidget(QLabel(f"{np.max(widths):.4f} μm"), 1, 3)

            stats_layout.addWidget(QLabel("Std. Deviation:"), 2, 0)
            stats_layout.addWidget(QLabel(f"{np.std(widths):.4f} μm"), 2, 1)

            # Create stats group box
            stats_group = QGroupBox("Statistics")
            stats_group.setLayout(stats_layout)

            # Add to layout
            layout.addWidget(table)
            layout.addWidget(stats_group)
        else:
            # No valid widths case
            layout.addWidget(table)
            layout.addWidget(QLabel("No valid width measurements available."))

        # Add export button
        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(
            lambda: self.export_table_to_csv(table, "plot_widths.csv")
        )

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.close)

        # Button layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(export_btn)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)

        table.resizeColumnsToContents()
        dialog.setLayout(layout)
        dialog.exec_()

    def show_angles(self):
        """Display all angles in a table with enhanced styling"""
        if not self.angles_data:
            self.statusBar().showMessage("No angles calculated yet.")
            return

        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Angles between Slopes and Regression Line")
        dialog.setGeometry(300, 200, 600, 400)
        dialog.setStyleSheet(
            """
            QDialog {
                background-color: #f5f5f5;
            }
            QTableWidget {
                gridline-color: #d0d0d0;
                alternate-background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                padding: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
            QHeaderView::section {
                background-color: #4a86e8;
                color: white;
                padding: 5px;
                font-weight: bold;
            }
        """
        )

        layout = QVBoxLayout(dialog)

        # Add header label
        header = QLabel("Slope Angles Summary")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # Create table
        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.setRowCount(len(self.angles_data))
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Level", "Plot", "Angle (°)"])

        # Fill table
        for i, angle_data in enumerate(self.angles_data):
            table.setItem(i, 0, QTableWidgetItem(angle_data["level"]))
            table.setItem(i, 1, QTableWidgetItem(str(angle_data["plot"])))
            table.setItem(i, 2, QTableWidgetItem(f"{angle_data['angle']:.2f}"))

        # Calculate statistics
        angles = [data["angle"] for data in self.angles_data]
        stats_layout = QGridLayout()

        stats_layout.addWidget(QLabel("Count:"), 0, 0)
        stats_layout.addWidget(QLabel(f"{len(angles)}"), 0, 1)

        stats_layout.addWidget(QLabel("Mean Angle:"), 0, 2)
        stats_layout.addWidget(QLabel(f"{np.mean(angles):.2f}°"), 0, 3)

        stats_layout.addWidget(QLabel("Min Angle:"), 1, 0)
        stats_layout.addWidget(QLabel(f"{np.min(angles):.2f}°"), 1, 1)

        stats_layout.addWidget(QLabel("Max Angle:"), 1, 2)
        stats_layout.addWidget(QLabel(f"{np.max(angles):.2f}°"), 1, 3)

        stats_layout.addWidget(QLabel("Std. Deviation:"), 2, 0)
        stats_layout.addWidget(QLabel(f"{np.std(angles):.2f}°"), 2, 1)

        # Create stats group box
        stats_group = QGroupBox("Statistics")
        stats_group.setLayout(stats_layout)

        # Add to layout
        layout.addWidget(table)
        layout.addWidget(stats_group)

        # Add export button
        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(
            lambda: self.export_table_to_csv(table, "slope_angles.csv")
        )

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dialog.close)

        # Button layout
        button_layout = QHBoxLayout()
        button_layout.addWidget(export_btn)
        button_layout.addWidget(close_btn)
        layout.addLayout(button_layout)

        table.resizeColumnsToContents()
        dialog.setLayout(layout)
        dialog.exec_()

    def export_table_to_csv(self, table, default_filename):
        """Export table data to CSV file"""
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save Data", default_filename, "CSV Files (*.csv)"
        )

        if file_name:
            try:
                with open(file_name, "w") as f:
                    # Write header
                    headers = []
                    for col in range(table.columnCount()):
                        headers.append(table.horizontalHeaderItem(col).text())

                    f.write(",".join(headers) + "\n")

                    # Write data
                    for row in range(table.rowCount()):
                        row_data = []
                        for col in range(table.columnCount()):
                            item = table.item(row, col)
                            if item:
                                # Replace commas with semicolons to avoid CSV issues
                                row_data.append(item.text().replace(",", ";"))
                            else:
                                row_data.append("")

                        f.write(",".join(row_data) + "\n")

                self.statusBar().showMessage(f"Data exported to {file_name}")
            except Exception as e:
                QMessageBox.critical(
                    self, "Export Error", f"Error exporting data: {str(e)}"
                )

    def plot_measurements(self):
        """Plot measurement curves by X and Y with enhanced visualization"""
        # Create progress indicator
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Generating Measurement Curves: %p%")
        QApplication.processEvents()

        try:
            # Organize data by X and Y levels
            x_heights = {}
            y_heights = {}

            self.progress_bar.setValue(10)

            # Extract heights for all calculated peaks
            for result in self.all_peak_results:
                level = result["level"]
                height = result["height"]

                if "Line in X" in level:
                    if level not in x_heights:
                        x_heights[level] = []
                    x_heights[level].append(height)
                elif "Line in Y" in level:
                    if level not in y_heights:
                        y_heights[level] = []
                    y_heights[level].append(height)

            self.progress_bar.setValue(30)

            # Calculate averages for X and Y
            x_levels = sorted(x_heights.keys())
            y_levels = sorted(y_heights.keys())

            x_averages = [np.mean(x_heights[level]) for level in x_levels]
            y_averages = [np.mean(y_heights[level]) for level in y_levels]

            # Calculate standard deviations
            x_std_devs = [np.std(x_heights[level]) for level in x_levels]
            y_std_devs = [np.std(y_heights[level]) for level in y_levels]

            self.progress_bar.setValue(50)

            # Plot results
            self.figure.clear()

            if x_levels and y_levels:
                # Create a 2x1 grid of subplots for both X and Y levels
                gs = self.figure.add_gridspec(2, 1)

                # X levels subplot
                ax1 = self.figure.add_subplot(gs[0, 0])
                ax1.errorbar(
                    x_levels,
                    x_averages,
                    yerr=x_std_devs,
                    fmt="bo-",
                    linewidth=2,
                    elinewidth=1,
                    capsize=5,
                    label="X Levels",
                )
                ax1.set_title(
                    "Average Peak Heights for X Levels", fontsize=14, fontweight="bold"
                )
                ax1.set_ylabel("Average Height (μm)", fontsize=12)
                # Hide x labels for top plot
                ax1.set_xticklabels([])
                ax1.grid(True, linestyle="--", alpha=0.5)
                ax1.legend()

                # Y levels subplot
                ax2 = self.figure.add_subplot(gs[1, 0])
                ax2.errorbar(
                    y_levels,
                    y_averages,
                    yerr=y_std_devs,
                    fmt="ro-",
                    linewidth=2,
                    elinewidth=1,
                    capsize=5,
                    label="Y Levels",
                )
                ax2.set_title(
                    "Average Peak Heights for Y Levels", fontsize=14, fontweight="bold"
                )
                ax2.set_xlabel("Level", fontsize=12)
                ax2.set_ylabel("Average Height (μm)", fontsize=12)
                ax2.grid(True, linestyle="--", alpha=0.5)
                ax2.legend()

            elif x_levels:
                # Only X levels available
                ax = self.figure.add_subplot(111)
                ax.errorbar(
                    x_levels,
                    x_averages,
                    yerr=x_std_devs,
                    fmt="bo-",
                    linewidth=2,
                    elinewidth=1,
                    capsize=5,
                    label="X Levels",
                )
                ax.set_title(
                    "Average Peak Heights for X Levels", fontsize=14, fontweight="bold"
                )
                ax.set_xlabel("Level", fontsize=12)
                ax.set_ylabel("Average Height (μm)", fontsize=12)
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()

            elif y_levels:
                # Only Y levels available
                ax = self.figure.add_subplot(111)
                ax.errorbar(
                    y_levels,
                    y_averages,
                    yerr=y_std_devs,
                    fmt="ro-",
                    linewidth=2,
                    elinewidth=1,
                    capsize=5,
                    label="Y Levels",
                )
                ax.set_title(
                    "Average Peak Heights for Y Levels", fontsize=14, fontweight="bold"
                )
                ax.set_xlabel("Level", fontsize=12)
                ax.set_ylabel("Average Height (μm)", fontsize=12)
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
            else:
                # No data available
                ax = self.figure.add_subplot(111)
                ax.text(
                    0.5,
                    0.5,
                    "No measurement data available.\nCalculate heights first.",
                    ha="center",
                    va="center",
                    fontsize=14,
                    transform=ax.transAxes,
                )

            self.progress_bar.setValue(80)

            # Add statistics if data is available
            if x_levels or y_levels:
                all_heights = []
                if x_levels:
                    all_heights.extend(
                        [
                            height
                            for level_heights in x_heights.values()
                            for height in level_heights
                        ]
                    )
                if y_levels:
                    all_heights.extend(
                        [
                            height
                            for level_heights in y_heights.values()
                            for height in level_heights
                        ]
                    )

                stats_text = f"Overall Statistics:\n"
                stats_text += f"Total Measurements: {len(all_heights)}\n"
                stats_text += f"Overall Mean: {np.mean(all_heights):.2f} μm\n"
                stats_text += f"Overall Std Dev: {np.std(all_heights):.2f} μm"

                # Add text box in a free area
                if x_levels and y_levels:
                    ax1.text(
                        0.02,
                        0.02,
                        stats_text,
                        transform=ax1.transAxes,
                        fontsize=9,
                        bbox=dict(
                            facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"
                        ),
                    )
                elif x_levels:
                    ax.text(
                        0.02,
                        0.02,
                        stats_text,
                        transform=ax.transAxes,
                        fontsize=9,
                        bbox=dict(
                            facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"
                        ),
                    )
                elif y_levels:
                    ax.text(
                        0.02,
                        0.02,
                        stats_text,
                        transform=ax.transAxes,
                        fontsize=9,
                        bbox=dict(
                            facecolor="white", alpha=0.7, boxstyle="round,pad=0.5"
                        ),
                    )

            self.figure.tight_layout()
            self.canvas.draw()
            self.progress_bar.setValue(100)
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

            if x_levels or y_levels:
                self.statusBar().showMessage(
                    f"Plotted measurement curves: {len(x_levels)} X levels, {len(y_levels)} Y levels"
                )
            else:
                self.statusBar().showMessage("No measurement data available")

        except Exception as e:
            self.statusBar().showMessage(f"Error plotting measurements: {str(e)}")
            if "progress" in locals():
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

    def detect_3d_peaks(self):
        """Detect peaks in 3D with enhanced visualization"""
        if self.stl_mesh is None:
            self.statusBar().showMessage(
                "No STL mesh loaded. Please import an STL file first."
            )
            return

        try:
            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Detecting 3D Peaks: %p%")
            QApplication.processEvents() 

            # Extract vertices
            vertices = self.stl_mesh.points.reshape(-1, 3)
            z = vertices[:, 2]

            self.progress_bar.setValue(10)

            # Determine the base height (5th percentile of Z)
            base_height = np.percentile(z, 5)

            # Create a 2D grid for analysis
            x, y = vertices[:, 0], vertices[:, 1]
            grid_size = 200
            xi = np.linspace(x.min(), x.max(), grid_size)
            yi = np.linspace(y.min(), y.max(), grid_size)
            xi_grid, yi_grid = np.meshgrid(xi, yi)

            self.progress_bar.setValue(20)

            # Interpolate heights
            zi_grid = griddata((x, y), z, (xi_grid, yi_grid), method="linear")

            self.progress_bar.setValue(40)

            # Apply Gaussian filter for smoothing
            zi_filtered = gaussian_filter(zi_grid, sigma=1.0)

            self.progress_bar.setValue(50)

            # Find local maxima (peaks)
            max_filter = zi_filtered.copy()
            for i in range(1, grid_size - 1):
                for j in range(1, grid_size - 1):
                    neighbors = [
                        zi_filtered[i - 1, j - 1],
                        zi_filtered[i - 1, j],
                        zi_filtered[i - 1, j + 1],
                        zi_filtered[i, j - 1],
                        zi_filtered[i, j + 1],
                        zi_filtered[i + 1, j - 1],
                        zi_filtered[i + 1, j],
                        zi_filtered[i + 1, j + 1],
                    ]
                    if zi_filtered[i, j] <= max(neighbors):
                        max_filter[i, j] = 0

            self.progress_bar.setValue(70)

            # Extract peak information
            peaks = []
            for i in range(1, grid_size - 1):
                for j in range(1, grid_size - 1):
                    if max_filter[i, j] > 0:
                        # Calculate physical coordinates
                        x_pos = xi[j]
                        y_pos = yi[i]
                        z_pos = zi_filtered[i, j]

                        # Calculate top length (estimate)
                        top_length = 0.05  # Default estimate

                        # Store peak data
                        peaks.append(
                            {
                                "position": (x_pos, y_pos),
                                "height": z_pos - base_height,
                                "top_length": top_length,
                            }
                        )

            self.progress_bar.setValue(80)

            # Store peaks
            self.peaks = peaks

            # Update 3D view to show peaks
            self.plotter.clear()
            mesh_pv = pv.read(self.stl_mesh.filename)
            self.plotter.add_mesh(mesh_pv, color="lightgray", opacity=0.7)

            # Add peak points
            import pyvista as pv

            peak_points = np.array(
                [
                    [p["position"][0], p["position"][1], p["height"] + base_height]
                    for p in peaks
                ]
            )
            if len(peak_points) > 0:
                peaks_pv = pv.PolyData(peak_points)
                self.plotter.add_mesh(
                    peaks_pv, color="red", point_size=10, render_points_as_spheres=True
                )

                # Add labels for peaks
                for i, peak in enumerate(peaks):
                    pos = peak["position"]
                    height = peak["height"]
                    self.plotter.add_point_labels(
                        [[pos[0], pos[1], height + base_height]],
                        [f"P{i+1}: {height*1000:.1f}μm"],
                        text_color="black",
                        font_size=10,
                        shape_opacity=0.7,
                    )

            self.plotter.reset_camera()
            self.plotter.add_axes()

            self.progress_bar.setValue(90)

            # Show analysis dialog
            dialog = PeakAnalysisDialog(self)
            dialog.update_analysis(self)
            self.progress_bar.setValue(100)
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))
            dialog.exec_()

            self.statusBar().showMessage(f"Detected {len(peaks)} 3D peaks")

        except Exception as e:
            self.statusBar().showMessage(f"Error detecting 3D peaks: {str(e)}")
            if "progress" in locals():
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

    def detect_cavities(self):
        """Detect cavities with enhanced user interaction and visualization"""
        if self.stl_mesh is None:
            self.statusBar().showMessage(
                "No STL mesh loaded. Please import an STL file first."
            )
            return

        try:
            # Get settings from a dialog
            dialog = QDialog(self)
            dialog.setWindowTitle("Cavity Detection Settings")
            dialog.setGeometry(300, 300, 400, 200)
            dialog.setStyleSheet(
                """
                QDialog {
                    background-color: #f5f5f5;
                }
                QPushButton {
                    background-color: #4a86e8;
                    color: white;
                    border-radius: 4px;
                    padding: 6px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #3a76d8;
                }
                QLabel {
                    font-weight: bold;
                }
                QComboBox {
                    border: 1px solid #6c6c6c;
                    border-radius: 3px;
                    padding: 1px 18px 1px 3px;
                }
            """
            )

            layout = QVBoxLayout()

            # Add header label
            header = QLabel("Cavity Detection Parameters")
            header.setStyleSheet("font-size: 14px; font-weight: bold;")
            header.setAlignment(Qt.AlignCenter)
            layout.addWidget(header)

            grid_layout = QGridLayout()

            grid_layout.addWidget(QLabel("Grid Resolution:"), 0, 0)
            grid_resolution = QComboBox()
            grid_resolution.addItems(["100", "200", "300", "400", "500"])
            grid_resolution.setCurrentText("300")
            grid_layout.addWidget(grid_resolution, 0, 1)

            grid_layout.addWidget(QLabel("Smoothing (Sigma):"), 1, 0)
            sigma = QComboBox()
            sigma.addItems(["0.1", "0.3", "0.5", "1.0", "2.0"])
            sigma.setCurrentText("0.5")
            grid_layout.addWidget(sigma, 1, 1)

            grid_layout.addWidget(QLabel("Min Area (pixels):"), 2, 0)
            min_area = QComboBox()
            min_area.addItems(["5", "10", "20", "30", "50"])
            min_area.setCurrentText("10")
            grid_layout.addWidget(min_area, 2, 1)

            layout.addLayout(grid_layout)

            button_layout = QHBoxLayout()
            cancel_btn = QPushButton("Cancel")
            ok_btn = QPushButton("OK")

            button_layout.addWidget(cancel_btn)
            button_layout.addWidget(ok_btn)
            layout.addLayout(button_layout)

            dialog.setLayout(layout)

            # Connect buttons
            cancel_btn.clicked.connect(dialog.reject)
            ok_btn.clicked.connect(dialog.accept)

            # Show dialog and get settings
            if dialog.exec_() != QDialog.Accepted:
                return

            grid_res = int(grid_resolution.currentText())
            sigma_val = float(sigma.currentText())
            min_area_val = int(min_area.currentText())

            # Create progress indicator
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Detecting Cavities: %p%")
            QApplication.processEvents()

            # Extract vertices
            vertices = self.stl_mesh.points.reshape(-1, 3)
            x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]

            self.progress_bar.setValue(10)

            # Create 2D grid
            xi = np.linspace(x.min(), x.max(), grid_res)
            yi = np.linspace(y.min(), y.max(), grid_res)
            xi_grid, yi_grid = np.meshgrid(xi, yi)

            self.progress_bar.setValue(20)

            # Interpolate heights to create a 2D height map
            zi_grid = griddata((x, y), z, (xi_grid, yi_grid), method="linear")

            self.progress_bar.setValue(30)

            # Apply Gaussian filter to smooth the height map
            zi_filtered = gaussian_filter(zi_grid, sigma=sigma_val)

            self.progress_bar.setValue(40)

            # Auto-detect threshold using Otsu's method
            from skimage.filters import threshold_otsu

            # Normalize grid for Otsu (mapping to 0-255)
            zi_norm = (
                (zi_filtered - np.min(zi_filtered))
                / (np.max(zi_filtered) - np.min(zi_filtered))
                * 255
            ).astype(np.uint8)

            self.progress_bar.setValue(50)

            # Apply Otsu threshold
            otsu_threshold = threshold_otsu(zi_norm)
            binary = zi_norm < otsu_threshold

            # Convert back to original scale
            min_z, max_z = np.min(zi_filtered), np.max(zi_filtered)
            depth_threshold = min_z + (otsu_threshold / 255.0) * (max_z - min_z)

            # Create binary mask for cavities (regions below threshold)
            cavity_mask = zi_filtered < depth_threshold

            self.progress_bar.setValue(60)

            # Label connected components
            from scipy.ndimage import label

            labeled_array, num_features = label(cavity_mask)
            self.statusBar().showMessage(
                f"{num_features} initial cavity regions detected"
            )

            self.progress_bar.setValue(70)

            # Process each labeled region
            self.cavities = []

            # Physical dimensions of grid cells
            x_step = (x.max() - x.min()) / (grid_res - 1)
            y_step = (y.max() - y.min()) / (grid_res - 1)
            cell_area = x_step * y_step

            for i in range(1, num_features + 1):
                # Get grid coordinates for this cavity
                cavity_grid_coords = np.argwhere(labeled_array == i)

                # Skip if too small
                if len(cavity_grid_coords) < min_area_val:
                    continue

                # Convert grid coordinates to physical coordinates
                cavity_phys_coords = np.zeros((len(cavity_grid_coords), 3))
                cavity_phys_coords[:, 0] = (
                    x.min() + cavity_grid_coords[:, 1] * x_step
                )  # x coordinate
                cavity_phys_coords[:, 1] = (
                    y.min() + cavity_grid_coords[:, 0] * y_step
                )  # y coordinate

                # Extract depth values for these coordinates
                for j, (row, col) in enumerate(cavity_grid_coords):
                    cavity_phys_coords[j, 2] = zi_filtered[row, col]

                # Calculate cavity metrics
                area_pixels = len(cavity_grid_coords)
                physical_area = area_pixels * cell_area
                avg_depth = np.mean(cavity_phys_coords[:, 2])
                max_depth = np.min(
                    cavity_phys_coords[:, 2]
                )  # Min z value is deepest point

                # Calculate bounding box
                min_x, min_y = np.min(cavity_phys_coords[:, 0]), np.min(
                    cavity_phys_coords[:, 1]
                )
                max_x, max_y = np.max(cavity_phys_coords[:, 0]), np.max(
                    cavity_phys_coords[:, 1]
                )
                width = max_x - min_x
                height = max_y - min_y

                # Calculate volume approximation (area * average depth difference from threshold)
                volume = physical_area * (depth_threshold - avg_depth)

                # Store cavity info
                self.cavities.append(
                    {
                        "id": i,
                        "area_pixels": area_pixels,
                        "physical_area": physical_area,
                        "average_depth": avg_depth,
                        "max_depth": max_depth,
                        "width": width,
                        "height": height,
                        "volume": volume,
                        "center_x": (min_x + max_x) / 2,
                        "center_y": (min_y + max_y) / 2,
                        "points": cavity_phys_coords,
                    }
                )

            self.progress_bar.setValue(80)

            self.statusBar().showMessage(f"Detected {len(self.cavities)} cavities")

            # Update 3D visualization
            self.plotter.clear()
            mesh_pv = pv.read(self.stl_mesh.filename)
            self.plotter.add_mesh(mesh_pv, color="lightgray", opacity=0.6)

            # Add cavity points with different colors
            import pyvista as pv

            colors = ["red", "blue", "green", "yellow", "magenta", "cyan", "orange"]

            self.progress_bar.setValue(90)

            for i, cavity in enumerate(self.cavities):
                color = colors[i % len(colors)]
                cavity_points = cavity["points"]

                if len(cavity_points) > 0:
                    points = pv.PolyData(cavity_points)
                    self.plotter.add_mesh(
                        points,
                        color=color,
                        point_size=6,
                        render_points_as_spheres=True,
                        label=f"Cavity {cavity['id']}",
                    )

                    # Add text label at cavity center
                    center = [
                        cavity["center_x"],
                        cavity["center_y"],
                        cavity["average_depth"],
                    ]
                    self.plotter.add_point_labels(
                        [center],
                        [f"#{cavity['id']}"],
                        point_size=0,
                        font_size=12,
                        text_color=color,
                    )

            self.plotter.add_legend()
            self.plotter.add_axes()
            self.plotter.reset_camera()

            self.progress_bar.setValue(100)
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            # Reset progress bar format after a short delay
            QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
            QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

            # Show analysis dialog automatically
            self.show_3d_analysis()

        except Exception as e:
            self.statusBar().showMessage(f"Error detecting cavities: {str(e)}")
            if "progress" in locals():
                self.progress_bar.setValue(100)
                QApplication.processEvents()
                # Reset progress bar format after a short delay
                QTimer.singleShot(1000, lambda: self.progress_bar.setFormat("%p%"))
                QTimer.singleShot(1500, lambda: self.progress_bar.setValue(0))

    def show_3d_analysis(self):
        """Show 3D analysis results in an enhanced interactive dialog"""
        if not self.cavities and not self.peaks:
            self.statusBar().showMessage(
                "No 3D analysis results available. Run detection first."
            )
            return

        try:
            # Create dialog
            dialog = QDialog(self)
            dialog.setWindowTitle("3D Analysis Results")
            dialog.setGeometry(200, 200, 900, 600)
            dialog.setStyleSheet(
                """
                QDialog {
                    background-color: #f5f5f5;
                }
                QTableWidget {
                    gridline-color: #d0d0d0;
                    alternate-background-color: #f0f0f0;
                }
                QPushButton {
                    background-color: #4a86e8;
                    color: white;
                    border-radius: 4px;
                    padding: 6px;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #3a76d8;
                }
                QHeaderView::section {
                    background-color: #4a86e8;
                    color: white;
                    padding: 5px;
                    font-weight: bold;
                }
                QTabWidget::pane {
                    border: 1px solid #d0d0d0;
                    background-color: white;
                }
                QTabBar::tab {
                    background-color: #e0e0e0;
                    border: 1px solid #c0c0c0;
                    border-bottom-color: #d0d0d0;
                    min-width: 100px;
                    padding: 8px;
                }
                QTabBar::tab:selected {
                    background-color: white;
                    border-bottom-color: white;
                }
            """
            )

            layout = QVBoxLayout(dialog)

            # Add header label
            header = QLabel("3D Analysis Results")
            header.setStyleSheet("font-size: 16px; font-weight: bold;")
            header.setAlignment(Qt.AlignCenter)
            layout.addWidget(header)

            # Create tabs for different analysis types
            from PyQt5.QtWidgets import QTabWidget

            tab_widget = QTabWidget()

            # Create cavity analysis tab if available
            if self.cavities:
                cavity_widget = QWidget()
                cavity_layout = QVBoxLayout(cavity_widget)

                # Create table for cavity analysis
                cavity_table = QTableWidget()
                cavity_table.setAlternatingRowColors(True)
                cavity_table.setRowCount(len(self.cavities))
                cavity_table.setColumnCount(8)
                cavity_table.setHorizontalHeaderLabels(
                    [
                        "ID",
                        "Area (px)",
                        "Area (mm²)",
                        "Avg Depth (mm)",
                        "Max Depth (mm)",
                        "Width (mm)",
                        "Height (mm)",
                        "Volume (mm³)",
                    ]
                )

                for i, cavity in enumerate(self.cavities):
                    cavity_table.setItem(i, 0, QTableWidgetItem(str(cavity["id"])))
                    cavity_table.setItem(
                        i, 1, QTableWidgetItem(str(cavity["area_pixels"]))
                    )
                    cavity_table.setItem(
                        i, 2, QTableWidgetItem(f"{cavity['physical_area']:.4f}")
                    )
                    cavity_table.setItem(
                        i, 3, QTableWidgetItem(f"{cavity['average_depth']:.4f}")
                    )
                    cavity_table.setItem(
                        i, 4, QTableWidgetItem(f"{cavity['max_depth']:.4f}")
                    )
                    cavity_table.setItem(
                        i, 5, QTableWidgetItem(f"{cavity['width']:.4f}")
                    )
                    cavity_table.setItem(
                        i, 6, QTableWidgetItem(f"{cavity['height']:.4f}")
                    )
                    cavity_table.setItem(
                        i, 7, QTableWidgetItem(f"{cavity['volume']:.4f}")
                    )

                cavity_table.resizeColumnsToContents()
                cavity_layout.addWidget(cavity_table)

                # Add cavity statistics
                if self.cavities:
                    stats_group = QGroupBox("Cavity Statistics")
                    stats_layout = QGridLayout()

                    volumes = [c["volume"] for c in self.cavities]
                    areas = [c["physical_area"] for c in self.cavities]
                    depths = [c["max_depth"] for c in self.cavities]

                    stats_layout.addWidget(QLabel("Total Cavities:"), 0, 0)
                    stats_layout.addWidget(QLabel(f"{len(self.cavities)}"), 0, 1)

                    stats_layout.addWidget(QLabel("Total Volume:"), 0, 2)
                    stats_layout.addWidget(QLabel(f"{sum(volumes):.4f} mm³"), 0, 3)

                    stats_layout.addWidget(QLabel("Total Area:"), 1, 0)
                    stats_layout.addWidget(QLabel(f"{sum(areas):.4f} mm²"), 1, 1)

                    stats_layout.addWidget(QLabel("Avg Max Depth:"), 1, 2)
                    stats_layout.addWidget(QLabel(f"{np.mean(depths):.4f} mm"), 1, 3)

                    stats_group.setLayout(stats_layout)
                    cavity_layout.addWidget(stats_group)

                # Add export button for cavity data
                export_btn = QPushButton("Export Cavity Data")
                export_btn.clicked.connect(
                    lambda: self.export_table_to_csv(
                        cavity_table, "cavity_analysis.csv"
                    )
                )
                cavity_layout.addWidget(export_btn)

                # Add cavity tab
                tab_widget.addTab(cavity_widget, "Cavity Analysis")

            # Create peak analysis tab if available
            if self.peaks:
                peak_widget = QWidget()
                peak_layout = QVBoxLayout(peak_widget)

                # Create table for peak analysis
                peak_table = QTableWidget()
                peak_table.setAlternatingRowColors(True)
                peak_table.setRowCount(len(self.peaks))
                peak_table.setColumnCount(4)
                peak_table.setHorizontalHeaderLabels(
                    ["ID", "Position (X, Y)", "Height (μm)", "Top Length (μm)"]
                )

                for i, peak in enumerate(self.peaks):
                    position = peak["position"]
                    peak_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
                    peak_table.setItem(
                        i,
                        1,
                        QTableWidgetItem(f"({position[0]:.2f}, {position[1]:.2f})"),
                    )
                    peak_table.setItem(
                        i, 2, QTableWidgetItem(f"{peak['height']*1000:.2f}")
                    )
                    peak_table.setItem(
                        i, 3, QTableWidgetItem(f"{peak['top_length']*1000:.2f}")
                    )

                peak_table.resizeColumnsToContents()
                peak_layout.addWidget(peak_table)

                # Add peak statistics
                if self.peaks:
                    stats_group = QGroupBox("Peak Statistics")
                    stats_layout = QGridLayout()

                    heights = [p["height"] * 1000 for p in self.peaks]  # Convert to μm

                    stats_layout.addWidget(QLabel("Total Peaks:"), 0, 0)
                    stats_layout.addWidget(QLabel(f"{len(self.peaks)}"), 0, 1)

                    stats_layout.addWidget(QLabel("Mean Height:"), 0, 2)
                    stats_layout.addWidget(QLabel(f"{np.mean(heights):.2f} μm"), 0, 3)

                    stats_layout.addWidget(QLabel("Min Height:"), 1, 0)
                    stats_layout.addWidget(QLabel(f"{np.min(heights):.2f} μm"), 1, 1)

                    stats_layout.addWidget(QLabel("Max Height:"), 1, 2)
                    stats_layout.addWidget(QLabel(f"{np.max(heights):.2f} μm"), 1, 3)

                    stats_layout.addWidget(QLabel("Std Deviation:"), 2, 0)
                    stats_layout.addWidget(QLabel(f"{np.std(heights):.2f} μm"), 2, 1)

                    stats_group.setLayout(stats_layout)
                    peak_layout.addWidget(stats_group)

                # Add export button for peak data
                export_btn = QPushButton("Export Peak Data")
                export_btn.clicked.connect(
                    lambda: self.export_table_to_csv(peak_table, "peak_analysis.csv")
                )
                peak_layout.addWidget(export_btn)

                # Add peak tab
                tab_widget.addTab(peak_widget, "Peak Analysis")

            # Add tabs to layout
            layout.addWidget(tab_widget)

            # Overall export button
            if self.cavities and self.peaks:
                export_all_btn = QPushButton("Export All Data")
                export_all_btn.clicked.connect(lambda: self.export_all_3d_analysis())
                layout.addWidget(export_all_btn)

            # Close button
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(dialog.close)
            layout.addWidget(close_btn)

            dialog.setLayout(layout)
            dialog.exec_()

        except Exception as e:
            self.statusBar().showMessage(f"Error showing 3D analysis: {str(e)}")

    def export_all_3d_analysis(self):
        """Export all 3D analysis data to CSV files"""
        try:
            directory = QFileDialog.getExistingDirectory(
                self, "Select Directory for Export", ""
            )

            if directory:
                # Export cavities if available
                if self.cavities:
                    cavity_path = os.path.join(directory, "cavity_analysis.csv")
                    with open(cavity_path, "w") as f:
                        f.write(
                            "ID,Area_Pixels,Area_mm2,Avg_Depth_mm,Max_Depth_mm,Width_mm,Height_mm,Volume_mm3\n"
                        )
                        for cavity in self.cavities:
                            f.write(
                                f"{cavity['id']},{cavity['area_pixels']},{cavity['physical_area']:.4f},"
                                f"{cavity['average_depth']:.4f},{cavity['max_depth']:.4f},{cavity['width']:.4f},"
                                f"{cavity['height']:.4f},{cavity['volume']:.4f}\n"
                            )

                # Export peaks if available
                if self.peaks:
                    peaks_path = os.path.join(directory, "peak_analysis.csv")
                    with open(peaks_path, "w") as f:
                        f.write("ID,Position_X,Position_Y,Height_um,Top_Length_um\n")
                        for i, peak in enumerate(self.peaks):
                            pos = peak["position"]
                            f.write(
                                f"{i+1},{pos[0]:.4f},{pos[1]:.4f},{peak['height']*1000:.4f},"
                                f"{peak['top_length']*1000:.4f}\n"
                            )

                self.statusBar().showMessage(
                    f"3D analysis data exported to {directory}"
                )
        except Exception as e:
            QMessageBox.critical(
                self, "Export Error", f"Error exporting data: {str(e)}"
            )

    def detect_peaks_and_base(self):
        """Get peak detection data for PeakAnalysisDialog"""
        # This method is called by the PeakAnalysisDialog class

        if not self.peaks:
            self.detect_3d_peaks()

        return {
            "peaks": self.peaks,
            "base_height": (
                np.percentile(self.points[:, 2], 5) if self.points is not None else 0
            ),
        }


# Main application entry point
if __name__ == "__main__":
    import os

    app = QApplication(sys.argv)

    # Set application style sheet
    app.setStyleSheet(
        """
        QMainWindow, QDialog, QWidget {
            font-family: Arial, Helvetica, sans-serif;
        }
        QToolTip {
            border: 1px solid #76797C;
            background-color: #5A7566;
            color: white;
            padding: 5px;
        }
    """
    )

    # Create and show the main window
    window = UnifiedInterface()
    window.show()

    # Application icon
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        icon_path = os.path.join(script_dir, "icon.png")
        if os.path.exists(icon_path):
            from PyQt5.QtGui import QIcon

            app_icon = QIcon(icon_path)
            window.setWindowIcon(app_icon)
    except:
        pass
    sys.exit(app.exec_())