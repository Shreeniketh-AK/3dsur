import sys
import numpy as np
import cv2
from stl import mesh
import re 
from scipy.ndimage import gaussian_filter
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import label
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
from PyQt5.QtGui import QColor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import pyvista as pv
from pyvistaqt import QtInteractor
import math
from scipy.signal import find_peaks
from scipy.fft import fft, fftfreq
from scipy.interpolate import griddata
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor, LinearRegression
try:
    import trimesh
    from skimage import feature
    from scipy import ndimage
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False
    print("Attention : Trimesh n'est pas disponible. Certaines fonctionnalités de correction d'inclinaison peuvent être limitées.")
from matplotlib.lines import Line2D

class InteractiveGridPlot:
        
    def __init__(self, main_window):
        self.main_window = main_window
        self.hover_annotation = None
        self.line_objects = {} 
        
    def setup_interactive_plot(self, ax, detected_levels, centers_x, centers_y):
        
        self.ax = ax
        self.line_objects.clear()

        x, y, z = self.main_window._get_stl_points()
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        
        # Niveaux Y
        for i, (a, b) in enumerate(detected_levels["y_levels"]):
            line = ax.axhline(y=b, color='blue', linewidth=2.5, picker=True, pickradius=5, zorder=1)
            line_info = {
                'type': 'y_level',
                'index': i,
                'level_text': f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}",
                'a': a,
                'b': b,
                'color': 'blue'
            }
            self.line_objects[line] = line_info
            
        # Niveaux X
        for i, (a, b) in enumerate(detected_levels["x_levels"]):
            line = ax.axvline(x=b, color='green', linewidth=2.5, picker=True, pickradius=5, zorder=1)
            line_info = {
                'type': 'x_level',
                'index': i,
                'level_text': f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}",
                'a': a,
                'b': b,
                'color': 'green'
            }
            self.line_objects[line] = line_info

        # Lignes médianes uniquement si les cavités sont présentes
        if hasattr(self.main_window, 'has_cavities') and self.main_window.has_cavities:
            # Lignes médianes Y
            for i, (a, b) in enumerate(detected_levels["median_y_levels"]):
                line = ax.axhline(y=b, color='violet', linewidth=3, alpha=0.8, picker=True, pickradius=5, zorder=1)
                line_info = {
                    'type': 'median_y',
                    'index': i,
                    'level_text': f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}",
                    'a': a,
                    'b': b,
                    'color': 'violet'
                }
                self.line_objects[line] = line_info

            # Lignes médianes X
            for i, (a, b) in enumerate(detected_levels["median_x_levels"]):
                line = ax.axvline(x=b, color='orange', linewidth=3, alpha=0.8, picker=True, pickradius=5, zorder=1)
                line_info = {
                    'type': 'median_x',
                    'index': i,
                    'level_text': f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}",
                    'a': a,
                    'b': b,
                    'color': 'orange'
                }
                self.line_objects[line] = line_info

        ax.scatter(
            centers_x, 
            centers_y, 
            color="red", 
            s=60, 
            edgecolors='white',
            linewidths=1.5,
            label="Barycentres de plots",
            zorder=5
        )

        self.main_window.canvas.mpl_connect('motion_notify_event', self.on_hover)
        self.main_window.canvas.mpl_connect('button_press_event', self.on_click)
        
    def on_hover(self, event):
        if event.inaxes != self.ax:
            if self.hover_annotation:
                self.hover_annotation.remove()
                self.hover_annotation = None
                self.main_window.canvas.draw_idle()
            return

        for line, line_info in self.line_objects.items():
            if line.contains(event)[0]:
                if self.hover_annotation:
                    self.hover_annotation.remove()

                self.hover_annotation = self.ax.annotate(
                    line_info['level_text'],
                    xy=(event.xdata, event.ydata),
                    xytext=(10, 10),
                    textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', fc=line_info['color'], alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                    fontsize=10,
                    color='white',
                    weight='bold'
                )
                self.main_window.canvas.draw_idle()
                return

        if self.hover_annotation:
            self.hover_annotation.remove()
            self.hover_annotation = None
            self.main_window.canvas.draw_idle()
            
    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        for line, line_info in self.line_objects.items():
            if line.contains(event)[0]:
                level_text = line_info['level_text']

                for i in range(self.main_window.level_combo.count()):
                    if level_text in self.main_window.level_combo.itemText(i):
                        self.main_window.level_combo.setCurrentIndex(i)
                        break

                self.open_signal_window(line_info)
                break
                
    def open_signal_window(self, line_info):
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QLabel
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure

        dialog = QDialog(self.main_window)
        dialog.setWindowTitle(f"Signal - {line_info['level_text']}")
        dialog.setGeometry(300, 300, 800, 600)
        dialog.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
            }
            QLabel {
                font-weight: bold;
                font-size: 12px;
            }
        """)
        
        layout = QVBoxLayout(dialog)

        figure = Figure(figsize=(10, 6), dpi=100)
        canvas = FigureCanvas(figure)
        layout.addWidget(canvas)

        self.plot_signal_in_window(figure, line_info)

        dialog.exec_()

    def plot_signal_in_window(self, figure, line_info):
        try:
            level_text = line_info['level_text']
            mode, a, b = self.main_window._parse_level_text(level_text)
            
            axis_values, z_signal, axis_label = self.main_window._generate_signal_data(mode, a, b)
            
            if len(z_signal) > 5:
                z_signal = gaussian_filter1d(z_signal, sigma=0.5)

            z_signal, axis_values = self.main_window.detect_edge_artifacts(z_signal, axis_values)

            ax = figure.add_subplot(111)
            ax.set_facecolor('white')
            figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(axis_values, z_signal, color=line_info['color'], linewidth=2.0, alpha=0.9)

            ax.grid(True, linestyle='-', alpha=0.15, color='lightgray')

            if len(axis_values) > 1:
                axis_range = axis_values.max() - axis_values.min()
                z_range = z_signal.max() - z_signal.min()
                
                ax.set_xlim(axis_values.min() - axis_range*0.02, 
                        axis_values.max() + axis_range*0.02)
                
                if z_range > 0:
                    ax.set_ylim(z_signal.min() - z_range*0.1, 
                            z_signal.max() + z_range*0.1)

            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')

            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            ax.set_title(f"Signal : {line_info['level_text']}", fontsize=14, fontweight='bold', color=line_info['color'])

            figure.tight_layout(pad=1.0)
            
        except Exception as e:
            ax = figure.add_subplot(111)
            ax.text(0.5, 0.5, f"Erreur lors de la génération du signal :\n{str(e)}", 
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='red',
                bbox=dict(facecolor='white', alpha=0.8, boxstyle="round,pad=0.5"))
            ax.set_title("Erreur de signal", fontsize=14, fontweight='bold', color='red')

class UnifiedInterface(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("3DSurf")
        self.setGeometry(50, 50, 1800, 1000)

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
        self.scale_x = 1.0 
        self.stored_heights = {}      
        self.stored_distances = {}    
        self.stored_widths = {}       
        self.stored_angles = {}       
        self.has_cavities = True  
        self.setup_ui()

    def setup_ui(self):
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
                background-color: #4a86e8;
                color: white;
                border-radius: 4px;
                font-weight: bold;
                text-align: center;
                padding: 4px;
            }
            QToolButton:hover {
                background-color: #3a76d8;
            }
            QToolButton:pressed {
                background-color: #2a66c8;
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
                background-color: #4CAF50;
                width: 10px;
            }
            """
        )

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(5) 
        main_layout.setContentsMargins(5, 5, 5, 5)

        top_bar = QHBoxLayout()

        self.import_button = QPushButton("Importer STL")
        self.import_button.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        self.import_button.clicked.connect(self.import_stl)
        top_bar.addWidget(self.import_button)

        self.show_heatmap_button = QPushButton("Carte sans pics")
        self.show_heatmap_button.setIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))
        self.show_heatmap_button.clicked.connect(self.show_heatmap_without_peaks)
        top_bar.addWidget(self.show_heatmap_button)

        self.show_base_button = QPushButton("Afficher surface de base")
        self.show_base_button.setIcon(self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self.show_base_button.clicked.connect(self.display_base_surface)
        top_bar.addWidget(self.show_base_button)

        self.tilt_correction_button = QPushButton("Corriger l'inclinaison")
        self.tilt_correction_button.setIcon(self.style().standardIcon(QStyle.SP_DialogResetButton))
        self.tilt_correction_button.clicked.connect(self.apply_tilt_correction)
        top_bar.addWidget(self.tilt_correction_button)

        self.detect_plots_button = QPushButton("Détecter les plots")
        self.detect_plots_button.setIcon(self.style().standardIcon(QStyle.SP_FileDialogDetailedView))
        self.detect_plots_button.clicked.connect(self.detect_plots_from_heatmap)
        top_bar.addWidget(self.detect_plots_button)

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
                background-color: #4CAF50;
                width: 10px;
            }
        """)
        top_bar.addWidget(self.progress_bar, 1)
        main_layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)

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

        viz_frame = QFrame()
        viz_frame.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        viz_layout = QVBoxLayout(viz_frame)
        viz_layout.setContentsMargins(0, 0, 0, 0)
        viz_layout.setSpacing(0)

        self.viz_label = QLabel("Analyse 2D")
        self.viz_label.setAlignment(Qt.AlignCenter)
        self.viz_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; background-color: #4a86e8; color: white; padding: 4px;"
        )

        self.figure = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)

        viz_layout.addWidget(self.viz_label)
        viz_layout.addWidget(self.canvas, stretch=1)

        splitter.addWidget(plotter_frame)
        splitter.addWidget(viz_frame)

        splitter.setSizes([900, 900])
        main_layout.addWidget(splitter, stretch=20)

        level_layout = QHBoxLayout()
        self.levels_label = QLabel("Niveaux détectés :")
        self.level_combo = QComboBox()
        self.level_combo.setFixedHeight(25)
        level_layout.addWidget(self.levels_label)
        level_layout.addWidget(self.level_combo, 1) 
        main_layout.addLayout(level_layout)
        
        dropdown_layout = QHBoxLayout()

        button_width = 200

        dropdown_layout.addStretch()

        self.detect_grid_button = QPushButton("Détecter Grille", self)
        self.detect_grid_button.clicked.connect(self.detect_levels)
        self.detect_grid_button.setFixedHeight(30)
        self.detect_grid_button.setFixedWidth(button_width)
        dropdown_layout.addWidget(self.detect_grid_button)
        dropdown_layout.addStretch()
        
        self.interactive_grid = InteractiveGridPlot(self)
        self.signal_menu = QMenu()

        view_signal_action = QAction("Afficher le signal", self)
        view_signal_action.triggered.connect(self.view_signal)
        self.signal_menu.addAction(view_signal_action)

        apply_filter_action = QAction("Appliquer le filtre", self)
        apply_filter_action.triggered.connect(self.apply_filter)
        self.signal_menu.addAction(apply_filter_action)

        analyze_fft_action = QAction("Analyser la périodicité (FFT)", self)
        analyze_fft_action.triggered.connect(self.analyze_periodicity)
        self.signal_menu.addAction(analyze_fft_action)

        self.signal_button = QToolButton()
        self.signal_button.setText("Analyse du signal")
        self.signal_button.setPopupMode(QToolButton.InstantPopup)
        self.signal_button.setMenu(self.signal_menu)
        self.signal_button.setFixedHeight(30)
        self.signal_button.setFixedWidth(button_width)
        dropdown_layout.addWidget(self.signal_button)
        dropdown_layout.addStretch()

        self.measurements_menu = QMenu()

        calc_heights_action = QAction("Calculer les hauteurs de pic", self)
        calc_heights_action.triggered.connect(self.calculate_heights)
        self.measurements_menu.addAction(calc_heights_action)

        calc_distances_action = QAction("Calculer les distances des plots", self)
        calc_distances_action.triggered.connect(self.calculate_distances)
        self.measurements_menu.addAction(calc_distances_action)

        calc_widths_action = QAction("Calculer la largeur des plots", self)
        calc_widths_action.triggered.connect(self.calculate_widths)
        self.measurements_menu.addAction(calc_widths_action)

        detect_slopes_action = QAction("Calculer les angles", self)
        detect_slopes_action.triggered.connect(self.calculate_angles)
        self.measurements_menu.addAction(detect_slopes_action)

        self.measurements_button = QToolButton()
        self.measurements_button.setText("Mesures")
        self.measurements_button.setPopupMode(QToolButton.InstantPopup)
        self.measurements_button.setMenu(self.measurements_menu)
        self.measurements_button.setFixedHeight(30)
        self.measurements_button.setFixedWidth(button_width)
        dropdown_layout.addWidget(self.measurements_button)
        dropdown_layout.addStretch()

        self.summary_menu = QMenu()

        show_heights_action = QAction("Afficher toutes les hauteurs", self)
        show_heights_action.triggered.connect(self.show_all_heights)
        self.summary_menu.addAction(show_heights_action)

        show_distances_action = QAction("Afficher toutes les distances", self)
        show_distances_action.triggered.connect(self.show_all_distances)
        self.summary_menu.addAction(show_distances_action)

        show_widths_action = QAction("Afficher toutes les largeurs", self)
        show_widths_action.triggered.connect(self.show_all_widths)
        self.summary_menu.addAction(show_widths_action)

        show_angles_action = QAction("Afficher tous les angles", self)
        show_angles_action.triggered.connect(self.show_all_angles)
        self.summary_menu.addAction(show_angles_action)

        self.summary_button = QToolButton()
        self.summary_button.setText("Analyses récapitulatives")
        self.summary_button.setPopupMode(QToolButton.InstantPopup)
        self.summary_button.setMenu(self.summary_menu)
        self.summary_button.setFixedHeight(30)
        self.summary_button.setFixedWidth(button_width)
        dropdown_layout.addWidget(self.summary_button)
        dropdown_layout.addStretch()

        self.reconstruction_button = QPushButton("Reconstruction 3D")
        self.reconstruction_button.clicked.connect(self.show_3d_analysis)
        self.reconstruction_button.setFixedHeight(30)
        self.reconstruction_button.setFixedWidth(button_width)
        dropdown_layout.addWidget(self.reconstruction_button)

        dropdown_layout.addStretch()

        main_layout.addLayout(dropdown_layout)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Prêt")

    def import_stl(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Importer un fichier STL", "", "Fichiers STL (*.stl)"
        )
        if file_name:
            try:
                self._update_progress(0)
                self.statusBar().showMessage(f"Chargement de {file_name}")
                QApplication.processEvents()

                # Reset previous state
                if hasattr(self, 'has_cavities'):
                    delattr(self, 'has_cavities')
                if hasattr(self, 'corrected_grid'):
                    self.corrected_grid = None
                if hasattr(self, 'binary_grid'):
                    self.binary_grid = None
                if hasattr(self, 'barycenters'):
                    self.barycenters = []
                if hasattr(self, 'detected_levels'):
                    self.detected_levels = []
                
                self._update_progress(20)
                QApplication.processEvents()

                self.stl_mesh = mesh.Mesh.from_file(file_name)

                self._update_progress(40)
                QApplication.processEvents()

                self.cavity_type()
                
                self._update_progress(60)
                QApplication.processEvents()

                self.show_projection()

                self._update_progress(80)
                QApplication.processEvents()

                self.plotter.clear()
                mesh_pv = pv.read(file_name)

                self.plotter.add_mesh(
                    mesh_pv,
                    color="lightgray",
                    opacity=1.0,
                    show_edges=True,
                    edge_color="black",
                    lighting=False,
                    smooth_shading=False
                )
                
                self.plotter.add_axes()
                self.plotter.reset_camera()
                
                self._update_progress(100)
                QApplication.processEvents()
                
                self.statusBar().showMessage(f"Fichier {file_name} chargé avec succès")

                QTimer.singleShot(2000, lambda: self._update_progress(0))
                
            except Exception as e:
                self._update_progress(0)
                self.progress_bar.setFormat("Erreur de chargement")
                QMessageBox.critical(self, "Erreur de chargement STL", f"Erreur: {str(e)}")
                self.statusBar().showMessage("Échec du chargement du fichier STL")

    def reset_to_2d_view(self):
        try:
            self.update_viz_label("Analyse 2D")

            if hasattr(self, 'reconstruction_plotter'):
                try:
                    self.reconstruction_plotter.clear()
                    self.reconstruction_plotter.remove_actor('all')
                    self.reconstruction_plotter.close()
                    del self.reconstruction_plotter
                except Exception as e:
                    if hasattr(self, 'reconstruction_plotter'):
                        del self.reconstruction_plotter

            if hasattr(self, 'canvas'):
                self.canvas.show()
                self.canvas.setVisible(True)

                layout = self.canvas.parent().layout()
                if layout:
                    for i in reversed(range(layout.count())):
                        item = layout.itemAt(i)
                        if item and item.widget() and item.widget() != self.canvas and item.widget() != self.viz_label:
                            widget = item.widget()
                            layout.removeWidget(widget)
                            widget.setParent(None)
                            widget.deleteLater()

                    if layout.indexOf(self.canvas) == -1:
                        layout.addWidget(self.canvas, stretch=1)

                self.figure.clear()
                self.canvas.draw()

            if hasattr(self, 'barycenters'):
                self.barycenters = []
            
        except Exception as e:
            print(f"Erreur : {e}")
            import traceback
            traceback.print_exc()

    def cavity_type(self):
        """
        Demander à l'utilisateur si l'image contient des cavités ou non.
        """
        from PyQt5.QtWidgets import QMessageBox, QPushButton
        
        msg = QMessageBox(self)
        msg.setWindowTitle("Type d'image")
        msg.setText("Quel type d'image analysez-vous ?")
        msg.setInformativeText("Choisissez le type d'image pour optimiser le traitement :")

        cavity_btn = QPushButton("Avec cavités", msg)
        no_cavity_btn = QPushButton("Sans cavités", msg)
        
        msg.addButton(cavity_btn, QMessageBox.AcceptRole)
        msg.addButton(no_cavity_btn, QMessageBox.RejectRole)
        
        msg.setDefaultButton(cavity_btn)
        
        result = msg.exec_()
        
        if msg.clickedButton() == cavity_btn:
            self.has_cavities = True
            self.tilt_correction_button.setEnabled(True)
            self.tilt_correction_button.setToolTip("Correction d'inclinaison disponible pour les images avec cavités")
        else:
            self.has_cavities = False
            self.tilt_correction_button.setEnabled(False)
            self.tilt_correction_button.setToolTip("Correction d'inclinaison désactivée pour les images sans cavités")
        
        return self.has_cavities

    def detect_plots_without_cavities(self):
        if self.points is None:
            self.statusBar().showMessage("Veuillez d'abord charger un fichier STL")
            return

        try:
            x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]
            grid_size = 200  
            self.x_grid = np.linspace(x.min(), x.max(), grid_size)
            self.y_grid = np.linspace(y.min(), y.max(), grid_size)
            z_grid = np.zeros((grid_size, grid_size))

            for i in range(len(x)):
                x_idx = np.searchsorted(self.x_grid, x[i]) - 1
                y_idx = np.searchsorted(self.y_grid, y[i]) - 1
                z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z[i])

            z_min, z_max = z_grid.min(), z_grid.max()
            gray_image = ((z_grid - z_min) / (z_max - z_min) * 255).astype(np.uint8)

            import cv2
            _, binary_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self.binary_grid = binary_image > 0 

            indices = np.column_stack(np.where(binary_image > 0))

            from sklearn.cluster import DBSCAN
            dbscan = DBSCAN(eps=5, min_samples=10)
            labels = dbscan.fit_predict(indices)

            cluster_data = []
            unique_labels = np.unique(labels)
            
            for label in unique_labels:
                if label == -1:  
                    continue
                    
                cluster_points = indices[labels == label]
                barycenter = cluster_points.mean(axis=0)
                cluster_size = len(cluster_points)

                x_pos = self.x_grid[int(min(max(barycenter[0], 0), len(self.x_grid)-1))]
                y_pos = self.y_grid[int(min(max(barycenter[1], 0), len(self.y_grid)-1))]
                
                cluster_data.append({
                    'barycenter': barycenter,
                    'size': cluster_size,
                    'x_pos': x_pos,
                    'y_pos': y_pos,
                    'label': label
                })

            if not cluster_data:
                self.barycenters = []
                return

            valid_clusters = self.filter_partial_plots(cluster_data)
            
            if valid_clusters:
                self.barycenters = [(cluster['x_pos'], cluster['y_pos']) for cluster in valid_clusters]
            else:
                self.barycenters = []

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.imshow(self.binary_grid.T, cmap="gray", origin="lower", extent=[x.min(), x.max(), y.min(), y.max()])

            if self.barycenters:
                centroid_x = [p[0] for p in self.barycenters]
                centroid_y = [p[1] for p in self.barycenters]
                ax.scatter(centroid_x, centroid_y, c="green", s=60, marker='x', linewidths=2.5, 
                        label="Plots validés", zorder=5)

            if len(valid_clusters) < len(cluster_data):
                valid_labels = {cluster['label'] for cluster in valid_clusters}

                filtered_clusters = [cluster for cluster in cluster_data if cluster['label'] not in valid_labels]
                
                if filtered_clusters:
                    filtered_x = [cluster['x_pos'] for cluster in filtered_clusters]
                    filtered_y = [cluster['y_pos'] for cluster in filtered_clusters]
                    ax.scatter(filtered_x, filtered_y, c="red", s=40, marker='o', alpha=0.7,
                            label="Plots partiels filtrés", zorder=4)
                    ax.legend()
                elif self.barycenters:
                    ax.legend()
            elif self.barycenters:
                ax.legend()
            
            ax.set_title(f"Plots détectés : {len(self.barycenters)}")
            ax.set_xlabel("X (mm)")
            ax.set_ylabel("Y (mm)")
            ax.grid(True, linestyle='--', alpha=0.5)
            self.canvas.draw()

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def filter_partial_plots(self, cluster_data):
        try:
            if len(cluster_data) < 3:
                return cluster_data 

            positions = np.array([[cluster['x_pos'], cluster['y_pos']] for cluster in cluster_data])
            sizes = np.array([cluster['size'] for cluster in cluster_data])

            tolerance = 30.0  

            y_coords = positions[:, 1]
            row_groups = self.group_by_coordinate(cluster_data, y_coords, tolerance)

            x_coords = positions[:, 0]
            col_groups = self.group_by_coordinate(cluster_data, x_coords, tolerance)

            partial_plot_indices = set()

            for row_clusters in row_groups:
                if len(row_clusters) >= 4:  
                    row_sizes = [cluster['size'] for cluster in row_clusters]
                    outlier_indices = self.find_size_outliers(row_clusters, row_sizes)
                    partial_plot_indices.update(outlier_indices)

            for col_clusters in col_groups:
                if len(col_clusters) >= 4:  
                    col_sizes = [cluster['size'] for cluster in col_clusters]
                    outlier_indices = self.find_size_outliers(col_clusters, col_sizes)
                    partial_plot_indices.update(outlier_indices)

            valid_clusters = []
            for i, cluster in enumerate(cluster_data):
                if cluster['label'] not in partial_plot_indices:
                    valid_clusters.append(cluster)
            return valid_clusters
            
        except Exception as e:
            print(f"Erreur : {e}")
            return cluster_data  
        
    def group_by_coordinate(self, cluster_data, coordinates, tolerance):
        try:
            groups = []
            used_indices = set()
            
            for i, coord in enumerate(coordinates):
                if i in used_indices:
                    continue

                group = []
                for j, other_coord in enumerate(coordinates):
                    if abs(coord - other_coord) <= tolerance:
                        group.append(cluster_data[j])
                        used_indices.add(j)
                
                if group:
                    groups.append(group)
            
            return groups
            
        except Exception as e:
            print(f"Erreur : {e}")
            return []

    def find_size_outliers(self, clusters, sizes):
        try:
            if len(sizes) < 4:  
                return set()
            
            sizes_array = np.array(sizes)

            median_size = np.median(sizes_array)
            mean_size = np.mean(sizes_array)
            std_size = np.std(sizes_array)
            q75 = np.percentile(sizes_array, 75)
            q25 = np.percentile(sizes_array, 25)
            iqr = q75 - q25

            if iqr > 0 and std_size > 0:
                iqr_threshold = q25 - 1.5 * iqr  
                size_threshold = median_size * 0.4 
                std_threshold = mean_size - 2.5 * std_size  

                final_threshold = min(iqr_threshold, size_threshold, std_threshold)

                size_ratio = np.min(sizes_array) / median_size
                if size_ratio > 0.5: 
                    return set()
                    
            else:
                final_threshold = median_size * 0.3 

            outlier_labels = set()
            for i, size in enumerate(sizes):
                if size < final_threshold:
                    larger_plots = sum(1 for s in sizes if s > size * 1.8) 
                    if larger_plots >= len(sizes) * 0.6:  
                        outlier_labels.add(clusters[i]['label'])
            
            return outlier_labels
            
        except Exception as e:
            print(f"Erreur : {e}")
            return set()

    def show_projection(self):
        """Afficher une projection 2D avec détection automatique des pics et filtrage de la base"""
        self.reset_viz_label_on_other_actions()
        if self.stl_mesh is None:
            return
        
        self.original_mesh_data = self.stl_mesh
        
        x, y, z = self._get_stl_points()
        self.points = np.column_stack((x, y, z))

        x_grid, y_grid = self._create_standard_grid(x, y, 400)
        self.x_grid = x_grid
        self.y_grid = y_grid
        
        z_grid = np.zeros((400, 400))
        for i in range(len(x)):
            x_idx = np.clip(np.searchsorted(x_grid, x[i]) - 1, 0, 399)
            y_idx = np.clip(np.searchsorted(y_grid, y[i]) - 1, 0, 399)
            z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z[i])

        z_grid_smoothed = gaussian_filter(z_grid, sigma=0.8)

        z_values = z_grid_smoothed.flatten()
        hist, bin_edges = np.histogram(z_values, bins=50)
        base_index = np.argmax(hist)
        base_height = (bin_edges[base_index] + bin_edges[base_index + 1]) / 2

        height_threshold = np.percentile(z_values, 70)

        peaks_mask = z_grid_smoothed > height_threshold

        z_grid_peaks = np.copy(z_grid_smoothed)
        z_grid_peaks[~peaks_mask] = height_threshold

        z_min_peaks = height_threshold
        z_max_peaks = np.max(z_grid_peaks)
        z_grid_normalized = (z_grid_peaks - z_min_peaks) / (z_max_peaks - z_min_peaks)
        self.figure.clear()

        self.figure.patch.set_facecolor('white')
        self.figure.patch.set_linewidth(0)
        self.figure.patch.set_edgecolor('none')
        
        ax = self.figure.add_subplot(111)

        ax.set_facecolor('white')
        for spine in ax.spines.values():
            spine.set_visible(False)

        img = ax.imshow(
            z_grid_normalized.T,
            cmap="viridis",
            origin="lower",
            extent=[x.min(), x.max(), y.min(), y.max()],
            aspect="auto",
        )

        colorbar = self.figure.colorbar(img, ax=ax)
        colorbar.set_label("Hauteur (μm)", fontsize=12)
        colorbar.ax.tick_params(labelsize=10)

        n_ticks = 6
        tick_positions = np.linspace(0, 1, n_ticks)
        tick_values = np.linspace(z_min_peaks, z_max_peaks, n_ticks)
        colorbar.set_ticks(tick_positions)
        colorbar.set_ticklabels([f'{val:.1f}' for val in tick_values])

        ax.set_title("Projection cartographique de hauteur 2D", fontsize=14, fontweight="bold")
        ax.set_xlabel("X (μm)", fontsize=12)
        ax.set_ylabel("Y (μm)", fontsize=12)
        ax.grid(visible=False)
        ax.set_xlim(0, x.max())
        ax.set_ylim(0, y.max())

        self.figure.tight_layout(pad=0.1)
        self.canvas.draw()

    def show_heatmap_without_peaks(self):
        """Afficher la projection 2D sans pics"""
        self.reset_viz_label_on_other_actions()
        if self.stl_mesh is None:
            self.statusBar().showMessage("Veuillez d'abord charger un fichier STL")
            return
            
        try:
            self._update_progress(0)

            x, y, z = self._get_stl_points()
            
            self._update_progress(10)

            x_grid, y_grid = self._create_standard_grid(x, y, 600)
            xx, yy = np.meshgrid(x_grid, y_grid)

            from scipy.interpolate import griddata
            z_grid = griddata(
                (x, y), z, 
                (xx, yy), 
                method='linear',
                fill_value=np.nan
            )

            mask = np.isnan(z_grid)
            if np.any(mask):
                z_grid_filled = griddata(
                    (xx[~mask], yy[~mask]), 
                    z_grid[~mask], 
                    (xx[mask], yy[mask]), 
                    method='nearest'
                )
                z_grid[mask] = z_grid_filled
            
            self._update_progress(30)

            z_grid_smooth = gaussian_filter(z_grid, sigma=0.6)

            height_percentiles = np.percentile(z_grid_smooth, 
                                            [1, 5, 10, 25, 50, 75, 80, 85, 90, 95])

            peak_threshold = height_percentiles[7] 

            base_min = height_percentiles[3]
            base_max = height_percentiles[5]

            base_mask = (z_grid_smooth >= base_min) & (z_grid_smooth <= base_max)

            from scipy.ndimage import binary_dilation
            base_mask = binary_dilation(base_mask, iterations=1)

            base_depth_map = np.copy(z_grid_smooth)
            
            max_z = np.max(z_grid_smooth)
            min_z = np.min(z_grid_smooth)
            base_depth_map = max_z - base_depth_map

            non_base_mask = ~base_mask
            base_depth_map[non_base_mask] = np.min(base_depth_map)

            depth_min = np.min(base_depth_map[base_mask])
            depth_max = np.max(base_depth_map[base_mask])

            depth_map_norm = np.copy(base_depth_map)
            if depth_max > depth_min:
                depth_map_norm[base_mask] = (base_depth_map[base_mask] - depth_min) / (depth_max - depth_min)

            depth_map_norm[non_base_mask] = 1.0
            
            self._update_progress(50)

            from scipy.ndimage import label, find_objects

            cavity_threshold = 0.5 
            cavity_mask = depth_map_norm < cavity_threshold

            from scipy.ndimage import binary_opening
            cavity_mask = binary_opening(cavity_mask, iterations=1)

            labeled_cavities, num_cavities = label(cavity_mask)
            
            self._update_progress(70)

            self.figure.clear()
            ax = self.figure.add_subplot(111)

            from matplotlib.colors import ListedColormap, BoundaryNorm

            base_cmap = plt.cm.tab20(np.linspace(0, 1, num_cavities))

            colors = np.vstack(([1, 1, 1, 1], base_cmap))

            cavity_cmap = ListedColormap(colors)

            bounds = np.arange(num_cavities + 2) - 0.5
            norm = BoundaryNorm(bounds, cavity_cmap.N)

            cavity_viz = np.ones_like(labeled_cavities) * (num_cavities + 1)

            for cavity_id in range(1, num_cavities + 1):
                cavity_region = labeled_cavities == cavity_id
                
                if np.any(cavity_region):
                    cavity_depths = depth_map_norm.copy()

                    cavity_depths[~cavity_region] = 1.0

                    cavity_min = np.min(cavity_depths[cavity_region])
                    cavity_max = np.max(cavity_depths[cavity_region])
                    
                    if cavity_max > cavity_min:
                        cavity_depths[cavity_region] = 0.3 + 0.7 * (cavity_depths[cavity_region] - cavity_min) / (cavity_max - cavity_min)

                    cavity_viz[cavity_region] = cavity_id

            im = ax.imshow(
                cavity_viz.T,
                cmap=cavity_cmap,
                norm=norm,
                origin='lower',
                extent=[x.min(), x.max(), y.min(), y.max()],
                aspect='auto',
                interpolation='nearest' 
            )

            alpha_mask = (labeled_cavities > 0).T 
            depth_img = ax.imshow(
                depth_map_norm.T,  
                cmap='viridis',
                alpha=0.7 * alpha_mask,
                origin='lower',
                extent=[x.min(), x.max(), y.min(), y.max()],
                aspect='auto',
                interpolation='bicubic'
            )

            colorbar = self.figure.colorbar(depth_img, ax=ax)
            colorbar.set_label('Profondeur relative de la base', fontsize=12)

            ax.set_title("Carte de profondeur de la base", fontsize=16, fontweight="bold")
            ax.set_xlabel("X (μm)", fontsize=12)
            ax.set_ylabel("Y (μm)", fontsize=12)

            ax.grid(False)

            self.figure.tight_layout()

            self.canvas.draw()

            self.base_depth_map = depth_map_norm
            self.cavity_map = labeled_cavities
            self.base_mask = base_mask
            
            self._update_progress(100)
            QApplication.processEvents()

            QTimer.singleShot(1000, lambda: self._update_progress(0))

            depth_range_um = (depth_max - depth_min) * 1000 
            self.statusBar().showMessage(f"Carte des profondeurs générée avec {num_cavities} cavités distinctes")
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()
            self._update_progress(0)

    def display_base_surface(self):
        """Afficher l'image avec les pics supprimés"""
        if self.stl_mesh is None:
            self.statusBar().showMessage("Veuillez d'abord charger un fichier STL")
            return
            
        try:
            self._update_progress(0)

            x, y, z = self._get_stl_points()
            
            self._update_progress(10)

            x_grid, y_grid = self._create_standard_grid(x, y, 400)
            xx, yy = np.meshgrid(x_grid, y_grid)

            from scipy.interpolate import griddata
            z_grid = griddata(
                (x, y), z, 
                (xx, yy), 
                method='linear',
                fill_value=np.nan
            )

            mask = np.isnan(z_grid)
            if np.any(mask):
                z_grid_filled = griddata(
                    (xx[~mask], yy[~mask]), 
                    z_grid[~mask], 
                    (xx[mask], yy[mask]), 
                    method='nearest'
                )
                z_grid[mask] = z_grid_filled
            
            self._update_progress(30)

            z_grid_smooth = gaussian_filter(z_grid, sigma=0.5)

            from scipy.ndimage import sobel
            dx = sobel(z_grid_smooth, axis=0)
            dy = sobel(z_grid_smooth, axis=1)
            gradient_magnitude = np.sqrt(dx**2 + dy**2)

            gradient_magnitude = gradient_magnitude / np.max(gradient_magnitude)

            wall_threshold = np.percentile(gradient_magnitude, 80)
            potential_walls = gradient_magnitude > wall_threshold
            
            self._update_progress(50)

            hist, bin_edges = np.histogram(z_grid_smooth, bins=100)

            base_indices = np.argsort(hist)[-3:]

            height_percentiles = np.percentile(z_grid_smooth, [5, 25, 50, 75, 95])

            base_height = height_percentiles[1] 

            wall_top_height = height_percentiles[3] 

            peak_mask = z_grid_smooth > wall_top_height

            z_grid_limited = np.copy(z_grid_smooth)

            z_grid_limited[peak_mask] = wall_top_height
            
            self._update_progress(70)

            grid = pv.StructuredGrid(xx, yy, z_grid_limited)

            surface = grid.extract_surface()

            self.plotter.clear()

            self.plotter.add_mesh(
                surface,
                color='gray',
                show_edges=True,
                edge_color='black',
                lighting=True,
                opacity=1.0,
                cmap='viridis',
                scalar_bar_args={'title': 'Hauteur (μm)'}
            )

            self.plotter.add_axes(
                xlabel='X (μm)',
                ylabel='Y (μm)',
                zlabel='Z (μm)',
                line_width=2,
                labels_off=False
            )

            self.plotter.camera_position = 'xz'
            self.plotter.reset_camera()
            
            self._update_progress(90)

            stats_text = f"Hauteur de la base : {base_height:.6f} μm\n"
            stats_text += f"Hauteur du haut du mur : {wall_top_height:.6f} μm\n"
            
            self.plotter.add_text(
                stats_text,
                position='upper_left',
                font_size=12,
                color='black',
                shadow=True
            )
            
            self._update_progress(100)
            QApplication.processEvents()

            QTimer.singleShot(1000, lambda: self._update_progress(0))
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()
            self._update_progress(0)

    def calculate_resolution(self):
        try:
            if not hasattr(self, 'x_grid') or not hasattr(self, 'y_grid') or \
               self.x_grid is None or self.y_grid is None:
                return "*10" 
            
            physical_extent = [
                self.x_grid.min(),
                self.x_grid.max(),
                self.y_grid.min(),
                self.y_grid.max()
            ]

            physical_width = physical_extent[1] - physical_extent[0]
            physical_height = physical_extent[3] - physical_extent[2]
            
            if physical_width <= 0 or physical_height <= 0:
                return "*10"

            total_area_um2 = physical_width * physical_height

            total_area_mm2 = total_area_um2 / 1_000_000

            if total_area_mm2 <= 0.05:        
                category = "*25"               
            elif total_area_mm2 <= 0.5:     
                category = "*10"              
            elif total_area_mm2 <= 4.0:      
                category = "*5"               
            else:                             
                category = "*2.5"             
            
            self.category_x = category
            return category
            
        except Exception as e:
            return "*10" 

    def apply_tilt_correction(self):
        if self.stl_mesh is None:
            self.statusBar().showMessage("Veuillez d'abord charger un fichier STL")
            return
        
        try:
            self._update_progress(0, " %p%")

            x, y, z = self._get_stl_points()

            x_grid, y_grid = self._create_standard_grid(x, y, 400)
            self.x_grid = x_grid
            self.y_grid = y_grid

            z_grid = np.zeros((400, 400))
            for i in range(len(x)):
                x_idx = np.clip(np.searchsorted(x_grid, x[i]) - 1, 0, 399)
                y_idx = np.clip(np.searchsorted(y_grid, y[i]) - 1, 0, 399)
                z_grid[y_idx, x_idx] = max(z_grid[y_idx, x_idx], z[i])
            
            self._update_progress(20)

            z_grid_smooth = gaussian_filter(z_grid, sigma=0.2)

            rows, cols = z_grid_smooth.shape

            y_coords, x_coords = np.mgrid[0:rows, 0:cols]
            y_coords = y_coords.astype(float) / (rows - 1) * (y_grid.max() - y_grid.min()) + y_grid.min()
            x_coords = x_coords.astype(float) / (cols - 1) * (x_grid.max() - x_grid.min()) + x_grid.min()

            valid_mask = z_grid_smooth > 0
            
            if np.sum(valid_mask) < 100:
                self.statusBar().showMessage("Points de données valides insuffisants pour la correction de l'inclinaison")
                return
            
            self._update_progress(40)

            x_valid = x_coords[valid_mask]
            y_valid = y_coords[valid_mask]
            z_valid = z_grid_smooth[valid_mask]

            from sklearn.preprocessing import PolynomialFeatures
            from sklearn.linear_model import LinearRegression

            poly_features = PolynomialFeatures(degree=2)
            X_poly = poly_features.fit_transform(np.column_stack([x_valid, y_valid]))

            poly_reg = LinearRegression()
            poly_reg.fit(X_poly, z_valid)
            
            self._update_progress(60)

            X_grid = np.column_stack([x_coords.ravel(), y_coords.ravel()])
            X_grid_poly = poly_features.transform(X_grid)
            z_surface = poly_reg.predict(X_grid_poly).reshape(rows, cols)

            z_corrected = z_grid_smooth.copy()

            mean_level = np.mean(z_valid)
            z_corrected[valid_mask] = z_grid_smooth[valid_mask] - z_surface[valid_mask] + mean_level
            
            self._update_progress(80)

            for iteration in range(2):

                for i in range(rows):
                    row_data = z_corrected[i, :]
                    valid_row = row_data > 0
                    
                    if np.sum(valid_row) > 10:
                        valid_cols = np.where(valid_row)[0]
                        valid_x = x_grid[valid_cols]
                        valid_values = row_data[valid_row]

                        if len(valid_values) > 5:
                            coeffs = np.polyfit(valid_x, valid_values, 2)
                            poly_trend = np.polyval(coeffs, valid_x)

                            mean_row = np.mean(valid_values)
                            z_corrected[i, valid_row] = valid_values - poly_trend + mean_row

                for j in range(cols):
                    col_data = z_corrected[:, j]
                    valid_col = col_data > 0
                    
                    if np.sum(valid_col) > 10:
                        valid_rows = np.where(valid_col)[0]
                        valid_y = y_grid[valid_rows]
                        valid_values = col_data[valid_col]

                        if len(valid_values) > 5:
                            coeffs = np.polyfit(valid_y, valid_values, 2)
                            poly_trend = np.polyval(coeffs, valid_y)

                            mean_col = np.mean(valid_values)
                            z_corrected[valid_col, j] = valid_values - poly_trend + mean_col

            self.corrected_grid = z_corrected

            valid_data = z_corrected[z_corrected > 0]
            if len(valid_data) > 0:
                resolution_category = self.calculate_resolution()

                # Seuils spécifiques à la résolution
                resolution_thresholds = {
                    "*2.5": 95,   
                    "*5": 95,    
                    "*10": 97.5,    
                    "*25": 97     
                }

                threshold_percentile = resolution_thresholds.get(resolution_category, 95)

                high_threshold = np.percentile(valid_data, threshold_percentile)
                
                binary_image = z_corrected > high_threshold

                from scipy.ndimage import binary_opening, binary_closing, label

                binary_image_cleaned = binary_opening(binary_image, iterations=1)
                binary_image_cleaned = binary_closing(binary_image_cleaned, iterations=1)

                if resolution_category == "*25":
                    labeled_components, num_components = label(binary_image_cleaned)
        
                    if num_components > 0:
                        component_sizes = []
                        for i in range(1, num_components + 1):
                            size = np.sum(labeled_components == i)
                            component_sizes.append((i, size))

                        largest_component = max(component_sizes, key=lambda x: x[1])
                        largest_id = largest_component[0]

                        binary_image_final = (labeled_components == largest_id)
            
                    else:
                        binary_image_final = binary_image_cleaned
                else:
                    binary_image_final = binary_image_cleaned
                    
            else:
                binary_image_final = z_corrected > 0

            self.binary_grid = binary_image_final

            self.show_geometric_corrected_projection(binary_image_final, z_corrected)
            
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()
            self._update_progress(0)

    def show_geometric_corrected_projection(self, binary_image, corrected_grid):
        
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        display_image = binary_image.astype(float)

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

        ax.set_facecolor('black')
        self.figure.patch.set_facecolor('white')

        ax.set_title("Image corrigée", 
                    fontsize=14, fontweight="bold")
        ax.set_xlabel("X (mm)", fontsize=12)
        ax.set_ylabel("Y (mm)", fontsize=12)
        
        self.figure.tight_layout()
        self.canvas.draw()

    def detect_plots_from_heatmap(self):
        """Detecter les plots à partir de la carte de chaleur"""
        if not hasattr(self, 'has_cavities'):
            self.cavity_type()
        
        if not self.has_cavities:
            self.detect_plots_without_cavities()
            return

        self.reset_viz_label_on_other_actions()
        try:
            if hasattr(self, 'corrected_grid') and self.corrected_grid is not None:

                if hasattr(self, 'binary_grid') and self.binary_grid is not None:
                    binary_image = self.binary_grid
                else:
                    high_threshold = np.percentile(self.corrected_grid[self.corrected_grid > 0], 70)
                    binary_image = self.corrected_grid > high_threshold

                    from scipy.ndimage import binary_opening, binary_closing
                    binary_image = binary_opening(binary_image, iterations=1)
                    binary_image = binary_closing(binary_image, iterations=1)
                
                x_min, x_max = self.x_grid.min(), self.x_grid.max()
                y_min, y_max = self.y_grid.min(), self.y_grid.max()
                
            else:
                if self.points is None:
                    self.statusBar().showMessage("Veuillez d'abord charger un fichier STL")
                    return
                
                self.statusBar().showMessage("Aucune correction d'inclinaison appliquée, utilisant les données STL d'origine")

                self.progress_bar.setValue(0)
                self.progress_bar.setFormat("%p%")
                QApplication.processEvents()

                points = self.points
                x_points, y_points, z_points = points[:, 0], points[:, 1], points[:, 2]

                grid_size = 400
                x_grid = np.linspace(x_points.min(), x_points.max(), grid_size)
                y_grid = np.linspace(y_points.min(), y_points.max(), grid_size)
                z_grid = np.zeros((grid_size, grid_size))
                
                self.x_grid = x_grid
                self.y_grid = y_grid

                for i in range(len(x_points)):
                    x_idx = np.clip(np.searchsorted(x_grid, x_points[i]) - 1, 0, grid_size - 1)
                    y_idx = np.clip(np.searchsorted(y_grid, y_points[i]) - 1, 0, grid_size - 1)
                    z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z_points[i])

                z_grid_smooth = gaussian_filter(z_grid, sigma=0.5)

                high_threshold = np.percentile(z_grid_smooth, 95)
                binary_image = z_grid_smooth > high_threshold

                from scipy.ndimage import binary_opening, binary_closing
                binary_image = binary_opening(binary_image, iterations=1)
                binary_image = binary_closing(binary_image, iterations=1)
                
                x_min, x_max = x_points.min(), x_points.max()
                y_min, y_max = y_points.min(), y_points.max()

            rows, cols = binary_image.shape

            row_weights = np.ones(rows)
            col_weights = np.ones(cols)

            edge_boost = 1.5
            edge_size_rows = max(1, rows // 5)
            edge_size_cols = max(1, cols // 5)
            
            row_weights[:edge_size_rows] *= edge_boost
            row_weights[-edge_size_rows:] *= edge_boost
            col_weights[:edge_size_cols] *= edge_boost
            col_weights[-edge_size_cols:] *= edge_boost

            x_projection = np.sum(binary_image * row_weights[:, np.newaxis], axis=0)
            y_projection = np.sum(binary_image * col_weights[np.newaxis, :], axis=1)

            from scipy.signal import find_peaks

            resolution_category = self.calculate_resolution()
            expected_rows, expected_cols = self.get_expected_plots(resolution_category)

            min_distance_x = max(5, binary_image.shape[1] // (expected_cols + 3))
            min_distance_y = max(5, binary_image.shape[0] // (expected_rows + 3))

            x_height_threshold = np.max(x_projection) * 0.15 
            y_height_threshold = np.max(y_projection) * 0.15 
            
            x_peaks, _ = find_peaks(x_projection, height=x_height_threshold, distance=min_distance_x)
            y_peaks, _ = find_peaks(y_projection, height=y_height_threshold, distance=min_distance_y)

            if len(x_peaks) > 0 and len(y_peaks) > 0:
                x_positions = x_min + (x_peaks / (binary_image.shape[1] - 1)) * (x_max - x_min)
                y_positions = y_min + (y_peaks / (binary_image.shape[0] - 1)) * (y_max - y_min)

                self.barycenters = []
                for x_pos in x_positions:
                    for y_pos in y_positions:
                        self.barycenters.append((x_pos, y_pos))
            else:
                self.barycenters = []

            self.figure.clear()
            ax = self.figure.add_subplot(111)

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

            if self.barycenters:
                centroid_x = [p[0] for p in self.barycenters]
                centroid_y = [p[1] for p in self.barycenters]
                ax.scatter(centroid_x, centroid_y, color='red', marker='x', s=80, linewidths=2.5)
            
            ax.grid(False)

            ax.set_title(f"Pics détectés : {len(self.barycenters)}", fontsize=14, fontweight="bold")
            ax.set_xlabel("X (μm)", fontsize=12)
            ax.set_ylabel("Y (μm)", fontsize=12)
            
            self.figure.patch.set_facecolor('white')
            ax.set_facecolor('white')
            self.figure.tight_layout()
            self.canvas.draw()

            self.statusBar().showMessage(f"Détectés {len(self.barycenters)} pics")
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def get_expected_plots(self, resolution_category):
        if resolution_category == "*2.5":
            return (8, 10)
        elif resolution_category == "*5":  
            return (5, 6)
        elif resolution_category == "*10":
            return (3, 3) 
        elif resolution_category == "*25":
            return (1, 1)
        else:
            return (6, 8)   
        
    def generate_regular_grid(self, resolution_category):
        expected_rows, expected_cols = self.get_expected_plots(resolution_category)
        
        x_min, x_max = self.x_grid.min(), self.x_grid.max()
        y_min, y_max = self.y_grid.min(), self.y_grid.max()

        x_margin = (x_max - x_min) * 0.05
        y_margin = (y_max - y_min) * 0.05

        x_step = (x_max - x_min - 2 * x_margin) / (expected_cols - 1) if expected_cols > 1 else 0
        y_step = (y_max - y_min - 2 * y_margin) / (expected_rows - 1) if expected_rows > 1 else 0

        barycenters = []
        for col in range(expected_cols):
            for row in range(expected_rows):
                x_pos = x_min + x_margin + col * x_step
                y_pos = y_min + y_margin + row * y_step
                barycenters.append((x_pos, y_pos))
        
        return barycenters

    def detect_levels(self):
        self.reset_viz_label_on_other_actions()
        
        if self.binary_grid is None or self.points is None:
            self.statusBar().showMessage("Erreur : Grille binaire ou points manquants.")
            return

        if not hasattr(self, "barycenters") or not self.barycenters:
            self.statusBar().showMessage("Aucun barycentre détecté. Veuillez d'abord exécuter la détection de plots.")
            return

        self._update_progress(0, " %p%")

        try:
            if len(self.barycenters) > 0 and isinstance(self.barycenters[0], tuple):
                x_coords = [p[0] for p in self.barycenters]
                y_coords = [p[1] for p in self.barycenters]
            elif len(self.barycenters) > 0 and isinstance(self.barycenters[0], np.ndarray):
                x_coords = [p[0] for p in self.barycenters]
                y_coords = [p[1] for p in self.barycenters]
            else:
                self.statusBar().showMessage("Format de barycentre non valide.")
                return

            self._update_progress(20)

            def cluster_close_coordinates(coords, min_distance=10.0):
                if not coords:
                    return []
                    
                coords = np.array(sorted(coords))
                clusters = []
                
                for coord in coords:
                    assigned = False
                    for i, cluster in enumerate(clusters):
                        if abs(coord - cluster) <= min_distance:
                            clusters[i] = cluster  
                            assigned = True
                            break
                    
                    if not assigned:
                        clusters.append(coord)
                
                return sorted(clusters)

            unique_x_positions = cluster_close_coordinates(x_coords, min_distance=10.0)
            unique_y_positions = cluster_close_coordinates(y_coords, min_distance=10.0)

            self._update_progress(40)

            y_levels = [(0, y_pos) for y_pos in unique_y_positions]
            x_levels = [(0, x_pos) for x_pos in unique_x_positions]

            median_y_levels = []
            median_x_levels = []
            
            if hasattr(self, 'has_cavities') and self.has_cavities:
                for i in range(len(unique_y_positions) - 1):
                    median_y = (unique_y_positions[i] + unique_y_positions[i + 1]) / 2
                    median_y_levels.append((0, median_y))
                    
                for i in range(len(unique_x_positions) - 1):
                    median_x = (unique_x_positions[i] + unique_x_positions[i + 1]) / 2
                    median_x_levels.append((0, median_x))

            self.detected_levels = {
                "y_levels": y_levels,
                "x_levels": x_levels,
                "median_y_levels": median_y_levels,
                "median_x_levels": median_x_levels
            }

            self._update_progress(60)

            self.level_combo.clear()
            
            for i, (a, b) in enumerate(y_levels):
                level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                self.level_combo.addItem(level_text)
                self.level_combo.setItemData(self.level_combo.count() - 1, QColor(0, 0, 255), Qt.ForegroundRole)
            
            for i, (a, b) in enumerate(x_levels):
                level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                self.level_combo.addItem(level_text)
                self.level_combo.setItemData(self.level_combo.count() - 1, QColor(0, 128, 0), Qt.ForegroundRole)
            
            if hasattr(self, 'has_cavities') and self.has_cavities:
                for i, (a, b) in enumerate(median_y_levels):
                    level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                    self.level_combo.addItem(level_text)
                    self.level_combo.setItemData(self.level_combo.count() - 1, QColor(238, 130, 238), Qt.ForegroundRole)
                    
                for i, (a, b) in enumerate(median_x_levels):
                    level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                    self.level_combo.addItem(level_text)
                    self.level_combo.setItemData(self.level_combo.count() - 1, QColor(255, 165, 0), Qt.ForegroundRole)

            self._update_progress(80)

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor('black')
            self.figure.patch.set_facecolor('black')

            x, y, z = self._get_stl_points()
            ax.set_xlim(x.min(), x.max())
            ax.set_ylim(y.min(), y.max())
            ax.set_axisbelow(True)

            self.interactive_grid = InteractiveGridPlot(self)
            self.interactive_grid.ax = ax
            self.interactive_grid.line_objects.clear()

            lines_drawn = 0

            for i, (a, b) in enumerate(y_levels):
                line = ax.axhline(y=b, color='blue', linewidth=2.5, picker=True, pickradius=5, zorder=1)
                line_info = {
                    'type': 'y_level',
                    'index': i,
                    'level_text': f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}",
                    'a': a,
                    'b': b,
                    'color': 'blue'
                }
                self.interactive_grid.line_objects[line] = line_info
                lines_drawn += 1

            for i, (a, b) in enumerate(x_levels):
                line = ax.axvline(x=b, color='green', linewidth=2.5, picker=True, pickradius=5, zorder=1)
                line_info = {
                    'type': 'x_level',
                    'index': i,
                    'level_text': f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}",
                    'a': a,
                    'b': b,
                    'color': 'green'
                }
                self.interactive_grid.line_objects[line] = line_info
                lines_drawn += 1

            if hasattr(self, 'has_cavities') and self.has_cavities:
                for i, (a, b) in enumerate(median_y_levels):
                    line = ax.axhline(y=b, color='violet', linewidth=3, alpha=0.8, picker=True, pickradius=5, zorder=1)
                    line_info = {
                        'type': 'median_y',
                        'index': i,
                        'level_text': f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}",
                        'a': a,
                        'b': b,
                        'color': 'violet'
                    }
                    self.interactive_grid.line_objects[line] = line_info
                    lines_drawn += 1

                for i, (a, b) in enumerate(median_x_levels):
                    line = ax.axvline(x=b, color='orange', linewidth=3, alpha=0.8, picker=True, pickradius=5, zorder=1)
                    line_info = {
                        'type': 'median_x',
                        'index': i,
                        'level_text': f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}",
                        'a': a,
                        'b': b,
                        'color': 'orange'
                    }
                    self.interactive_grid.line_objects[line] = line_info
                    lines_drawn += 1

            ax.scatter(x_coords, y_coords, color="red", s=60, edgecolors='white', 
                    linewidths=1.5, label="Barycentres de plots", zorder=5)

            self.canvas.mpl_connect('motion_notify_event', self.interactive_grid.on_hover)
            self.canvas.mpl_connect('button_press_event', self.interactive_grid.on_click)

            ax.set_title("Grille détectée", fontsize=14, fontweight="bold", color="white")
            ax.set_xlabel("X (μm)", fontsize=12, color="white")
            ax.set_ylabel("Y (μm)", fontsize=12, color="white")
            ax.tick_params(colors="white")

            legend_elements = [
                Line2D([0], [0], color="red", marker="o", linestyle="", markersize=10,
                    markeredgecolor='white', label="Barycentres de plots"),
                Line2D([0], [0], color="blue", linestyle="-", linewidth=2.5, label="Niveaux Y (bleu)"),
                Line2D([0], [0], color="green", linestyle="-", linewidth=2.5, label="Niveaux X (vert)"),
            ]
            
            if hasattr(self, 'has_cavities') and self.has_cavities:
                if median_y_levels:
                    legend_elements.append(
                        Line2D([0], [0], color="violet", linestyle="-", linewidth=3, label="Médianes Y")
                    )
                if median_x_levels:
                    legend_elements.append(
                        Line2D([0], [0], color="orange", linestyle="-", linewidth=3, label="Médianes X")
                    )

            legend = ax.legend(handles=legend_elements, loc="upper right", framealpha=0.9)
            for text in legend.get_texts():
                text.set_color("black")

            self.canvas.draw()
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))

            total_lines = len(y_levels) + len(x_levels) + len(median_y_levels) + len(median_x_levels)
            median_text = ""
            if hasattr(self, 'has_cavities') and self.has_cavities and (median_y_levels or median_x_levels):
                median_text = f", {len(median_y_levels)} médianes Y, {len(median_x_levels)} médianes X"

            self.statusBar().showMessage(f"{len(y_levels)} niveaux Y, {len(x_levels)} niveaux X{median_text} détectés")

        except Exception as e:
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            print(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def view_signal(self):
        """Afficher le signal sans filtre"""
        try:
            if self.points is None or len(self.points) == 0:
                self.statusBar().showMessage("Veuillez d'abord charger les données STL !")
                return

            level_text = self.level_combo.currentText()

            mode, a, b = self._parse_level_text(level_text)

            axis_values, z_signal, axis_label = self._generate_signal_data(mode, a, b)

            if len(z_signal) > 5:

                z_signal, axis_values = self.detect_edge_artifacts(z_signal, axis_values)

            self.figure.clear()
            ax = self.figure.add_subplot(111)

            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            if "médiane" in level_text.lower():
                if "médiane Y" in level_text:
                    line_color = "violet"
                else:  # médiane X
                    line_color = "orange"
            else:
                if mode == "Y":
                    line_color = "blue"
                else:  # mode == "X"
                    line_color = "green"

            ax.plot(axis_values, z_signal, color=line_color, linewidth=2.0, alpha=0.9)

            ax.grid(True, linestyle='-', alpha=0.15, color='lightgray')

            if len(axis_values) > 1:
                axis_range = axis_values.max() - axis_values.min()
                z_range = z_signal.max() - z_signal.min()
                
                ax.set_xlim(axis_values.min() - axis_range*0.02, 
                        axis_values.max() + axis_range*0.02)
                
                if z_range > 0:
                    ax.set_ylim(z_signal.min() - z_range*0.1, 
                            z_signal.max() + z_range*0.1)

            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')

            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            if mode == "Y":
                equation_title = f"Signal : Y = {a:.2f}X + {b:.2f}"
            else:
                equation_title = f"Signal : X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(equation_title, fontsize=14, fontweight='bold', color=line_color)

            self.figure.tight_layout(pad=1.0)

            self.canvas.draw()
            
            self.statusBar().showMessage(f"Signal affiché pour {equation_title}")
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def apply_filter(self):
        """Appliquer un filtre gaussien robuste sur le signal"""
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()
        if not selected_level or not hasattr(self, "points") or self.points is None:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:

            mode, a, b = self._parse_level_text(selected_level)

            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)

            if len(axis_values) == 0:
                self.statusBar().showMessage("Aucune donnée trouvée après le binning")
                return

            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)

            original_signal, axis_values = self.detect_edge_artifacts(original_signal, axis_values)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)

            self.figure.clear()
            ax = self.figure.add_subplot(111)

            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(
                axis_values,
                original_signal,
                "b-",
                linewidth=2.0,
                alpha=0.7,
                label="Signal original",
            )

            ax.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=2.0,
                alpha=0.9,
                label=f"Signal filtré (σ=1.5)",
            )

            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold')

            if mode == "Y":
                title = f"Signal filtré pour Y = {a:.2f}X + {b:.2f}"
            elif mode == "X":
                title = f"Signal filtré pour X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(title, fontsize=14, fontweight="bold")

            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.3)

            if len(axis_values) > 1:
                axis_range = axis_values.max() - axis_values.min()
                z_range = original_signal.max() - original_signal.min()
                
                ax.set_xlim(axis_values.min() - axis_range*0.02, 
                        axis_values.max() + axis_range*0.02)
                
                if z_range > 0:
                    ax.set_ylim(original_signal.min() - z_range*0.1, 
                            original_signal.max() + z_range*0.1)

            self.figure.tight_layout()
            self.canvas.draw()
            self.statusBar().showMessage(f"Filtre robuste gaussien appliqué avec succès")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def analyze_periodicity(self):
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()
        if not selected_level or not hasattr(self, "points") or self.points is None:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            mode, a, b = self._parse_level_text(selected_level)

            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)

            if len(axis_values) == 0:
                self.statusBar().showMessage("Aucune donnée trouvée après le binning")
                return

            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)

            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)

            if len(filtered_signal) < 4:
                self.statusBar().showMessage("Pas assez de points pour l'analyse FFT")
                return

            N = len(filtered_signal)
            T = axis_values[1] - axis_values[0] if len(axis_values) > 1 else 1.0
            yf = fft(filtered_signal)
            freqs = fftfreq(N, d=T)
            magnitude = np.abs(yf)

            positive_mask = freqs > 0
            positive_freqs = freqs[positive_mask]
            positive_magnitude = magnitude[positive_mask]

            if len(positive_magnitude) == 0:
                self.statusBar().showMessage("Aucune fréquence positive trouvée")
                return

            dominant_freq_idx = np.argmax(positive_magnitude)
            dominant_freq = positive_freqs[dominant_freq_idx]
            period = 1 / dominant_freq if dominant_freq > 0 else float("inf")

            signal_length = axis_values[-1] - axis_values[0]
            num_plots = int(signal_length / period) if period > 0 and period < signal_length else 1

            self.figure.clear()

            ax1 = self.figure.add_subplot(211)
            ax1.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            ax1.plot(
                axis_values,
                filtered_signal,
                "r-",
                linewidth=2.0,
                alpha=0.9,
                label="Signal filtré",
            )
            ax1.set_title(
                "Signal filtré (domaine temporel)", fontsize=14, fontweight="bold"
            )
            ax1.set_xlabel(axis_label, fontsize=12)
            ax1.set_ylabel("Z (µm)", fontsize=12)
            ax1.legend()
            ax1.grid(True, linestyle="--", alpha=0.5)

            if period < signal_length and period > 0:
                current_pos = axis_values[0]
                marker_count = 0
                while current_pos < axis_values[-1] and marker_count < 20: 
                    ax1.axvline(x=current_pos, color="green", alpha=0.3, linestyle='--')
                    current_pos += period
                    marker_count += 1

            ax2 = self.figure.add_subplot(212)
            ax2.set_facecolor('white')
            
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

            periodicity_info = f"Analyse de périodicité :\n"
            periodicity_info += f"Fréquence dominante : {dominant_freq:.4f} Hz\n"
            periodicity_info += f"Période : {period:.4f} µm\n"
            periodicity_info += f"Longueur du signal : {signal_length:.4f} µm\n"
            periodicity_info += f"Plots estimés : {num_plots}"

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

            self.last_periodicity = period 
            self.last_num_plots = num_plots

            self.statusBar().showMessage(
                f"Fréquence dominante : {dominant_freq:.4f} Hz, Période : {period:.4f} µm, Plots : {num_plots}"
            )

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()

    def _calculate_heights_for_level(self, level_text, mode, a, b):
        try:
            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)
            
            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=signal_std * 0.2, distance=len(filtered_signal) // 25)
            
            if len(valleys) < 3:
                sorted_indices = np.argsort(filtered_signal)
                num_baseline_points = max(3, int(len(filtered_signal) * 0.25))
                valleys = sorted_indices[:num_baseline_points]
            
            valley_x = axis_values[valleys]
            valley_z = filtered_signal[valleys]
            
            from sklearn.linear_model import RANSACRegressor
            try:
                ransac = RANSACRegressor(random_state=42, residual_threshold=signal_std)
                ransac.fit(valley_x.reshape(-1, 1), valley_z)
                regression_line = lambda x: ransac.predict(x.reshape(-1, 1))
            except:
                coefficients = np.polyfit(valley_x, valley_z, 1)
                regression_line = np.poly1d(coefficients)
            
            heights = []
            for peak in peaks:
                x_peak = axis_values[peak]
                z_peak = filtered_signal[peak]
                baseline = regression_line(np.array([x_peak]))[0] if hasattr(regression_line(np.array([x_peak])), '__len__') else regression_line(x_peak)
                height = z_peak - baseline
                heights.append(height)
            
            return heights
        except:
            return []

    def _calculate_distances_for_level(self, level_text, mode, a, b):
        try:
            axis_values, original_signal, _ = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)
            
            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=signal_std * 0.3, distance=len(filtered_signal) // 30)
            
            if len(valleys) > 1:
                valley_x = axis_values[valleys]
                valley_z = filtered_signal[valleys]
                baseline_coefficients = np.polyfit(valley_x, valley_z, 1)
            else:
                baseline_coefficients = np.polyfit(axis_values, filtered_signal, 1)
            
            baseline_regression = np.poly1d(baseline_coefficients)
            
            peak_base_points = []
            for peak_idx in peaks:
                peak_x = axis_values[peak_idx]
                peak_z = filtered_signal[peak_idx]
                baseline_z = baseline_regression(peak_x)
                
                height_above_baseline = peak_z - baseline_z
                threshold_height = baseline_z + height_above_baseline * 0.25
                
                left_base_x = axis_values[peak_idx]
                for j in range(peak_idx - 1, max(0, peak_idx - 80), -1):
                    if filtered_signal[j] <= threshold_height:
                        if j + 1 < len(filtered_signal):
                            y1, y2 = filtered_signal[j], filtered_signal[j + 1]
                            x1, x2 = axis_values[j], axis_values[j + 1]
                            if abs(y2 - y1) > 1e-10:
                                t = (threshold_height - y1) / (y2 - y1)
                                left_base_x = x1 + t * (x2 - x1)
                        break
                
                right_base_x = axis_values[peak_idx]
                for j in range(peak_idx + 1, min(len(filtered_signal), peak_idx + 80)):
                    if filtered_signal[j] <= threshold_height:
                        if j > 0:
                            y1, y2 = filtered_signal[j - 1], filtered_signal[j]
                            x1, x2 = axis_values[j - 1], axis_values[j]
                            if abs(y2 - y1) > 1e-10:
                                t = (threshold_height - y1) / (y2 - y1)
                                right_base_x = x1 + t * (x2 - x1)
                        break
                
                peak_base_points.append({'right_base_x': right_base_x, 'left_base_x': left_base_x})
            
            distances = []
            for i in range(len(peak_base_points) - 1):
                current_peak = peak_base_points[i]
                next_peak = peak_base_points[i + 1]
                distance = abs(next_peak['left_base_x'] - current_peak['right_base_x'])
                distances.append(distance)
            
            return distances
        except:
            return []

    def _calculate_widths_for_level(self, level_text, mode, a, b):
        try:
            axis_values, original_signal, _ = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)
            
            widths = []
            for peak_idx in peaks:
                peak_height = filtered_signal[peak_idx]
                width_threshold = peak_height * 0.987
                
                left_position = axis_values[0]
                right_position = axis_values[-1]
                
                for j in range(peak_idx, 0, -1):
                    if filtered_signal[j] < width_threshold:
                        if j + 1 < len(filtered_signal):
                            y1, y2 = filtered_signal[j], filtered_signal[j + 1]
                            x1, x2 = axis_values[j], axis_values[j + 1]
                            if abs(y2 - y1) > 1e-10:
                                t = (width_threshold - y1) / (y2 - y1)
                                left_position = x1 + t * (x2 - x1)
                        break
                
                for j in range(peak_idx, len(filtered_signal) - 1):
                    if filtered_signal[j] < width_threshold:
                        if j > 0:
                            y1, y2 = filtered_signal[j - 1], filtered_signal[j]
                            x1, x2 = axis_values[j - 1], axis_values[j]
                            if abs(y2 - y1) > 1e-10:
                                t = (width_threshold - y1) / (y2 - y1)
                                right_position = x1 + t * (x2 - x1)
                        break
                
                width = abs(right_position - left_position)
                if 1.0 <= width <= 100.0:
                    widths.append(width)
            
            return widths
        except:
            return []

    def _calculate_angles_for_level(self, level_text, mode, a, b):
        try:
            axis_values, original_signal, _ = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            candidate_peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)
            
            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=signal_std * 0.1, distance=len(filtered_signal) // 40)
            
            if len(valleys) < 3:
                sorted_indices = np.argsort(filtered_signal)
                num_baseline_points = max(5, int(len(filtered_signal) * 0.3))
                valleys = sorted_indices[:num_baseline_points]
            
            valley_x = axis_values[valleys]
            valley_z = filtered_signal[valleys]
            
            from sklearn.linear_model import RANSACRegressor, LinearRegression
            try:
                ransac = RANSACRegressor(random_state=42, residual_threshold=signal_std*0.5)
                ransac.fit(valley_x.reshape(-1, 1), valley_z)
                baseline_slope = ransac.estimator_.coef_[0]
                baseline_intercept = ransac.estimator_.intercept_
            except:
                coefficients = np.polyfit(valley_x, valley_z, 1)
                baseline_slope = coefficients[0]
                baseline_intercept = coefficients[1]
            
            angles = []
            for peak_idx in candidate_peaks:
                peak_pos = axis_values[peak_idx]
                peak_height = filtered_signal[peak_idx]
                baseline_at_peak = baseline_slope * peak_pos + baseline_intercept
                peak_prominence = peak_height - baseline_at_peak
                
                if peak_prominence < signal_std * 0.1:
                    continue
                
                left_boundary, right_boundary = self.find_peak_boundaries(filtered_signal, peak_idx, baseline_at_peak, peak_prominence)
                
                left_slope_points = self.find_left_slope_points(filtered_signal, axis_values, peak_idx, left_boundary, baseline_at_peak, peak_prominence)
                
                if len(left_slope_points) >= 2:
                    left_x = axis_values[left_slope_points]
                    left_y = filtered_signal[left_slope_points]
                    
                    regressor = LinearRegression()
                    regressor.fit(left_x.reshape(-1, 1), left_y)
                    left_slope = regressor.coef_[0]
                    
                    if left_slope > 0.01:
                        interior_angle_degrees = np.degrees(np.arctan(1.0 / abs(left_slope)))
                        if 30.0 <= interior_angle_degrees <= 75.0:
                            angles.append(interior_angle_degrees)
                
                right_slope_points = self.find_right_slope_points(filtered_signal, axis_values, peak_idx, right_boundary, baseline_at_peak, peak_prominence)
                
                if len(right_slope_points) >= 2:
                    right_x = axis_values[right_slope_points]
                    right_y = filtered_signal[right_slope_points]
                    
                    regressor = LinearRegression()
                    regressor.fit(right_x.reshape(-1, 1), right_y)
                    right_slope = regressor.coef_[0]
                    
                    if right_slope < -0.01:
                        interior_angle_degrees = np.degrees(np.arctan(1.0 / abs(right_slope)))
                        if 30.0 <= interior_angle_degrees <= 75.0:
                            angles.append(interior_angle_degrees)
            
            return angles
        except:
            return []

    def calculate_heights(self):
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()

        if not selected_level or not hasattr(self, "points") or self.points is None or len(self.points) == 0:
            self.statusBar().showMessage("Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux.")
            return

        try:
            self._update_progress(0)
            mode, a, b = self._parse_level_text(selected_level)
            self._update_progress(20)
            
            peak_heights = self._calculate_heights_for_level(selected_level, mode, a, b)
            self.stored_heights[selected_level] = peak_heights
            
            if not peak_heights:
                self.statusBar().showMessage("Aucun pic valide détecté")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                return

            self._update_progress(50)
            
            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)
            
            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=signal_std * 0.2, distance=len(filtered_signal) // 25)
            
            if len(valleys) < 3:
                sorted_indices = np.argsort(filtered_signal)
                num_baseline_points = max(3, int(len(filtered_signal) * 0.25))
                valleys = sorted_indices[:num_baseline_points]
            
            valley_x = axis_values[valleys]
            valley_z = filtered_signal[valleys]
            
            from sklearn.linear_model import RANSACRegressor
            try:
                ransac = RANSACRegressor(random_state=42, residual_threshold=signal_std)
                ransac.fit(valley_x.reshape(-1, 1), valley_z)
                regression_line = lambda x: ransac.predict(x.reshape(-1, 1))
            except:
                coefficients = np.polyfit(valley_x, valley_z, 1)
                regression_line = np.poly1d(coefficients)
            
            self._update_progress(80)

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(axis_values, filtered_signal, "r-", linewidth=2.0, alpha=0.9, label=f"Signal filtré (σ=1.5)")
            ax.scatter(axis_values[peaks], filtered_signal[peaks], color="blue", s=50, label="Pics détectés", zorder=5)

            baseline_values = [regression_line(np.array([x]))[0] if hasattr(regression_line(np.array([x])), '__len__') else regression_line(x) for x in axis_values]
            ax.plot(axis_values, baseline_values, "g--", linewidth=2, label="Ligne de régression")

            for peak, height in zip(peaks, peak_heights):
                ax.annotate(
                    f"{height:.2f}μm",
                    (axis_values[peak], filtered_signal[peak]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=9,
                    color="blue",
                    weight="bold"
                )

            ax.grid(True, linestyle="--", alpha=0.3)

            if len(axis_values) > 1:
                z_range = filtered_signal.max() - filtered_signal.min()
                if z_range > 0:
                    ax.set_ylim(filtered_signal.min() - z_range*0.1, filtered_signal.max() + z_range*0.15)

            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')
            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            if mode == "Y":
                title = f"Hauteurs des pics pour Y = {a:.2f}X + {b:.2f}"
            elif mode == "X":
                title = f"Hauteurs des pics pour X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(title, fontsize=14, fontweight='bold', color="red")
            ax.legend()
            self.figure.tight_layout(pad=1.0)
            self.canvas.draw()
            
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))

            self.statusBar().showMessage(f"{len(peak_heights)} pics détectés. Hauteur moyenne : {np.mean(peak_heights):.2f} μm")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            import traceback
            traceback.print_exc()

    def calculate_distances(self):
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()
        
        if not selected_level or not hasattr(self, "points") or self.points is None or len(self.points) == 0:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            mode, a, b = self._parse_level_text(selected_level)
            
            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)

            if len(axis_values) == 0:
                self.statusBar().showMessage("Aucune donnée trouvée")
                return
            
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)

            if len(peaks) < 2:
                self.statusBar().showMessage("Pas assez de pics trouvés pour calculer les distances")
                return

            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, prominence=signal_std * 0.3, distance=len(filtered_signal) // 30)

            if len(valleys) > 1:
                valley_x = axis_values[valleys]
                valley_z = filtered_signal[valleys]
                baseline_coefficients = np.polyfit(valley_x, valley_z, 1)
            else:
                baseline_coefficients = np.polyfit(axis_values, filtered_signal, 1)

            baseline_regression = np.poly1d(baseline_coefficients)

            peak_base_points = []
            
            for i, peak_idx in enumerate(peaks):
                peak_x = axis_values[peak_idx]
                peak_z = filtered_signal[peak_idx]
                baseline_z = baseline_regression(peak_x)
                
                height_above_baseline = peak_z - baseline_z

                threshold_height = baseline_z + height_above_baseline * 0.25  

                left_base_x = axis_values[peak_idx]
                left_base_z = threshold_height
                for j in range(peak_idx - 1, max(0, peak_idx - 80), -1):
                    if filtered_signal[j] <= threshold_height:
                        if j + 1 < len(filtered_signal):
                            y1, y2 = filtered_signal[j], filtered_signal[j + 1]
                            x1, x2 = axis_values[j], axis_values[j + 1]
                            if abs(y2 - y1) > 1e-10:
                                t = (threshold_height - y1) / (y2 - y1)
                                left_base_x = x1 + t * (x2 - x1)
                                left_base_z = threshold_height
                            else:
                                left_base_x = x1
                                left_base_z = y1
                        else:
                            left_base_x = axis_values[j]
                            left_base_z = filtered_signal[j]
                        break

                right_base_x = axis_values[peak_idx]
                right_base_z = threshold_height
                for j in range(peak_idx + 1, min(len(filtered_signal), peak_idx + 80)):
                    if filtered_signal[j] <= threshold_height:
                        if j > 0:
                            y1, y2 = filtered_signal[j - 1], filtered_signal[j]
                            x1, x2 = axis_values[j - 1], axis_values[j]
                            if abs(y2 - y1) > 1e-10:
                                t = (threshold_height - y1) / (y2 - y1)
                                right_base_x = x1 + t * (x2 - x1)
                                right_base_z = threshold_height
                            else:
                                right_base_x = x1
                                right_base_z = y1
                        else:
                            right_base_x = axis_values[j]
                            right_base_z = filtered_signal[j]
                        break

                peak_base_points.append({
                    'peak_idx': peak_idx,
                    'peak_x': peak_x,
                    'peak_z': peak_z,
                    'left_base_x': left_base_x,   
                    'right_base_x': right_base_x,  
                    'left_base_z': left_base_z,
                    'right_base_z': right_base_z,
                    'threshold_height': threshold_height
                })

            distances = []
            for i in range(len(peak_base_points) - 1):
                current_peak = peak_base_points[i]
                next_peak = peak_base_points[i + 1]

                distance = abs(next_peak['left_base_x'] - current_peak['right_base_x'])
                
                distances.append({
                    "peak_pair": (i, i + 1),
                    "distance": distance,
                    "start_point": current_peak['right_base_x'],
                    "end_point": next_peak['left_base_x'],
                    "start_z": current_peak['right_base_z'],
                    "end_z": next_peak['left_base_z']
                })

            self.detected_distances = distances

            distance_values = [d['distance'] for d in distances]
            selected_level = self.level_combo.currentText()
            self.stored_distances[selected_level] = distance_values

            self.figure.clear()
            ax = self.figure.add_subplot(111)

            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(axis_values, filtered_signal, color='red', linewidth=2.0, alpha=0.9, label=f"Signal filtré (σ=1.5)")

            ax.plot(
                axis_values,
                baseline_regression(axis_values),
                "g--",
                linewidth=2,
                label="Régression linéaire",
            )

            ax.scatter(
                axis_values[peaks],
                filtered_signal[peaks],
                color="blue",
                s=80,
                label="Pics",
                zorder=5
            )

            for peak_info in peak_base_points:
                ax.scatter(peak_info['left_base_x'], peak_info['left_base_z'], 
                        color='red', s=60, zorder=4, marker='s', edgecolor='black', linewidth=1)
                ax.scatter(peak_info['right_base_x'], peak_info['right_base_z'], 
                        color='red', s=60, zorder=4, marker='s', edgecolor='black', linewidth=1)

            for i, dist_info in enumerate(distances):
                start_x = dist_info["start_point"]
                end_x = dist_info["end_point"]

                precise_distance = abs(end_x - start_x)

                if precise_distance > 0.1:
                    mid_x = (start_x + end_x) / 2.0
                    regression_y = baseline_regression(mid_x)

                    label_y = regression_y - (filtered_signal.max() - filtered_signal.min()) * 0.05

                    ax.text(
                        mid_x, label_y,
                        f'{precise_distance:.2f}μm',
                        ha="center",
                        va="top",
                        fontsize=8,
                        color="blue",
                        fontweight="normal"
                    )

            ax.grid(True, linestyle='-', alpha=0.15, color='lightgray')

            if len(axis_values) > 1:
                axis_range = axis_values.max() - axis_values.min()
                ax.set_xlim(axis_values.min() - axis_range*0.02, 
                        axis_values.max() + axis_range*0.02)

            if len(axis_values) > 1:
                z_range = filtered_signal.max() - filtered_signal.min()
                
                if z_range > 0:
                    ax.set_ylim(filtered_signal.min() - z_range*0.1, 
                            filtered_signal.max() + z_range*0.15)

            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')

            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            if mode == "Y":
                equation_title = f"Calcul de la distance pour Y = {a:.2f}X + {b:.2f}"
            else:
                equation_title = f"Calcul de la distance pour X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(equation_title, fontsize=14, fontweight='bold', color='red')

            ax.legend()

            self.canvas.draw()

            self.statusBar().showMessage(
                f"Calculé {len(distances)} distances entre pics. Distance moyenne : {np.mean([d['distance'] for d in distances]):.3f} μm"
                if distances
                else "Aucune distance calculée."
            )

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()
            
    def calculate_widths(self):
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()
        
        if not selected_level or not hasattr(self, "points") or self.points is None or len(self.points) == 0:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            self._update_progress(0, "Calcul des largeurs: %p%")
            mode, a, b = self._parse_level_text(selected_level)
            self._update_progress(20)

            widths = self._calculate_widths_for_level(selected_level, mode, a, b)
            self.stored_widths[selected_level] = widths
            
            if not widths:
                self.statusBar().showMessage("Aucun pic trouvé pour calculer la largeur")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                return

            self._update_progress(50)

            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)
            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)

            self._update_progress(90)

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(axis_values, filtered_signal, color='red', linewidth=2.0, alpha=0.9, label="Signal filtré")
            ax.scatter(axis_values[peaks], filtered_signal[peaks], color="blue", s=60, label="Pics", zorder=5)

            for i, width in enumerate(widths):
                if i < len(peaks):
                    peak_idx = peaks[i]
                    peak_height = filtered_signal[peak_idx]
                    
                    ax.text(
                        axis_values[peak_idx],
                        peak_height + (filtered_signal.max() - filtered_signal.min()) * 0.05,
                        f"{width:.2f} μm",
                        ha="center",
                        fontsize=10,
                        color="orange",
                        fontweight="bold",
                        bbox=dict(facecolor="white", alpha=0.8, pad=2, edgecolor="orange"),
                    )

            ax.grid(True, linestyle='-', alpha=0.15, color='lightgray')

            if len(axis_values) > 1:
                z_range = filtered_signal.max() - filtered_signal.min()
                
                if z_range > 0:
                    ax.set_ylim(filtered_signal.min() - z_range*0.1, 
                            filtered_signal.max() + z_range*0.15)

            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')
            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            if mode == "Y":
                equation_title = f"Calcul des largeurs pour Y = {a:.2f}X + {b:.2f}"
            else:
                equation_title = f"Calcul des largeurs pour X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(equation_title, fontsize=14, fontweight='bold', color='red')
            ax.legend()
            self.figure.tight_layout(pad=1.0)
            self.canvas.draw()
            
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))

            self.statusBar().showMessage(
                f"Calculé {len(widths)} largeurs au sommet. Largeur moyenne : {np.mean(widths):.2f} μm"
            )

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            import traceback
            traceback.print_exc()

    def calculate_angles(self):
        self.reset_viz_label_on_other_actions()
        selected_level = self.level_combo.currentText()
        if not selected_level or self.points is None or len(self.points) == 0:
            self.statusBar().showMessage(
                "Aucun niveau sélectionné. Veuillez d'abord détecter les niveaux."
            )
            return

        try:
            mode, a, b = self._parse_level_text(selected_level)
            
            axis_values, original_signal, axis_label = self._generate_signal_data(mode, a, b)

            if len(axis_values) == 0:
                self.statusBar().showMessage("Aucune donnée trouvée après le binning")
                return

            filtered_signal = gaussian_filter1d(original_signal, sigma=1.5)
            filtered_signal, axis_values = self.detect_edge_artifacts(filtered_signal, axis_values)
            candidate_peaks = self._detect_peaks_in_signal(filtered_signal, axis_values)

            if len(candidate_peaks) < 1:
                self.statusBar().showMessage(f"Aucun pic détecté. Signal : min={np.min(filtered_signal):.1f}, max={np.max(filtered_signal):.1f}, mean={np.mean(filtered_signal):.1f}")
                return

            signal_std = np.std(filtered_signal)
            inverted_signal = -filtered_signal
            valleys, _ = find_peaks(inverted_signal, 
                                prominence=signal_std * 0.1,
                                distance=len(filtered_signal) // 40)
            
            if len(valleys) < 3:
                sorted_indices = np.argsort(filtered_signal)
                num_baseline_points = max(5, int(len(filtered_signal) * 0.3))
                valleys = sorted_indices[:num_baseline_points]

            valley_x = axis_values[valleys]
            valley_z = filtered_signal[valleys]
            
            from sklearn.linear_model import RANSACRegressor, LinearRegression
            try:
                ransac = RANSACRegressor(random_state=42, residual_threshold=signal_std*0.5)
                ransac.fit(valley_x.reshape(-1, 1), valley_z)
                baseline_slope = ransac.estimator_.coef_[0]
                baseline_intercept = ransac.estimator_.intercept_
            except:
                coefficients = np.polyfit(valley_x, valley_z, 1)
                baseline_slope = coefficients[0]
                baseline_intercept = coefficients[1]

            slopes_list = []
            
            if not hasattr(self, 'angles_data'):
                self.angles_data = []

            for i, peak_idx in enumerate(candidate_peaks):
                peak_pos = axis_values[peak_idx]
                peak_height = filtered_signal[peak_idx]
                baseline_at_peak = baseline_slope * peak_pos + baseline_intercept
                peak_prominence = peak_height - baseline_at_peak

                if peak_prominence < signal_std * 0.1:
                    continue

                left_boundary, right_boundary = self.find_peak_boundaries(
                    filtered_signal, peak_idx, baseline_at_peak, peak_prominence
                )

                left_slope_points = self.find_left_slope_points(
                    filtered_signal, axis_values, peak_idx, left_boundary, 
                    baseline_at_peak, peak_prominence
                )
                
                if len(left_slope_points) >= 2: 
                    left_x = axis_values[left_slope_points]
                    left_y = filtered_signal[left_slope_points]
                    
                    regressor = LinearRegression()
                    regressor.fit(left_x.reshape(-1, 1), left_y)
                    left_slope = regressor.coef_[0]
                    left_intercept = regressor.intercept_
                    
                    if left_slope > 0.01:  
                        slopes_list.append((left_slope, left_intercept, left_x, left_y, i, 'montant'))

                right_slope_points = self.find_right_slope_points(
                    filtered_signal, axis_values, peak_idx, right_boundary,
                    baseline_at_peak, peak_prominence
                )
                
                if len(right_slope_points) >= 2:  
                    right_x = axis_values[right_slope_points]
                    right_y = filtered_signal[right_slope_points]
                    
                    regressor = LinearRegression()
                    regressor.fit(right_x.reshape(-1, 1), right_y)
                    right_slope = regressor.coef_[0]
                    right_intercept = regressor.intercept_
                    
                    if right_slope < -0.01: 
                        slopes_list.append((right_slope, right_intercept, right_x, right_y, i, 'descendant'))

            if len(slopes_list) == 0:
                self.statusBar().showMessage(f"Aucune pente valide détectée parmi {len(candidate_peaks)} pics. Essayez d'ajuster les paramètres.")
                return

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            ax.set_facecolor('white')
            self.figure.patch.set_facecolor('white')
            
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.plot(
                axis_values,
                filtered_signal,
                color='red',
                linewidth=2.0,
                alpha=0.9,
                label=f"Signal filtré (σ=1.5)",
            )

            ax.scatter(
                axis_values[candidate_peaks],
                filtered_signal[candidate_peaks],
                color="blue",
                s=50,
                label="Pics détectés",
                zorder=5
            )

            baseline_values = baseline_slope * axis_values + baseline_intercept
            ax.plot(
                axis_values,
                baseline_values,
                "g--",
                linewidth=2,
                label="Ligne de régression",
            )

            colors = ["orange", "purple", "brown", "pink", "gray", "cyan", "magenta", "darkblue"]
            
            valid_angles_count = 0
            for i, (slope, intercept, segment_x, segment_y, peak_index, side_type) in enumerate(slopes_list):
                color = colors[i % len(colors)]

                interior_angle_degrees = np.degrees(np.arctan(1.0 / abs(slope)))
                
                if 30.0 <= interior_angle_degrees <= 75.0:
                    valid_angles_count += 1

                    line_y = slope * segment_x + intercept
                    ax.plot(segment_x, line_y, color=color, linewidth=3, alpha=0.9)

                    self.angles_data.append({
                        "level": selected_level, 
                        "plot": peak_index + 1, 
                        "side": side_type,
                        "angle": interior_angle_degrees
                    })

                    selected_level = self.level_combo.currentText()
                    valid_angles = [entry["angle"] for entry in self.angles_data 
                                if entry["level"] == selected_level and 30.0 <= entry["angle"] <= 75.0]
                    self.stored_angles[selected_level] = valid_angles

                    mid_x = (segment_x[0] + segment_x[-1]) / 2
                    mid_y = (segment_y[0] + segment_y[-1]) / 2

                    if side_type == 'montant':
                        ha_align = 'center'
                        va_align = 'bottom'
                        y_offset = 2
                    else:
                        ha_align = 'center'
                        va_align = 'top' 
                        y_offset = -2

                    ax.text(
                        mid_x,
                        mid_y + y_offset,
                        f"{interior_angle_degrees:.1f}°",
                        ha=ha_align,
                        va=va_align,
                        fontsize=9,
                        color=color,
                        fontweight="bold",
                        bbox=dict(
                            facecolor="white", 
                            alpha=0.9, 
                            pad=2, 
                            edgecolor=color,
                            boxstyle="round,pad=0.2"
                        )
                    )

            ax.grid(True, linestyle='-', alpha=0.15, color='lightgray')
            
            if len(axis_values) > 1:
                axis_range = axis_values.max() - axis_values.min()
                z_range = filtered_signal.max() - filtered_signal.min()
                
                ax.set_xlim(axis_values.min() - axis_range*0.02, 
                        axis_values.max() + axis_range*0.02)
                
                if z_range > 0:
                    ax.set_ylim(filtered_signal.min() - z_range*0.1, 
                            filtered_signal.max() + z_range*0.15)
            
            ax.tick_params(axis='both', which='major', labelsize=11, colors='black')
            ax.set_xlabel(axis_label, fontsize=12, fontweight='bold', color='black')
            ax.set_ylabel("Z (µm)", fontsize=12, fontweight='bold', color='black')

            if mode == "Y":
                equation_title = f"Calcul d'angles pour Y = {a:.2f}X + {b:.2f}"
            else:
                equation_title = f"Calcul d'angles pour X = {a:.2f}Y + {b:.2f}"
            
            ax.set_title(equation_title, fontsize=14, fontweight='bold', color='red')
            ax.legend()
            self.figure.tight_layout(pad=1.0)
            self.canvas.draw()

            valid_angles = [entry["angle"] for entry in self.angles_data 
                        if entry["level"] == selected_level and 30.0 <= entry["angle"] <= 75.0]
            
            if valid_angles:
                mean_angle = np.mean(valid_angles)
                std_angle = np.std(valid_angles)
                self.statusBar().showMessage(f"Détecté {valid_angles_count} angles. Angle moyen : {mean_angle:.2f}° ± {std_angle:.2f}°")
            else:
                total_slopes = len(slopes_list)
                self.statusBar().showMessage(f"Trouvé {total_slopes} pentes, mais aucune avec angle intérieur valide (30-75°)")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            import traceback
            traceback.print_exc()
    
    def find_peak_boundaries(self, signal, peak_idx, baseline, prominence):
        try:
            gradient = np.gradient(signal)
            slope_threshold = prominence * 0.05 

            left_boundary = 0
            for i in range(peak_idx, max(0, peak_idx - 50), -1):
                if abs(gradient[i]) < slope_threshold or signal[i] <= baseline + prominence * 0.1:
                    left_boundary = i
                    break

            right_boundary = len(signal) - 1
            for i in range(peak_idx, min(len(signal), peak_idx + 50)):
                if abs(gradient[i]) < slope_threshold or signal[i] <= baseline + prominence * 0.1:
                    right_boundary = i
                    break
            
            return left_boundary, right_boundary
            
        except Exception as e:
            left_boundary = max(0, peak_idx - 20)
            right_boundary = min(len(signal) - 1, peak_idx + 20)
            return left_boundary, right_boundary

    def find_left_slope_points(self, signal, axis_values, peak_idx, left_boundary, baseline, prominence):
        try:
            search_region = range(left_boundary, peak_idx)
            
            if len(search_region) < 2:
                search_region = range(max(0, peak_idx - 20), peak_idx)

            min_height = baseline + prominence * 0.4
            max_height = baseline + prominence * 0.9
            
            good_points = []
            for i in search_region:
                if min_height <= signal[i] <= max_height:
                    good_points.append(i)
            
            if len(good_points) >= 2:
                return good_points[-min(8, len(good_points)):]

            min_height = baseline + prominence * 0.3
            max_height = baseline + prominence * 0.8
            
            fallback_points = []
            for i in search_region:
                if min_height <= signal[i] <= max_height:
                    fallback_points.append(i)
            
            if len(fallback_points) >= 2:
                return fallback_points[-min(8, len(fallback_points)):]

            final = []
            for i in search_region:
                if signal[i] > baseline + prominence * 0.2:
                    final.append(i)
            
            if len(final) >= 2:
                return final[-min(6, len(final)):]

            return list(search_region[-min(5, len(search_region)):])
                
        except Exception as e:
            return list(range(max(0, peak_idx - 10), peak_idx))

    def find_right_slope_points(self, signal, axis_values, peak_idx, right_boundary, baseline, prominence):
        try:
            search_region = range(peak_idx + 1, right_boundary + 1)
            
            if len(search_region) < 2:
                search_region = range(peak_idx + 1, min(len(signal), peak_idx + 21))

            min_height = baseline + prominence * 0.4
            max_height = baseline + prominence * 0.9
            
            good_points = []
            for i in search_region:
                if min_height <= signal[i] <= max_height:
                    good_points.append(i)
            
            if len(good_points) >= 2:
                return good_points[:min(8, len(good_points))]

            min_height = baseline + prominence * 0.3
            max_height = baseline + prominence * 0.8
            
            fallback_points = []
            for i in search_region:
                if min_height <= signal[i] <= max_height:
                    fallback_points.append(i)
            
            if len(fallback_points) >= 2:
                return fallback_points[:min(8, len(fallback_points))]

            final = []
            for i in search_region:
                if signal[i] > baseline + prominence * 0.2:
                    final.append(i)
            
            if len(final) >= 2:
                return final[:min(6, len(final))]

            return list(search_region[:min(5, len(search_region))])
                
        except Exception as e:
            return list(range(peak_idx + 1, min(len(signal), peak_idx + 11)))

    def detect_edge_artifacts(self, signal, axis):
        """Détecter et supprimer les artefacts de bord des signaux"""
        if len(signal) < 20:
            return signal, axis  

        for check_length in [5, 10, 20, 30]:  
            if check_length >= len(signal):
                continue
                
            end_segment = signal[-check_length:]
            main_signal = signal[:-check_length]
            
            if len(main_signal) < 10:
                continue

            main_mean = np.mean(main_signal)
            main_std = np.std(main_signal)
            end_mean = np.mean(end_segment)
            end_min = np.min(end_segment)

            dramatic_drop = (end_min < main_mean - 3 * main_std)  
            significant_decline = (end_mean < main_mean - 1.5 * main_std) 

            end_diff = np.diff(end_segment)
            declining_points = np.sum(end_diff < 0) if len(end_diff) > 0 else 0
            mostly_declining = (declining_points > len(end_diff) * 0.6) if len(end_diff) > 0 else False

            is_artifact = dramatic_drop or significant_decline or mostly_declining
            
            if is_artifact:

                trim_point = len(signal) - check_length

                for i in range(len(signal) - 1, max(0, len(signal) - check_length * 2), -1):
                    if i < len(main_signal) and signal[i] > main_mean - main_std:
                        trim_point = i + 1
                        break
                return signal[:trim_point], axis[:trim_point]

        last_quarter_start = int(len(signal) * 0.75)
        if last_quarter_start < len(signal) - 5:
            for i in range(last_quarter_start, len(signal) - 2):
                drop = signal[i] - signal[i + 1]
                if drop > 2 * np.std(signal):
                    return signal[:i+1], axis[:i+1]

        return signal, axis
    
    def show_all_heights(self):
            if not hasattr(self, 'detected_levels') or not self.detected_levels:
                self.statusBar().showMessage("Aucun niveau détecté. Veuillez d'abord détecter les niveaux de grille.")
                return

            try:
                self._update_progress(0)
                all_heights_data = []

                for i, (a, b) in enumerate(self.detected_levels.get("y_levels", [])):
                    level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_heights:
                        self.stored_heights[level_text] = self._calculate_heights_for_level(level_text, "Y", a, b)
                    
                    for height in self.stored_heights[level_text]:
                        all_heights_data.append({
                            'type_niveau': 'Niveau Y',
                            'nom_niveau': f"Y{i+1}",
                            'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                            'hauteur': height
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("median_y_levels", [])):
                    level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_heights:
                        self.stored_heights[level_text] = self._calculate_heights_for_level(level_text, "Y", a, b)
                    
                    for height in self.stored_heights[level_text]:
                        all_heights_data.append({
                            'type_niveau': 'Y Médian',
                            'nom_niveau': f"MY{i+1}",
                            'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                            'hauteur': height
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("x_levels", [])):
                    level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_heights:
                        self.stored_heights[level_text] = self._calculate_heights_for_level(level_text, "X", a, b)
                    
                    for height in self.stored_heights[level_text]:
                        all_heights_data.append({
                            'type_niveau': 'Niveau X',
                            'nom_niveau': f"X{i+1}",
                            'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                            'hauteur': height
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("median_x_levels", [])):
                    level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_heights:
                        self.stored_heights[level_text] = self._calculate_heights_for_level(level_text, "X", a, b)
                    
                    for height in self.stored_heights[level_text]:
                        all_heights_data.append({
                            'type_niveau': 'X Médian',
                            'nom_niveau': f"MX{i+1}",
                            'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                            'hauteur': height
                        })

                if not all_heights_data:
                    self.statusBar().showMessage("Aucune hauteur calculée.")
                    self._update_progress(100)
                    QTimer.singleShot(1000, lambda: self._update_progress(0))
                    return

                self._show_measurement_dialog(
                    "Résumé des Hauteurs de Pics", 
                    all_heights_data, 
                    ["Type de Niveau", "Niveau", "Équation", "Hauteur (μm)"],
                    "hauteurs",
                    "toutes_les_hauteurs.xlsx"
                )
                
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))

                heights = [data["hauteur"] for data in all_heights_data]
                stats_by_type = {}
                for data in all_heights_data:
                    level_type = data["type_niveau"]
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(data["hauteur"])

                self.statusBar().showMessage(f"Affiché les hauteurs de tous les {len(stats_by_type)} types de niveau ({len(heights)} mesures totales)")

            except Exception as e:
                self.statusBar().showMessage(f"Erreur : {str(e)}")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                import traceback
                traceback.print_exc()

    def show_all_distances(self):
            if not hasattr(self, 'detected_levels') or not self.detected_levels:
                self.statusBar().showMessage("Aucun niveau détecté. Veuillez d'abord détecter les niveaux de grille.")
                return

            try:
                self._update_progress(0)
                all_distances_data = []

                for i, (a, b) in enumerate(self.detected_levels.get("y_levels", [])):
                    level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_distances:
                        self.stored_distances[level_text] = self._calculate_distances_for_level(level_text, "Y", a, b)
                    
                    for j, distance in enumerate(self.stored_distances[level_text]):
                        all_distances_data.append({
                            'type_niveau': 'Niveau Y',
                            'nom_niveau': f"Y{i+1}",
                            'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                            'paire_pics': f"P{j+1} → P{j+2}",
                            'distance': distance
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("median_y_levels", [])):
                    level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_distances:
                        self.stored_distances[level_text] = self._calculate_distances_for_level(level_text, "Y", a, b)
                    
                    for j, distance in enumerate(self.stored_distances[level_text]):
                        all_distances_data.append({
                            'type_niveau': 'Y Médian',
                            'nom_niveau': f"MY{i+1}",
                            'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                            'paire_pics': f"P{j+1} → P{j+2}",
                            'distance': distance
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("x_levels", [])):
                    level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_distances:
                        self.stored_distances[level_text] = self._calculate_distances_for_level(level_text, "X", a, b)
                    
                    for j, distance in enumerate(self.stored_distances[level_text]):
                        all_distances_data.append({
                            'type_niveau': 'Niveau X',
                            'nom_niveau': f"X{i+1}",
                            'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                            'paire_pics': f"P{j+1} → P{j+2}",
                            'distance': distance
                        })

                for i, (a, b) in enumerate(self.detected_levels.get("median_x_levels", [])):
                    level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                    if level_text not in self.stored_distances:
                        self.stored_distances[level_text] = self._calculate_distances_for_level(level_text, "X", a, b)
                    
                    for j, distance in enumerate(self.stored_distances[level_text]):
                        all_distances_data.append({
                            'type_niveau': 'X Médian',
                            'nom_niveau': f"MX{i+1}",
                            'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                            'paire_pics': f"P{j+1} → P{j+2}",
                            'distance': distance
                        })

                if not all_distances_data:
                    self.statusBar().showMessage("Aucune distance calculée.")
                    self._update_progress(100)
                    QTimer.singleShot(1000, lambda: self._update_progress(0))
                    return

                self._show_measurement_dialog(
                    "Résumé des Distances de Plots", 
                    all_distances_data, 
                    ["Type de Niveau", "Niveau", "Équation", "Pics", "Distance (μm)"],
                    "distances",
                    "toutes_les_distances.xlsx"
                )

                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))

                distances = [data["distance"] for data in all_distances_data]
                stats_by_type = {}
                for data in all_distances_data:
                    level_type = data["type_niveau"]
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(data["distance"])

                self.statusBar().showMessage(f"Affiché les distances de tous les {len(stats_by_type)} types de niveau ({len(distances)} mesures totales)")

            except Exception as e:
                self.statusBar().showMessage(f"Erreur : {str(e)}")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                import traceback
                traceback.print_exc()

    def show_all_widths(self):
        if not hasattr(self, 'detected_levels') or not self.detected_levels:
            self.statusBar().showMessage("Aucun niveau détecté. Veuillez d'abord détecter les niveaux de grille.")
            return

        try:
            self._update_progress(0, " %p%")
            all_widths_data = []

            for i, (a, b) in enumerate(self.detected_levels.get("y_levels", [])):
                level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_widths:
                    self.stored_widths[level_text] = self._calculate_widths_for_level(level_text, "Y", a, b)
                
                for j, width in enumerate(self.stored_widths[level_text]):
                    all_widths_data.append({
                        'type_niveau': 'Niveau Y',
                        'nom_niveau': f"Y{i+1}",
                        'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                        'numero_pic': f"P{j+1}",
                        'largeur': width
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("median_y_levels", [])):
                level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_widths:
                    self.stored_widths[level_text] = self._calculate_widths_for_level(level_text, "Y", a, b)
                
                for j, width in enumerate(self.stored_widths[level_text]):
                    all_widths_data.append({
                        'type_niveau': 'Y Médian',
                        'nom_niveau': f"MY{i+1}",
                        'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                        'numero_pic': f"P{j+1}",
                        'largeur': width
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("x_levels", [])):
                level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_widths:
                    self.stored_widths[level_text] = self._calculate_widths_for_level(level_text, "X", a, b)
                
                for j, width in enumerate(self.stored_widths[level_text]):
                    all_widths_data.append({
                        'type_niveau': 'Niveau X',
                        'nom_niveau': f"X{i+1}",
                        'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                        'numero_pic': f"P{j+1}",
                        'largeur': width
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("median_x_levels", [])):
                level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_widths:
                    self.stored_widths[level_text] = self._calculate_widths_for_level(level_text, "X", a, b)
                
                for j, width in enumerate(self.stored_widths[level_text]):
                    all_widths_data.append({
                        'type_niveau': 'X Médian',
                        'nom_niveau': f"MX{i+1}",
                        'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                        'numero_pic': f"P{j+1}",
                        'largeur': width
                    })

            if not all_widths_data:
                self.statusBar().showMessage("Aucune largeur calculée.")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                return

            self._show_measurement_dialog(
                "Résumé des Largeurs de Plots", 
                all_widths_data, 
                ["Type de Niveau", "Niveau", "Équation", "Pic", "Largeur (μm)"],
                "largeurs",
                "toutes_les_largeurs.xlsx"
            )

            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))

            widths = [data["largeur"] for data in all_widths_data]
            stats_by_type = {}
            for data in all_widths_data:
                level_type = data["type_niveau"]
                if level_type not in stats_by_type:
                    stats_by_type[level_type] = []
                stats_by_type[level_type].append(data["largeur"])

            self.statusBar().showMessage(f"Affiché les largeurs de tous les {len(stats_by_type)} types de niveau ({len(widths)} mesures totales)")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            import traceback
            traceback.print_exc()

    def show_all_angles(self):
        if not hasattr(self, 'detected_levels') or not self.detected_levels:
            self.statusBar().showMessage("Aucun niveau détecté. Veuillez d'abord détecter les niveaux de grille.")
            return

        try:
            self._update_progress(0, " %p%")
            all_angles_data = []

            for i, (a, b) in enumerate(self.detected_levels.get("y_levels", [])):
                level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_angles:
                    self.stored_angles[level_text] = self._calculate_angles_for_level(level_text, "Y", a, b)
                
                for j, angle in enumerate(self.stored_angles[level_text]):
                    all_angles_data.append({
                        'type_niveau': 'Niveau Y',
                        'nom_niveau': f"Y{i+1}",
                        'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                        'numero_pente': f"Pente {j+1}",
                        'angle': angle
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("median_y_levels", [])):
                level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_angles:
                    self.stored_angles[level_text] = self._calculate_angles_for_level(level_text, "Y", a, b)
                
                for j, angle in enumerate(self.stored_angles[level_text]):
                    all_angles_data.append({
                        'type_niveau': 'Y Médian',
                        'nom_niveau': f"MY{i+1}",
                        'equation_niveau': f"Y = {a:.2f}X + {b:.2f}",
                        'numero_pente': f"Pente {j+1}",
                        'angle': angle
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("x_levels", [])):
                level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_angles:
                    self.stored_angles[level_text] = self._calculate_angles_for_level(level_text, "X", a, b)
                
                for j, angle in enumerate(self.stored_angles[level_text]):
                    all_angles_data.append({
                        'type_niveau': 'Niveau X',
                        'nom_niveau': f"X{i+1}",
                        'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                        'numero_pente': f"Pente {j+1}",
                        'angle': angle
                    })

            for i, (a, b) in enumerate(self.detected_levels.get("median_x_levels", [])):
                level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                if level_text not in self.stored_angles:
                    self.stored_angles[level_text] = self._calculate_angles_for_level(level_text, "X", a, b)
                
                for j, angle in enumerate(self.stored_angles[level_text]):
                    all_angles_data.append({
                        'type_niveau': 'X Médian',
                        'nom_niveau': f"MX{i+1}",
                        'equation_niveau': f"X = {a:.2f}Y + {b:.2f}",
                        'numero_pente': f"Pente {j+1}",
                        'angle': angle
                    })

            if not all_angles_data:
                self.statusBar().showMessage("Aucun angle calculé.")
                self._update_progress(100)
                QTimer.singleShot(1000, lambda: self._update_progress(0))
                return

            self._show_measurement_dialog(
                "Résumé des Angles de Pentes", 
                all_angles_data, 
                ["Type de Niveau", "Niveau", "Équation", "Pente", "Angle (°)"],
                "angles",
                "tous_les_angles.xlsx"
            )

            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))

            angles = [data["angle"] for data in all_angles_data]
            stats_by_type = {}
            for data in all_angles_data:
                level_type = data["type_niveau"]
                if level_type not in stats_by_type:
                    stats_by_type[level_type] = []
                stats_by_type[level_type].append(data["angle"])

            self.statusBar().showMessage(f"Affiché les angles de tous les {len(stats_by_type)} types de niveau ({len(angles)} mesures)")

        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            self._update_progress(100)
            QTimer.singleShot(1000, lambda: self._update_progress(0))
            import traceback
            traceback.print_exc()

    def _add_angles_statistics_to_excel(self, ws, table, start_row, stats_font, stats_fill, border):
        angles_data = []
        stats_by_type = {}
    
        for row in range(table.rowCount()):
            type_item = table.item(row, 0)
            angle_item = table.item(row, 4)
        
            if type_item and angle_item:
                level_type = type_item.text()
                try:
                    angle = float(angle_item.text())
                    angles_data.append(angle)
                
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(angle)
                except:
                    continue
    
        if not angles_data:
            return

        ws.cell(row=start_row, column=1, value="STATISTIQUES GLOBALES").font = Font(bold=True, size=14)
        start_row += 2

        type_counts = {k: len(v) for k, v in stats_by_type.items()}
        counts_text = " | ".join([f"{k}: {v}" for k, v in type_counts.items()])
     
        global_stats = [
            ("Total des Mesures :", len(angles_data)),
            ("Moyenne Globale :", f"{np.mean(angles_data):.2f}°"),
            ("Min Global :", f"{np.min(angles_data):.2f}°"),
            ("Max Global :", f"{np.max(angles_data):.2f}°"),
            ("Écart-Type :", f"{np.std(angles_data):.2f}°"),
            ("Comptes par Type :", counts_text)
        ]

        row_offset = 0
        for i, (stat_name, stat_value) in enumerate(global_stats[:-1]):
            if i < 3:  
                ws.cell(row=start_row + row_offset, column=1, value=stat_name).font = stats_font
                ws.cell(row=start_row + row_offset, column=2, value=stat_value).font = stats_font
                ws.cell(row=start_row + row_offset, column=1).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=2).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=1).border = border
                ws.cell(row=start_row + row_offset, column=2).border = border
                row_offset += 1
            else: 
                ws.cell(row=start_row + (i-3), column=4, value=stat_name).font = stats_font
                ws.cell(row=start_row + (i-3), column=5, value=stat_value).font = stats_font
                ws.cell(row=start_row + (i-3), column=4).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=5).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=4).border = border
                ws.cell(row=start_row + (i-3), column=5).border = border

        ws.cell(row=start_row + 3, column=1, value="Comptes par Type :").font = stats_font
        ws.cell(row=start_row + 3, column=2, value=counts_text).font = stats_font
        ws.cell(row=start_row + 3, column=1).fill = stats_fill
        ws.cell(row=start_row + 3, column=2).fill = stats_fill
        ws.cell(row=start_row + 3, column=1).border = border
        ws.cell(row=start_row + 3, column=2).border = border
        
        start_row += 6

        ws.cell(row=start_row, column=1, value="STATISTIQUES PAR TYPE DE NIVEAU").font = Font(bold=True, size=14)
        start_row += 2

        for level_type, type_angles in stats_by_type.items():
            ws.cell(row=start_row, column=1, value=f"{level_type}:").font = stats_font
            ws.cell(row=start_row, column=1).fill = stats_fill
            ws.cell(row=start_row, column=1).border = border

            ws.cell(row=start_row, column=2, value=f"Compte : {len(type_angles)}").font = stats_font
            ws.cell(row=start_row, column=2).border = border

            ws.cell(row=start_row, column=3, value=f"Moyenne : {np.mean(type_angles):.2f}°").font = stats_font
            ws.cell(row=start_row, column=3).border = border

            ws.cell(row=start_row, column=4, value=f"Écart-Type : {np.std(type_angles):.2f}°").font = stats_font
            ws.cell(row=start_row, column=4).border = border
            
            start_row += 1

    def export_table_to_excel(self, table, default_filename):
        default_filename = default_filename.replace('.csv', '.xlsx')
        
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Sauvegarder les données", default_filename, "Fichiers Excel (*.xlsx)"
        )

        if file_name:
            try:
                from openpyxl import Workbook
                from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

                wb = Workbook()
                ws = wb.active
                ws.title = "Données"

                header_font = Font(bold=True, color="FFFFFF")
                header_fill = PatternFill(start_color="4a86e8", end_color="4a86e8", fill_type="solid")
                stats_font = Font(bold=True, color="2c3e50")
                stats_fill = PatternFill(start_color="f0f0f0", end_color="f0f0f0", fill_type="solid")
                border = Border(left=Side(style='thin'), right=Side(style='thin'), 
                               top=Side(style='thin'), bottom=Side(style='thin'))

                headers = []
                for col in range(table.columnCount()):
                    header_item = table.horizontalHeaderItem(col)
                    if header_item:
                        headers.append(header_item.text())
                    else:
                        headers.append(f"Colonne {col + 1}")

                for col_idx, header in enumerate(headers, 1):
                    cell = ws.cell(row=1, column=col_idx, value=header)
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = Alignment(horizontal="center")
                    cell.border = border

                for row in range(table.rowCount()):
                    for col in range(table.columnCount()):
                        item = table.item(row, col)
                        if item:
                            cell_value = item.text()
                            try:
                                if '.' in cell_value:
                                    cell_value = float(cell_value.replace(',', '.'))
                                elif cell_value.isdigit():
                                    cell_value = int(cell_value)
                            except:
                                pass  
                            
                            cell = ws.cell(row=row + 2, column=col + 1, value=cell_value)
                            cell.border = border
                        else:
                            cell = ws.cell(row=row + 2, column=col + 1, value="")
                            cell.border = border

                data_start_row = table.rowCount() + 4

                if "hauteurs" in default_filename.lower():
                    self._add_heights_statistics_to_excel(ws, table, data_start_row, stats_font, stats_fill, border)
                elif "distances" in default_filename.lower():
                    self._add_distances_statistics_to_excel(ws, table, data_start_row, stats_font, stats_fill, border)
                elif "largeurs" in default_filename.lower():
                    self._add_widths_statistics_to_excel(ws, table, data_start_row, stats_font, stats_fill, border)
                elif "angles" in default_filename.lower():
                    self._add_angles_statistics_to_excel(ws, table, data_start_row, stats_font, stats_fill, border)

                for column in ws.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    ws.column_dimensions[column_letter].width = adjusted_width

                wb.save(file_name)
                
                self.statusBar().showMessage(f"Données et statistiques exportées vers {file_name}")
                
            except ImportError:
                QMessageBox.warning(
                    self, "Export Excel", 
                    "Le module openpyxl est requis pour l'export Excel.\n"
                    "Export en CSV à la place."
                )
                csv_filename = file_name.replace('.xlsx', '.csv')
                self.export_table_to_csv(table, csv_filename)
                
            except Exception as e:
                QMessageBox.critical(
                    self, "Erreur d'exportation", f"Erreur lors de l'exportation des données : {str(e)}"
                )

    def _add_heights_statistics_to_excel(self, ws, table, start_row, stats_font, stats_fill, border):
        heights_data = []
        stats_by_type = {}
        
        for row in range(table.rowCount()):
            type_item = table.item(row, 0)
            height_item = table.item(row, 3) 
            
            if type_item and height_item:
                level_type = type_item.text()
                try:
                    height = float(height_item.text())
                    heights_data.append(height)
                    
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(height)
                except:
                    continue
        
        if not heights_data:
            return

        ws.cell(row=start_row, column=1, value="STATISTIQUES GLOBALES").font = Font(bold=True, size=14)
        start_row += 2

        type_counts = {k: len(v) for k, v in stats_by_type.items()}
        counts_text = " | ".join([f"{k}: {v}" for k, v in type_counts.items()])

        global_stats = [
            ("Total des Mesures :", len(heights_data)),
            ("Moyenne Globale :", f"{np.mean(heights_data):.4f} μm"),
            ("Min Global :", f"{np.min(heights_data):.4f} μm"),
            ("Max Global :", f"{np.max(heights_data):.4f} μm"),
            ("Écart-Type :", f"{np.std(heights_data):.4f} μm"),
            ("Comptes par Type :", counts_text)
        ]

        row_offset = 0
        for i, (stat_name, stat_value) in enumerate(global_stats[:-1]):  
            if i < 3: 
                ws.cell(row=start_row + row_offset, column=1, value=stat_name).font = stats_font
                ws.cell(row=start_row + row_offset, column=2, value=stat_value).font = stats_font
                ws.cell(row=start_row + row_offset, column=1).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=2).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=1).border = border
                ws.cell(row=start_row + row_offset, column=2).border = border
                row_offset += 1
            else:  
                ws.cell(row=start_row + (i-3), column=4, value=stat_name).font = stats_font
                ws.cell(row=start_row + (i-3), column=5, value=stat_value).font = stats_font
                ws.cell(row=start_row + (i-3), column=4).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=5).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=4).border = border
                ws.cell(row=start_row + (i-3), column=5).border = border

        ws.cell(row=start_row + 3, column=1, value="Comptes par Type :").font = stats_font
        ws.cell(row=start_row + 3, column=2, value=counts_text).font = stats_font
        ws.cell(row=start_row + 3, column=1).fill = stats_fill
        ws.cell(row=start_row + 3, column=2).fill = stats_fill
        ws.cell(row=start_row + 3, column=1).border = border
        ws.cell(row=start_row + 3, column=2).border = border
        
        start_row += 6

        ws.cell(row=start_row, column=1, value="STATISTIQUES PAR TYPE DE NIVEAU").font = Font(bold=True, size=14)
        start_row += 2

        for level_type, type_heights in stats_by_type.items():
            ws.cell(row=start_row, column=1, value=f"{level_type}:").font = stats_font
            ws.cell(row=start_row, column=1).fill = stats_fill
            ws.cell(row=start_row, column=1).border = border

            ws.cell(row=start_row, column=2, value=f"Compte : {len(type_heights)}").font = stats_font
            ws.cell(row=start_row, column=2).border = border

            ws.cell(row=start_row, column=3, value=f"Moyenne : {np.mean(type_heights):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=3).border = border

            ws.cell(row=start_row, column=4, value=f"Écart-Type : {np.std(type_heights):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=4).border = border
            
            start_row += 1

    def _add_distances_statistics_to_excel(self, ws, table, start_row, stats_font, stats_fill, border):
        distances_data = []
        stats_by_type = {}
        
        for row in range(table.rowCount()):
            type_item = table.item(row, 0)
            distance_item = table.item(row, 4)
            
            if type_item and distance_item:
                level_type = type_item.text()
                try:
                    distance = float(distance_item.text())
                    distances_data.append(distance)
                    
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(distance)
                except:
                    continue
        
        if not distances_data:
            return

        ws.cell(row=start_row, column=1, value="STATISTIQUES GLOBALES").font = Font(bold=True, size=14)
        start_row += 2

        type_counts = {k: len(v) for k, v in stats_by_type.items()}
        counts_text = " | ".join([f"{k}: {v}" for k, v in type_counts.items()])

        global_stats = [
            ("Total des Mesures :", len(distances_data)),
            ("Moyenne Globale :", f"{np.mean(distances_data):.4f} μm"),
            ("Min Global :", f"{np.min(distances_data):.4f} μm"),
            ("Max Global :", f"{np.max(distances_data):.4f} μm"),
            ("Écart-Type :", f"{np.std(distances_data):.4f} μm"),
            ("Comptes par Type :", counts_text)
        ]

        row_offset = 0
        for i, (stat_name, stat_value) in enumerate(global_stats[:-1]): 
            if i < 3:  
                ws.cell(row=start_row + row_offset, column=1, value=stat_name).font = stats_font
                ws.cell(row=start_row + row_offset, column=2, value=stat_value).font = stats_font
                ws.cell(row=start_row + row_offset, column=1).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=2).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=1).border = border
                ws.cell(row=start_row + row_offset, column=2).border = border
                row_offset += 1
            else:  
                ws.cell(row=start_row + (i-3), column=4, value=stat_name).font = stats_font
                ws.cell(row=start_row + (i-3), column=5, value=stat_value).font = stats_font
                ws.cell(row=start_row + (i-3), column=4).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=5).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=4).border = border
                ws.cell(row=start_row + (i-3), column=5).border = border

        ws.cell(row=start_row + 3, column=1, value="Comptes par Type :").font = stats_font
        ws.cell(row=start_row + 3, column=2, value=counts_text).font = stats_font
        ws.cell(row=start_row + 3, column=1).fill = stats_fill
        ws.cell(row=start_row + 3, column=2).fill = stats_fill
        ws.cell(row=start_row + 3, column=1).border = border
        ws.cell(row=start_row + 3, column=2).border = border
        
        start_row += 6

        ws.cell(row=start_row, column=1, value="STATISTIQUES PAR TYPE DE NIVEAU").font = Font(bold=True, size=14)
        start_row += 2

        for level_type, type_distances in stats_by_type.items():
            ws.cell(row=start_row, column=1, value=f"{level_type}:").font = stats_font
            ws.cell(row=start_row, column=1).fill = stats_fill
            ws.cell(row=start_row, column=1).border = border

            ws.cell(row=start_row, column=2, value=f"Compte : {len(type_distances)}").font = stats_font
            ws.cell(row=start_row, column=2).border = border

            ws.cell(row=start_row, column=3, value=f"Moyenne : {np.mean(type_distances):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=3).border = border

            ws.cell(row=start_row, column=4, value=f"Écart-Type : {np.std(type_distances):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=4).border = border
            
            start_row += 1

    def _add_widths_statistics_to_excel(self, ws, table, start_row, stats_font, stats_fill, border):
        widths_data = []
        stats_by_type = {}
        
        for row in range(table.rowCount()):
            type_item = table.item(row, 0)
            width_item = table.item(row, 4) 
            
            if type_item and width_item:
                level_type = type_item.text()
                try:
                    width = float(width_item.text())
                    widths_data.append(width)
                    
                    if level_type not in stats_by_type:
                        stats_by_type[level_type] = []
                    stats_by_type[level_type].append(width)
                except:
                    continue
        
        if not widths_data:
            return

        ws.cell(row=start_row, column=1, value="STATISTIQUES GLOBALES").font = Font(bold=True, size=14)
        start_row += 2

        type_counts = {k: len(v) for k, v in stats_by_type.items()}
        counts_text = " | ".join([f"{k}: {v}" for k, v in type_counts.items()])

        global_stats = [
            ("Total des Mesures :", len(widths_data)),
            ("Moyenne Globale :", f"{np.mean(widths_data):.4f} μm"),
            ("Min Global :", f"{np.min(widths_data):.4f} μm"),
            ("Max Global :", f"{np.max(widths_data):.4f} μm"),
            ("Écart-Type :", f"{np.std(widths_data):.4f} μm"),
            ("Comptes par Type :", counts_text)
        ]

        row_offset = 0
        for i, (stat_name, stat_value) in enumerate(global_stats[:-1]):  
            if i < 3: 
                ws.cell(row=start_row + row_offset, column=1, value=stat_name).font = stats_font
                ws.cell(row=start_row + row_offset, column=2, value=stat_value).font = stats_font
                ws.cell(row=start_row + row_offset, column=1).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=2).fill = stats_fill
                ws.cell(row=start_row + row_offset, column=1).border = border
                ws.cell(row=start_row + row_offset, column=2).border = border
                row_offset += 1
            else:  
                ws.cell(row=start_row + (i-3), column=4, value=stat_name).font = stats_font
                ws.cell(row=start_row + (i-3), column=5, value=stat_value).font = stats_font
                ws.cell(row=start_row + (i-3), column=4).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=5).fill = stats_fill
                ws.cell(row=start_row + (i-3), column=4).border = border
                ws.cell(row=start_row + (i-3), column=5).border = border

        ws.cell(row=start_row + 3, column=1, value="Comptes par Type :").font = stats_font
        ws.cell(row=start_row + 3, column=2, value=counts_text).font = stats_font
        ws.cell(row=start_row + 3, column=1).fill = stats_fill
        ws.cell(row=start_row + 3, column=2).fill = stats_fill
        ws.cell(row=start_row + 3, column=1).border = border
        ws.cell(row=start_row + 3, column=2).border = border
        
        start_row += 6

        ws.cell(row=start_row, column=1, value="STATISTIQUES PAR TYPE DE NIVEAU").font = Font(bold=True, size=14)
        start_row += 2

        for level_type, type_widths in stats_by_type.items():
            ws.cell(row=start_row, column=1, value=f"{level_type}:").font = stats_font
            ws.cell(row=start_row, column=1).fill = stats_fill
            ws.cell(row=start_row, column=1).border = border

            ws.cell(row=start_row, column=2, value=f"Compte : {len(type_widths)}").font = stats_font
            ws.cell(row=start_row, column=2).border = border

            ws.cell(row=start_row, column=3, value=f"Moyenne : {np.mean(type_widths):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=3).border = border

            ws.cell(row=start_row, column=4, value=f"Écart-Type : {np.std(type_widths):.3f}μm").font = stats_font
            ws.cell(row=start_row, column=4).border = border
            
            start_row += 1

    def _get_stl_points(self):
        if hasattr(self, 'stl_mesh') and self.stl_mesh is not None:
            vertices = self.stl_mesh.points.reshape(-1, 3)
            return vertices[:, 0] * 1000, vertices[:, 1] * 1000, vertices[:, 2] * 1000
        elif hasattr(self, 'points') and self.points is not None:
            return self.points[:, 0], self.points[:, 1], self.points[:, 2]
        return None, None, None

    def _create_standard_grid(self, x, y, grid_size=400):
        x_grid = np.linspace(x.min(), x.max(), grid_size)
        y_grid = np.linspace(y.min(), y.max(), grid_size)
        return x_grid, y_grid

    def _update_progress(self, value, text=None):
        self.progress_bar.setValue(value)
        if text:
            self.progress_bar.setFormat(text)
        else:
            self.progress_bar.setFormat("%p%")
        QApplication.processEvents()

    def _parse_level_text(self, level_text):
        if "médiane" in level_text.lower():
            if "médiane Y" in level_text:
                mode = "Y"
            elif "médiane X" in level_text:
                mode = "X"
            else:
                raise ValueError("Format de ligne médiane non reconnu")
            
            match = re.search(r'B=([-\d.]+)', level_text)
            if not match:
                raise ValueError("Impossible d'extraire la valeur B de la ligne médiane")
            a, b = 0.0, float(match.group(1))
        else:
            match = re.search(r'A=([-\d.]+).*B=([-\d.]+)', level_text)
            if not match:
                raise ValueError(f"Impossible d'analyser le niveau : {level_text}")
            a, b = float(match.group(1)), float(match.group(2))
            
            if "Ligne en Y" in level_text or "Line in Y" in level_text:
                mode = "Y"
            elif "Ligne en X" in level_text or "Line in X" in level_text:
                mode = "X"
            else:
                raise ValueError(f"Format de niveau non reconnu : {level_text}")
        
        return mode, a, b

    def _generate_signal_data(self, mode, a, b):
        if hasattr(self, 'corrected_grid') and self.corrected_grid is not None and hasattr(self, 'x_grid') and hasattr(self, 'y_grid'):
            return self._generate_signal_from_corrected_grid(mode, a, b)
        else:
            return self._generate_signal_from_stl(mode, a, b)

    def _generate_signal_from_corrected_grid(self, mode, a, b):
        corrected_grid = self.corrected_grid
        x_grid = self.x_grid
        y_grid = self.y_grid
        
        rows, cols = corrected_grid.shape
        y_coords, x_coords = np.mgrid[0:rows, 0:cols]
        y_coords = y_coords.astype(float) / (rows - 1) * (y_grid.max() - y_grid.min()) + y_grid.min()
        x_coords = x_coords.astype(float) / (cols - 1) * (x_grid.max() - x_grid.min()) + x_grid.min()
        
        if mode == "Y":
            y_idx = np.argmin(np.abs(y_grid - b))
            z_signal_raw = corrected_grid[y_idx, :]
            valid_mask = z_signal_raw > 0
            
            if np.any(valid_mask):
                x_valid = x_grid[valid_mask]
                z_valid = z_signal_raw[valid_mask]
                axis_values, original_signal = self._bin_signal_data(x_valid, z_valid, 5.0)
                axis_label = "X (µm)"
            else:
                raise ValueError("Aucun point valide trouvé sur cette ligne")
                
        else:  # mode == "X"
            x_idx = np.argmin(np.abs(x_grid - b))
            z_signal_raw = corrected_grid[:, x_idx]
            valid_mask = z_signal_raw > 0
            
            if np.any(valid_mask):
                y_valid = y_grid[valid_mask]
                z_valid = z_signal_raw[valid_mask]
                axis_values, original_signal = self._bin_signal_data(y_valid, z_valid, 5.0)
                axis_label = "Y (µm)"
            else:
                raise ValueError("Aucun point valide trouvé sur cette ligne")
        
        return axis_values, original_signal, axis_label

    def _generate_signal_from_stl(self, mode, a, b):
        x, y, z = self._get_stl_points()
        if x is None:
            raise ValueError("Aucune donnée STL disponible")
        
        tolerance = 10.0
        b_mm = b / 1000.0 if b > 1 else b
        
        if mode == "X":
            distances = np.abs(x - (a * y + b))
        elif mode == "Y":
            distances = np.abs(y - (a * x + b))
        
        mask = distances <= tolerance
        x_filtered, y_filtered, z_filtered = x[mask], y[mask], z[mask]
        
        if len(x_filtered) == 0:
            raise ValueError("Aucun point trouvé pour le niveau sélectionné")
        
        if mode == "Y":
            sorted_indices = np.argsort(x_filtered)
            sorted_coord = x_filtered[sorted_indices]
            sorted_z = z_filtered[sorted_indices]
            axis_label = "X (µm)"
        else:
            sorted_indices = np.argsort(y_filtered)
            sorted_coord = y_filtered[sorted_indices]
            sorted_z = z_filtered[sorted_indices]
            axis_label = "Y (µm)"
        
        axis_values, original_signal = self._bin_signal_data(sorted_coord, sorted_z, 5.0)
        return axis_values, original_signal, axis_label

    def _bin_signal_data(self, coord_values, z_values, bin_size):
        coord_min, coord_max = coord_values.min(), coord_values.max()
        num_bins = int((coord_max - coord_min) / bin_size) + 1
        
        bin_coords = []
        bin_z = []
        
        for i in range(num_bins):
            bin_start = coord_min + i * bin_size
            bin_end = coord_min + (i + 1) * bin_size
            
            mask = (coord_values >= bin_start) & (coord_values < bin_end)
            if np.any(mask):
                bin_values = z_values[mask]
                bin_coords.append((bin_start + bin_end) / 2)
                bin_z.append(np.mean(bin_values))
        
        return np.array(bin_coords), np.array(bin_z)

    def _detect_peaks_in_signal(self, filtered_signal, axis_values):
        signal_range = np.max(filtered_signal) - np.min(filtered_signal)
        signal_std = np.std(filtered_signal)
        signal_mean = np.mean(filtered_signal)

        initial_height = signal_mean + signal_std * 0.3
        initial_prominence = signal_std * 0.2
        initial_distance = max(3, len(filtered_signal) // 30)

        candidate_peaks, properties = find_peaks(
            filtered_signal,
            height=initial_height,
            prominence=initial_prominence,
            distance=initial_distance
        )
        
        if len(candidate_peaks) == 0:
            return np.array([])

        candidate_heights = filtered_signal[candidate_peaks]
        
        if len(candidate_heights) >= 3:
            sorted_heights = np.sort(candidate_heights)
            q75 = np.percentile(sorted_heights, 75)
            q25 = np.percentile(sorted_heights, 25)
            iqr = q75 - q25

            if iqr > signal_std * 0.5:
                adaptive_threshold = q75 - iqr * 0.2
            else:
                adaptive_threshold = signal_mean + signal_std * 0.4
        else:
            adaptive_threshold = signal_mean + signal_std * 0.5

        height_mask = candidate_heights >= adaptive_threshold
        filtered_peaks = candidate_peaks[height_mask]
        
        if len(filtered_peaks) > 1:
            final_heights = filtered_signal[filtered_peaks]
            max_height = np.max(final_heights)
            min_relative_height = max_height * 0.15
            relative_mask = final_heights >= min_relative_height
            return filtered_peaks[relative_mask]
        else:
            return filtered_peaks

    def _show_measurement_dialog(self, title, data, headers, measurement_type, export_filename):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setGeometry(200, 150, 900, 600)
        dialog.setStyleSheet("""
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
            QGroupBox {
                font-weight: bold;
                border: 2px solid #d0d0d0;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
        """)

        layout = QVBoxLayout(dialog)

        header = QLabel(title + " - Tous les Niveaux Détectés")
        header.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.setRowCount(len(data))
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)

        for i, item_data in enumerate(data):
            for j, header in enumerate(headers):
                if header == "Type de Niveau":
                    value = item_data["type_niveau"]
                elif header == "Niveau":
                    value = item_data["nom_niveau"]
                elif header == "Équation":
                    value = item_data["equation_niveau"]
                elif "Hauteur" in header:
                    value = f"{item_data['hauteur']:.4f}"
                elif "Distance" in header:
                    value = f"{item_data['distance']:.2f}"
                elif "Largeur" in header:
                    value = f"{item_data['largeur']:.4f}"
                elif "Angle" in header:
                    value = f"{item_data['angle']:.2f}"
                elif "Pics" in header:
                    value = item_data.get("paire_pics", item_data.get("numero_pic", ""))
                elif "Pente" in header:
                    value = item_data.get("numero_pente", "")
                else:
                    value = ""
                
                table.setItem(i, j, QTableWidgetItem(str(value)))

                if item_data["type_niveau"] == "Niveau Y":
                    color = QColor(0, 0, 255, 30)
                elif item_data["type_niveau"] == "Niveau X":
                    color = QColor(0, 128, 0, 30)
                elif item_data["type_niveau"] == "Y Médian":
                    color = QColor(238, 130, 238, 30)
                elif item_data["type_niveau"] == "X Médian":
                    color = QColor(255, 165, 0, 30)
                else:
                    color = QColor(128, 128, 128, 30)

                table.item(i, j).setBackground(color)

        table.resizeColumnsToContents()
        layout.addWidget(table)

        self._add_statistics_to_dialog(layout, data, measurement_type)

        button_layout = QHBoxLayout()
        
        export_btn = QPushButton("Exporter Excel")
        export_btn.clicked.connect(lambda: self.export_table_to_excel(table, export_filename))
        button_layout.addWidget(export_btn)

        close_btn = QPushButton("Fermer")
        close_btn.clicked.connect(dialog.close)
        button_layout.addWidget(close_btn)

        layout.addLayout(button_layout)
        dialog.exec_()

    def _add_statistics_to_dialog(self, layout, data, measurement_type):
        if measurement_type == "hauteurs":
            values = [item["hauteur"] for item in data]
            unit = "μm"
        elif measurement_type == "distances":
            values = [item["distance"] for item in data]
            unit = "μm"
        elif measurement_type == "largeurs":
            values = [item["largeur"] for item in data]
            unit = "μm"
        elif measurement_type == "angles":
            values = [item["angle"] for item in data]
            unit = "°"
        else:
            return

        stats_by_type = {}
        for item in data:
            level_type = item["type_niveau"]
            if level_type not in stats_by_type:
                stats_by_type[level_type] = []
            
            if measurement_type == "hauteurs":
                stats_by_type[level_type].append(item["hauteur"])
            elif measurement_type == "distances":
                stats_by_type[level_type].append(item["distance"])
            elif measurement_type == "largeurs":
                stats_by_type[level_type].append(item["largeur"])
            elif measurement_type == "angles":
                stats_by_type[level_type].append(item["angle"])

        overall_stats = QGroupBox(f"Statistiques Globales des {measurement_type.title()}")
        overall_layout = QGridLayout()

        overall_layout.addWidget(QLabel("Total des Mesures :"), 0, 0)
        overall_layout.addWidget(QLabel(f"{len(values)}"), 0, 1)

        overall_layout.addWidget(QLabel("Moyenne Globale :"), 0, 2)
        if measurement_type == "angles":
            overall_layout.addWidget(QLabel(f"{np.mean(values):.2f} {unit}"), 0, 3)
        else:
            overall_layout.addWidget(QLabel(f"{np.mean(values):.4f} {unit}"), 0, 3)

        overall_layout.addWidget(QLabel("Min Global :"), 1, 0)
        if measurement_type == "angles":
            overall_layout.addWidget(QLabel(f"{np.min(values):.2f} {unit}"), 1, 1)
        else:
            overall_layout.addWidget(QLabel(f"{np.min(values):.4f} {unit}"), 1, 1)

        overall_layout.addWidget(QLabel("Max Global :"), 1, 2)
        if measurement_type == "angles":
            overall_layout.addWidget(QLabel(f"{np.max(values):.2f} {unit}"), 1, 3)
        else:
            overall_layout.addWidget(QLabel(f"{np.max(values):.4f} {unit}"), 1, 3)

        overall_layout.addWidget(QLabel("Écart-Type :"), 2, 0)
        if measurement_type == "angles":
            overall_layout.addWidget(QLabel(f"{np.std(values):.2f} {unit}"), 2, 1)
        else:
            overall_layout.addWidget(QLabel(f"{np.std(values):.4f} {unit}"), 2, 1)

        type_counts = {k: len(v) for k, v in stats_by_type.items()}
        counts_text = " | ".join([f"{k}: {v}" for k, v in type_counts.items()])
        overall_layout.addWidget(QLabel("Comptes par Type :"), 2, 2)
        overall_layout.addWidget(QLabel(counts_text), 2, 3)

        overall_stats.setLayout(overall_layout)
        layout.addWidget(overall_stats)

        type_stats = QGroupBox(f"Statistiques des {measurement_type.title()} par Type de Niveau")
        type_layout = QGridLayout()

        row = 0
        for level_type, type_values in stats_by_type.items():
            type_layout.addWidget(QLabel(f"{level_type}:"), row, 0)
            type_layout.addWidget(QLabel(f"Compte : {len(type_values)}"), row, 1)
            if measurement_type == "angles":
                type_layout.addWidget(QLabel(f"Moyenne : {np.mean(type_values):.2f}{unit}"), row, 2)
                type_layout.addWidget(QLabel(f"Écart-Type : {np.std(type_values):.2f}{unit}"), row, 3)
            else:
                type_layout.addWidget(QLabel(f"Moyenne : {np.mean(type_values):.3f}{unit}"), row, 2)
                type_layout.addWidget(QLabel(f"Écart-Type : {np.std(type_values):.3f}{unit}"), row, 3)
            row += 1

        type_stats.setLayout(type_layout)
        layout.addWidget(type_stats)

    def export_table_to_csv(self, table, default_filename):
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save Data", default_filename, "CSV Files (*.csv)"
        )

        if file_name:
            try:
                with open(file_name, "w") as f:
                    headers = []
                    for col in range(table.columnCount()):
                        headers.append(table.horizontalHeaderItem(col).text())

                    f.write(",".join(headers) + "\n")

                    for row in range(table.rowCount()):
                        row_data = []
                        for col in range(table.columnCount()):
                            item = table.item(row, col)
                            if item:
                                row_data.append(item.text().replace(",", ";"))
                            else:
                                row_data.append("")

                        f.write(",".join(row_data) + "\n")

                self.statusBar().showMessage(f"Data exported to {file_name}")
            except Exception as e:
                QMessageBox.critical(
                    self, "Export Error", f"Error exporting data: {str(e)}"
                )

    def get_base_height_from_projection(self):
        try:
            base_height = 0

            if hasattr(self, 'corrected_grid') and self.corrected_grid is not None:
                valid_data = self.corrected_grid[self.corrected_grid > 0]
                if len(valid_data) > 0:
                    base_height = np.percentile(valid_data, 25)
                    return base_height

            if hasattr(self, 'stl_mesh') and self.stl_mesh is not None:
                vertices = self.stl_mesh.points.reshape(-1, 3)
                z_values = vertices[:, 2] * 1000 
                base_height = np.percentile(z_values, 25)
                return base_height

            if hasattr(self, 'points') and self.points is not None:
                z_values = self.points[:, 2]
                base_height = np.percentile(z_values, 25)
                return base_height

            return 250.0  
            
        except Exception as e:
            print(f"Erreur : {e}")
            return 250.0 

    def collect_all_level_averages(self):
        try:
            if not hasattr(self, 'detected_levels') or not self.detected_levels:
                print("Aucun niveau détecté disponible")
                return {}

            level_averages = {}

            for i, (a, b) in enumerate(self.detected_levels.get("y_levels", [])):
                level_text = f"Ligne en Y {i+1}: A={a:.2f}, B={b:.2f}"
                avg_data = self._get_level_averages_from_stored_data(level_text, "Y", a, b, False)
                if avg_data:
                    level_averages[level_text] = avg_data
 
            for i, (a, b) in enumerate(self.detected_levels.get("x_levels", [])):
                level_text = f"Ligne en X {i+1}: A={a:.2f}, B={b:.2f}"
                avg_data = self._get_level_averages_from_stored_data(level_text, "X", a, b, False)
                if avg_data:
                    level_averages[level_text] = avg_data

            for i, (a, b) in enumerate(self.detected_levels.get("median_y_levels", [])):
                level_text = f"Ligne médiane Y {i+1}: A={a:.2f}, B={b:.2f}"
                avg_data = self._get_level_averages_from_stored_data(level_text, "Y", a, b, True)
                if avg_data:
                    level_averages[level_text] = avg_data

            for i, (a, b) in enumerate(self.detected_levels.get("median_x_levels", [])):
                level_text = f"Ligne médiane X {i+1}: A={a:.2f}, B={b:.2f}"
                avg_data = self._get_level_averages_from_stored_data(level_text, "X", a, b, True)
                if avg_data:
                    level_averages[level_text] = avg_data
            
            return level_averages
            
        except Exception as e:
            print(f"Erreur : {e}")
            import traceback
            traceback.print_exc()
            return {}

    def _get_level_averages_from_stored_data(self, level_text, mode, a, b, is_median):
        avg_data = {'is_median': is_median}

        if level_text not in self.stored_heights:
            self.stored_heights[level_text] = self._calculate_heights_for_level(level_text, mode, a, b)
        heights = self.stored_heights[level_text]
        if heights:
            avg_data['height'] = np.mean(heights)

        if level_text not in self.stored_distances:
            self.stored_distances[level_text] = self._calculate_distances_for_level(level_text, mode, a, b)
        distances = self.stored_distances[level_text]
        if distances:
            avg_data['distance'] = np.mean(distances)

        if level_text not in self.stored_widths:
            self.stored_widths[level_text] = self._calculate_widths_for_level(level_text, mode, a, b)
        widths = self.stored_widths[level_text]
        if widths:
            avg_data['width'] = np.mean(widths)

        if level_text not in self.stored_angles:
            self.stored_angles[level_text] = self._calculate_angles_for_level(level_text, mode, a, b)
        angles = self.stored_angles[level_text]
        if angles:
            avg_data['angle'] = np.mean(angles)

        if any(key in avg_data for key in ['height', 'distance', 'width', 'angle']):
            print(f"Level {level_text}: h={avg_data.get('height', 0):.1f}, "
                f"w={avg_data.get('width', 0):.1f}, "
                f"median={avg_data['is_median']}")
            return avg_data
        
        return None

    def create_elevated_ridge_mesh(self, level_params, base_height, all_peaks_data, foundation_bounds):
        try:
            
            if not all_peaks_data:
                return []
            
            ridge_meshes = []

            ridge_height = level_params.get('height', 15.0)  
            peak_widths = [p.get('width', 80.0) for p in all_peaks_data]
            ridge_width = max(peak_widths) if peak_widths else 80.0  

            peak_positions = [(p['x_pos'], p['y_pos']) for p in all_peaks_data]
            peak_x = [p[0] for p in peak_positions]
            peak_y = [p[1] for p in peak_positions]

            unique_x = sorted(list(set(peak_x)))
            unique_y = sorted(list(set(peak_y)))

            x_min_bound, x_max_bound, y_min_bound, y_max_bound, _, _ = foundation_bounds

            for y_pos in unique_y:
                ridge_mesh = self.create_linear_ridge_mesh(
                    x_min_bound, x_max_bound, y_pos, y_pos, 
                    ridge_height, ridge_width, base_height, 'horizontal'
                )
                
                if ridge_mesh is not None:
                    ridge_meshes.append(('horizontal', ridge_mesh))

            for x_pos in unique_x:
                ridge_mesh = self.create_linear_ridge_mesh(
                    x_pos, x_pos, y_min_bound, y_max_bound,
                    ridge_height, ridge_width, base_height, 'vertical'
                )
                
                if ridge_mesh is not None:
                    ridge_meshes.append(('vertical', ridge_mesh))

            return ridge_meshes
            
        except Exception as e:
            print(f"Erreur : {e}")
            return []

    def create_linear_ridge_mesh(self, x_start, x_end, y_start, y_end, ridge_height, ridge_width, base_height, direction):
        try:

            half_width = ridge_width / 2
            ridge_top = base_height + ridge_height
            
            if direction == 'horizontal':
                points = np.array([
                    [x_start, y_start - half_width, base_height],
                    [x_end, y_start - half_width, base_height], 
                    [x_end, y_start + half_width, base_height],
                    [x_start, y_start + half_width, base_height],

                    [x_start, y_start - half_width, ridge_top],
                    [x_end, y_start - half_width, ridge_top],
                    [x_end, y_start + half_width, ridge_top], 
                    [x_start, y_start + half_width, ridge_top]
                ])
            else:
                points = np.array([
                    [x_start - half_width, y_start, base_height],
                    [x_start + half_width, y_start, base_height],
                    [x_start + half_width, y_end, base_height],
                    [x_start - half_width, y_end, base_height],

                    [x_start - half_width, y_start, ridge_top],
                    [x_start + half_width, y_start, ridge_top],
                    [x_start + half_width, y_end, ridge_top],
                    [x_start - half_width, y_end, ridge_top]
                ])

            faces = [
                4, 0, 1, 2, 3,  
                4, 4, 5, 6, 7,  
                4, 0, 4, 5, 1,  
                4, 1, 5, 6, 2,  
                4, 2, 6, 7, 3,  
                4, 3, 7, 4, 0   
            ]

            ridge_mesh = pv.PolyData(points, faces)
            return ridge_mesh
            
        except Exception as e:
            print(f"Erreur : {e}")
            return None

    def create_pyvista_peak_mesh(self, x_pos, y_pos, height, width, angle, base_height):
        try:

            angle_rad = np.deg2rad(max(45, min(angle, 75)))

            base_width = height * np.tan(np.pi/2 - angle_rad) * 2.0

            base_width = max(base_width, width * 1.2)

            half_base = base_width / 2
            half_top = width / 2

            ridge_height = 15.0 
            peak_base_level = base_height + ridge_height 
            peak_top_level = peak_base_level + height     

            points = np.array([
                [x_pos - half_base, y_pos - half_base, peak_base_level],
                [x_pos + half_base, y_pos - half_base, peak_base_level],
                [x_pos + half_base, y_pos + half_base, peak_base_level],
                [x_pos - half_base, y_pos + half_base, peak_base_level],

                [x_pos - half_top, y_pos - half_top, peak_top_level],
                [x_pos + half_top, y_pos - half_top, peak_top_level],
                [x_pos + half_top, y_pos + half_top, peak_top_level],
                [x_pos - half_top, y_pos + half_top, peak_top_level]
            ])
            
            faces = [
                4, 0, 1, 2, 3,  
                4, 4, 5, 6, 7,  
                4, 0, 4, 5, 1,  
                4, 1, 5, 6, 2,  
                4, 2, 6, 7, 3,  
                4, 3, 7, 4, 0   
            ]
            
            peak_mesh = pv.PolyData(points, faces)
            
            return peak_mesh
            
        except Exception as e:
            print(f"Erreur : {e}")
            return None

    def create_solid_base_layer(self, all_peaks_data, base_height):
        try:
            
            if not all_peaks_data:
                return None, None

            peak_x = [p['x_pos'] for p in all_peaks_data]
            peak_y = [p['y_pos'] for p in all_peaks_data]
            
            x_min, x_max = min(peak_x), max(peak_x)
            y_min, y_max = min(peak_y), max(peak_y)

            padding = 100 

            base_thickness = 30  

            foundation_top = base_height - 5  
            foundation_bottom = base_height - base_thickness

            foundation_bounds = [
                x_min - padding, x_max + padding,  
                y_min - padding, y_max + padding,  
                foundation_bottom, foundation_top  
            ]

            foundation_box = pv.Box(bounds=foundation_bounds)
            
            return foundation_box, foundation_bounds
            
        except Exception as e:
            print(f"Erreur : {e}")
            return None, None

    def setup_reconstruction_plotter(self):
        try:
            if hasattr(self, 'reconstruction_plotter'):
                try:
                    self.reconstruction_plotter.close()
                    del self.reconstruction_plotter
                except:
                    pass

            if hasattr(self, 'canvas'):
                self.canvas.hide()

            self.reconstruction_plotter = QtInteractor(self.canvas.parent())

            layout = self.canvas.parent().layout()
            if layout:
                layout.replaceWidget(self.canvas, self.reconstruction_plotter.interactor)

            self.reconstruction_plotter.show()
            return True
            
        except Exception as e:
            print(f"Erreur : {e}")
            import traceback
            traceback.print_exc()
            return False

    def create_grid_base_mesh(self, all_peaks_data, cavity_positions, base_height, cavity_depth):
        try:
            if not all_peaks_data:
                return None

            peak_x = [p['x_pos'] for p in all_peaks_data]
            peak_y = [p['y_pos'] for p in all_peaks_data]
            
            x_min, x_max = min(peak_x), max(peak_x)
            y_min, y_max = min(peak_y), max(peak_y)

            cavity_level = base_height - cavity_depth

            base_box = pv.Box(bounds=[
                x_min - 50, x_max + 50,  
                y_min - 50, y_max + 50, 
                cavity_level - 5, cavity_level + 5 
            ])
            
            return base_box
            
        except Exception as e:
            print(f"Erreur : {e}")
            return None

    def create_individual_peak_support(self, x_pos, y_pos, width, base_height, support_thickness=30):
        try:
            support_width = width * 1.2 
            half_support = support_width / 2

            support_box = pv.Box(bounds=[
                x_pos - half_support, x_pos + half_support, 
                y_pos - half_support, y_pos + half_support,  
                base_height - support_thickness, base_height  
            ])
            
            return support_box
            
        except Exception as e:
            print(f"Erreur : {e}")
            return None

    def show_3d_analysis(self):
        if not hasattr(self, 'barycenters') or not self.barycenters:
            self.statusBar().showMessage("Aucun pic détecté. Veuillez d'abord détecter les plots.")
            return

        try:
            self.update_viz_label("Reconstruction 3D")

            if not self.setup_reconstruction_plotter():
                self.statusBar().showMessage("Erreur lors de la configuration du visualiseur 3D")
                return

            base_height = self.get_base_height_from_projection()
            
            level_averages = self.collect_all_level_averages()
            
            if not level_averages:
                level_averages = {
                    "Default Level": {
                        'height': 30.0,
                        'width': 80.0,
                        'angle': 60.0,
                        'is_median': False
                    }
                }

            self.reconstruction_plotter.clear()
            self.reconstruction_plotter.remove_actor('all')

            regular_levels = {k: v for k, v in level_averages.items() if not v.get('is_median', False)}
            median_levels = {k: v for k, v in level_averages.items() if v.get('is_median', False)}
            
            print(f"Niveaux réguliers : {len(regular_levels)}, Niveaux médians : {len(median_levels)}")

            if regular_levels:
                peaks_per_level = len(self.barycenters) // len(regular_levels)
                if peaks_per_level == 0:
                    peaks_per_level = 1
            else:
                peaks_per_level = len(self.barycenters)
            
            all_peaks_data = []
            mesh_count = 0

            foundation_mesh, foundation_bounds = self.create_solid_base_layer(
                [{'x_pos': pos[0] if isinstance(pos, tuple) else pos[0], 
                  'y_pos': pos[1] if isinstance(pos, tuple) else pos[1]} for pos in self.barycenters],
                base_height
            )
            
            if foundation_mesh is not None and foundation_bounds is not None:
                try:
                    self.reconstruction_plotter.add_mesh(
                        foundation_mesh,
                        name="foundation",
                        color='darkgray',
                        opacity=0.7,
                        lighting=False
                    )
                except Exception as e:
                    print("")
            else:
                peak_x = [pos[0] if isinstance(pos, tuple) else pos[0] for pos in self.barycenters]
                peak_y = [pos[1] if isinstance(pos, tuple) else pos[1] for pos in self.barycenters]
                foundation_bounds = [
                    min(peak_x) - 100, max(peak_x) + 100,
                    min(peak_y) - 100, max(peak_y) + 100,
                    base_height - 30, base_height - 5
                ]

            for i, (level_name, level_params) in enumerate(regular_levels.items()):
                height = level_params.get('height', 30.0)
                width = level_params.get('width', 80.0)
                angle = level_params.get('angle', 60.0)
                
                start_idx = i * peaks_per_level
                end_idx = min((i + 1) * peaks_per_level, len(self.barycenters))
                
                if i == len(regular_levels) - 1:
                    end_idx = len(self.barycenters)
                
                level_peaks = self.barycenters[start_idx:end_idx]
                
                for pos in level_peaks:
                    if isinstance(pos, tuple):
                        x_pos, y_pos = pos
                    else:
                        x_pos, y_pos = pos[0], pos[1]
                    
                    all_peaks_data.append({
                        'x_pos': x_pos,
                        'y_pos': y_pos,
                        'height': height,
                        'width': width,
                        'level': level_name
                    })

            ridge_meshes = []
            if median_levels and all_peaks_data and foundation_bounds:
                first_median = list(median_levels.values())[0]
                ridge_meshes = self.create_elevated_ridge_mesh(first_median, base_height, all_peaks_data, foundation_bounds)

                for i, (ridge_type, ridge_mesh) in enumerate(ridge_meshes):
                    if ridge_mesh is not None:
                        try:
                            mesh_name = f"ridge_{ridge_type}_{i}"
                            self.reconstruction_plotter.add_mesh(
                                ridge_mesh,
                                name=mesh_name,
                                color='lightgray',
                                opacity=1.0,
                                lighting=False,
                                show_edges=True
                            )
                        except Exception as e:
                            print(" ")

            for i, (level_name, level_params) in enumerate(regular_levels.items()):
                height = level_params.get('height', 30.0)
                width = level_params.get('width', 80.0)
                angle = level_params.get('angle', 60.0)
                
                start_idx = i * peaks_per_level
                end_idx = min((i + 1) * peaks_per_level, len(self.barycenters))
                
                if i == len(regular_levels) - 1:
                    end_idx = len(self.barycenters)
                
                level_peaks = self.barycenters[start_idx:end_idx]
                
                for j, pos in enumerate(level_peaks):
                    if isinstance(pos, tuple):
                        x_pos, y_pos = pos
                    else:
                        x_pos, y_pos = pos[0], pos[1]

                    peak_mesh = self.create_pyvista_peak_mesh(
                        x_pos, y_pos, height, width, angle, base_height
                    )
                    
                    if peak_mesh is not None:
                        mesh_name = f"peak_{i}_{j}"
                        try:
                            self.reconstruction_plotter.add_mesh(
                                peak_mesh, 
                                name=mesh_name,
                                color='lightgray', 
                                show_edges=True, 
                                opacity=1.0,  
                                lighting=False
                            )
                            mesh_count += 1
                        except Exception as e:
                            continue

            self.configure_reconstruction_plotter(level_averages, base_height, mesh_count, len(ridge_meshes))

            try:
                self.reconstruction_plotter.reset_camera()
                self.reconstruction_plotter.render()
            except Exception as e:
                print(f"{e}")

            total_meshes = mesh_count + len(ridge_meshes)
            self.statusBar().showMessage(f"Reconstruction 3D : {mesh_count} pics sur {len(ridge_meshes)} lignes élevées")
            
        except Exception as e:
            self.statusBar().showMessage(f"Erreur : {str(e)}")
            self.update_viz_label("Analyse 2D")
            import traceback
            traceback.print_exc()

    def configure_reconstruction_plotter(self, level_averages, base_height, peak_count, ridge_count):
        try:
            self.reconstruction_plotter.camera_position = 'iso'

            self.reconstruction_plotter.background_color = 'white'

            self.reconstruction_plotter.enable_depth_peeling(number_of_peels=10)

            self.reconstruction_plotter.enable_anti_aliasing()

            self.reconstruction_plotter.enable_lighting = True

            light = pv.Light()
            light.position = (1000, 1000, 1000)
            light.focal_point = (0, 0, 0)
            light.color = [1.0, 1.0, 1.0]
            light.intensity = 0.8
            
            self.reconstruction_plotter.add_light(light)

            try:
                bounds = self.reconstruction_plotter.bounds
                if bounds and len(bounds) == 6:
                    x_range = bounds[1] - bounds[0]
                    y_range = bounds[3] - bounds[2] 
                    z_range = bounds[5] - bounds[4]
                    
                    padding_x = x_range * 0.05
                    padding_y = y_range * 0.05
                    padding_z = z_range * 0.05

                    padded_bounds = [
                        bounds[0] - padding_x,  # x_min
                        bounds[1] + padding_x,  # x_max
                        bounds[2] - padding_y,  # y_min
                        bounds[3] + padding_y,  # y_max
                        bounds[4] - padding_z,  # z_min
                        bounds[5] + padding_z   # z_max
                    ]

                    corners = [
                        [padded_bounds[0], padded_bounds[2], padded_bounds[4]],  
                        [padded_bounds[1], padded_bounds[3], padded_bounds[5]]  
                    ]
                    invisible_mesh = pv.PolyData(corners)
                    self.reconstruction_plotter.add_mesh(
                        invisible_mesh, 
                        name="invisible_bounds",
                        opacity=0.0,  
                        pickable=False
                    )

                self.reconstruction_plotter.show_bounds(
                    grid=False,
                    ticks='outside',
                    n_xlabels=3,
                    n_ylabels=3,
                    n_zlabels=3,
                    xtitle='X (μm)',
                    ytitle='Y (μm)',
                    ztitle='Z (μm)',
                    use_2d=False,
                    font_size=16,
                    color='black'
                )

            except Exception as e:
                print(f"Erreur : {e}")

            self.reconstruction_plotter.reset_camera()

            self.reconstruction_plotter.render()
            
        except Exception as e:
            print(f"Erreur : {e}")

    def reset_viz_label_on_other_actions(self):
        self.update_viz_label("Analyse 2D")
        
        if hasattr(self, 'reconstruction_plotter'):
            try:
                self.reconstruction_plotter.clear()
                self.reconstruction_plotter.close()
                del self.reconstruction_plotter
            except:
                pass

        if hasattr(self, 'canvas'):
            self.canvas.show()
            self.canvas.setVisible(True)

            layout = self.canvas.parent().layout()
            if layout and layout.indexOf(self.canvas) == -1:
                layout.addWidget(self.canvas, stretch=1)

    def update_viz_label(self, text):
        for widget in self.findChildren(QLabel):
            if widget.text() in ["Analyse 2D", "Reconstruction 3D"]:
                widget.setText(text)
                break

if __name__ == "__main__":
    import os

    app = QApplication(sys.argv)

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

    window = UnifiedInterface()
    window.show()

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