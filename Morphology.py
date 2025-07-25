import sys
import numpy as np
import cv2
from stl import mesh
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QPushButton, QLabel, QFileDialog, QWidget
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt


def apply_morphology(binary_image):
    """
    Applique des opérations morphologiques (fermeture et ouverture) sur une image binaire.

    Args:
        binary_image (numpy.ndarray): Image binaire à traiter.

    Returns:
        numpy.ndarray: Image binaire après les transformations morphologiques.
    """
    if binary_image is None:
        raise ValueError("binary_image cannot be None")
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
    opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel)
    return opened_image

class MorphologyApp(QMainWindow):
    def __init__(self):
        super().__init__()
        #self.morphology_app = MorphologyApp()
        self.setWindowTitle("Morphology Viewer")
        self.setGeometry(100, 100, 1200, 800)

        # Initialize the main widget
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        self.layout = QVBoxLayout(self.main_widget)

        # Add buttons and labels
        self.import_button = QPushButton("Import STL File")
        self.import_button.clicked.connect(self.import_stl)
        self.layout.addWidget(self.import_button)

        self.original_label = QLabel("Original Image")
        self.layout.addWidget(self.original_label)

        self.canvas_original = FigureCanvas(plt.figure())
        self.layout.addWidget(self.canvas_original)

        self.processed_label = QLabel("Processed Image (Opening & Closing)")
        self.layout.addWidget(self.processed_label)

        self.canvas_processed = FigureCanvas(plt.figure())
        self.layout.addWidget(self.canvas_processed)

        # Data placeholders
        self.stl_mesh = None
        self.binary_image = None

    def import_stl(self):
        """Import an STL file, convert it to a grayscale image, and process it."""
        file_name, _ = QFileDialog.getOpenFileName(self, "Import STL File", "", "STL Files (*.stl)")
        if not file_name:
            return

        try:
            # Load the STL file
            self.stl_mesh = mesh.Mesh.from_file(file_name)
            self.show_projection()
            self.apply_morphology()
        except Exception as e:
            print(f"Error loading STL file: {e}")

    def show_projection(self):
        """Show the 2D projection of the STL file."""
        points = self.stl_mesh.points.reshape(-1, 3)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]

        # Create a grid for Z values
        grid_size = 200
        x_grid = np.linspace(x.min(), x.max(), grid_size)
        y_grid = np.linspace(y.min(), y.max(), grid_size)
        z_grid = np.zeros((grid_size, grid_size))

        for i in range(len(x)):
            x_idx = np.searchsorted(x_grid, x[i]) - 1
            y_idx = np.searchsorted(y_grid, y[i]) - 1
            z_grid[x_idx, y_idx] = max(z_grid[x_idx, y_idx], z[i])

        # Normalize Z values
        z_min, z_max = z_grid.min(), z_grid.max()
        gray_image = ((z_grid - z_min) / (z_max - z_min) * 255).astype(np.uint8)
        self.binary_image = gray_image

        # Plot the original image
        self.canvas_original.figure.clear()
        ax = self.canvas_original.figure.add_subplot(111)
        ax.imshow(gray_image, cmap="gray", origin="lower")
        ax.set_title("Original Image")
        self.canvas_original.draw()

    def apply_morphology(self):
        """Apply morphological opening and closing on the binary image."""
        if self.binary_image is None:
            print("No image loaded for processing.")
            return

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # Apply closing and then opening
        closed_image = cv2.morphologyEx(self.binary_image, cv2.MORPH_CLOSE, kernel)
        opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel)

        # Plot the processed image
        self.canvas_processed.figure.clear()
        ax = self.canvas_processed.figure.add_subplot(111)
        ax.imshow(opened_image, cmap="gray", origin="lower")
        ax.set_title("Processed Image (Opening & Closing)")
        self.canvas_processed.draw()
    
    def get_corrected_image(self):
        """
        Return the corrected image after applying opening and closing.
        """
        if self.binary_image is None:
            print("No binary image available.")
            return None

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        # Apply closing followed by opening
        closed_image = cv2.morphologyEx(self.binary_image, cv2.MORPH_CLOSE, kernel)
        opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel)

        return opened_image


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MorphologyApp()
    window.show()
    sys.exit(app.exec_())
