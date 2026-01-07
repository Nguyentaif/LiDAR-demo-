"""
Visualization Module
Provides real-time visualization of the environment, robot, and sensor data.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from typing import List, Tuple, Optional
from map_environment import MapEnvironment


class Visualizer:
    """
    Visualizes the 2D environment, robot, LiDAR data, and detected features.
    """
    
    def __init__(self, environment: MapEnvironment, figsize=(12, 10)):
        """
        Initialize the visualizer.
        
        Args:
            environment: Map environment to visualize
            figsize: Figure size (width, height)
        """
        self.environment = environment
        self.fig, self.ax = plt.subplots(figsize=figsize)
        
        # Initialize attributes BEFORE setup_plot() is called
        # Store artists for efficient updating
        self.robot_circle = None
        self.robot_direction = None
        self.lidar_rays = None
        self.lidar_points = None
        self.corner_markers = None
        self.edge_lines = None
        self.collision_indicator = None
        
        # Accumulated LiDAR points for map building
        self.accumulated_points = []
        self.accumulated_plot = None
        self.show_walls = False  # Toggle to show/hide pre-drawn walls
        
        # Now call setup which uses show_walls
        self.setup_plot()
        
    def setup_plot(self):
        """Set up the matplotlib plot."""
        # Set blue background for floor plan look
        self.fig.patch.set_facecolor('#3498db')  # Blue background
        self.ax.set_facecolor('#3498db')  # Blue background for axes
        
        self.ax.set_xlim(-0.5, self.environment.width + 0.5)
        self.ax.set_ylim(-0.5, self.environment.height + 0.5)
        self.ax.set_aspect('equal')
        
        # Remove grid for cleaner floor plan look
        self.ax.grid(False)
        
        # Style axes
        self.ax.set_xlabel('X (meters)', fontsize=12, color='white')
        self.ax.set_ylabel('Y (meters)', fontsize=12, color='white')
        self.ax.set_title('LiDAR Floor Plan Simulation', fontsize=16, fontweight='bold', color='white')
        
        # Set axis colors to white
        self.ax.tick_params(colors='white', which='both')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('white')
        
        # Draw obstacles
        self.draw_obstacles()
        
        # Create legend
        self.create_legend()
        
        plt.tight_layout()
    
    def draw_obstacles(self):
        """Draw all obstacles on the map as white walls."""
        # Only draw if show_walls is True (for debugging/comparison)
        if self.show_walls:
            obstacles = self.environment.get_obstacles()
            
            for p1, p2 in obstacles:
                # Draw walls in white/light color for floor plan look
                self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 
                            color='white', linewidth=4, solid_capstyle='round', alpha=0.3)
    
    def create_legend(self):
        """Create a legend for the visualization."""
        from matplotlib.lines import Line2D
        
        legend_elements = [
            Line2D([0], [0], color='white', marker='.', linestyle='None',
                   markersize=8, alpha=0.8, label='Mapped Points'),
            Line2D([0], [0], color='red', marker='o', linestyle='None',
                   markersize=10, label='Robot'),
            Line2D([0], [0], color='cyan', alpha=0.4, linewidth=1, label='LiDAR Rays'),
            Line2D([0], [0], color='yellow', marker='*', linestyle='None',
                   markersize=12, label='Corners'),
            Line2D([0], [0], color='lime', linewidth=2, label='Edges'),
        ]
        
        # Legend with dark background for contrast
        legend = self.ax.legend(handles=legend_elements, loc='upper right', fontsize=10,
                               facecolor='#2c3e50', edgecolor='white', framealpha=0.9)
        # Set legend text color to white
        for text in legend.get_texts():
            text.set_color('white')
    
    def update(self,
               robot_pose: np.ndarray,
               robot_radius: float,
               lidar_angles: Optional[np.ndarray] = None,
               lidar_distances: Optional[np.ndarray] = None,
               lidar_points: Optional[np.ndarray] = None,
               corners: Optional[np.ndarray] = None,
               edges: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
               collision: bool = False,
               show_rays: bool = True,
               max_rays_display: int = 180):
        """
        Update the visualization with new data.
        
        Args:
            robot_pose: Robot pose [x, y, theta]
            robot_radius: Robot radius
            lidar_angles: LiDAR ray angles
            lidar_distances: LiDAR distances
            lidar_points: LiDAR detected points
            corners: Detected corner points
            edges: Detected edge segments
            collision: Whether robot is in collision
            show_rays: Whether to show LiDAR rays
            max_rays_display: Maximum number of rays to display (for performance)
        """
        # Remove old artists
        self._clear_dynamic_artists()
        
        # Draw robot
        self._draw_robot(robot_pose, robot_radius, collision)
        
        # Draw accumulated map first (persistent points)
        self._draw_accumulated_map()
        
        # Draw LiDAR rays - always show them
        if show_rays and lidar_angles is not None and lidar_distances is not None:
            step = max(1, len(lidar_angles) // max_rays_display)
            self._draw_lidar_rays(robot_pose, lidar_angles[::step], 
                                 lidar_distances[::step])
        
        # Accumulate LiDAR hit points for map building
        if lidar_points is not None and len(lidar_points) > 0:
            # Accumulate points for map building (these persist!)
            self.accumulated_points.extend(lidar_points.tolist())
        
        # Draw extracted features
        if corners is not None and len(corners) > 0:
            self._draw_corners(corners)
        
        if edges is not None and len(edges) > 0:
            self._draw_edges(edges)
        
        # Update title with status information
        status = "COLLISION!" if collision else "Safe"
        num_corners = len(corners) if corners is not None else 0
        num_edges = len(edges) if edges is not None else 0
        num_points = len(self.accumulated_points)
        
        title = f'LiDAR Map Building | Points: {num_points} | Status: {status}'
        if num_corners > 0 or num_edges > 0:
            title += f' | Corners: {num_corners} | Edges: {num_edges}'
        self.ax.set_title(title, fontsize=16, fontweight='bold',
                         color='#ff6b6b' if collision else 'white')
        
        self.fig.canvas.draw_idle()
        plt.pause(0.001)
    
    def _clear_dynamic_artists(self):
        """Remove dynamic artists from previous frame."""
        # Note: accumulated_plot needs to be redrawn but points are kept in memory
        artists = [
            self.robot_circle,
            self.robot_direction,
            self.lidar_rays,
            self.lidar_points,
            self.corner_markers,
            self.edge_lines,
            self.collision_indicator
        ]
        
        # Remove accumulated plot separately to redraw with all points
        if self.accumulated_plot is not None:
            try:
                self.accumulated_plot.remove()
                self.accumulated_plot = None
            except (ValueError, AttributeError):
                pass
        
        for artist in artists:
            if artist is not None:
                try:
                    artist.remove()
                except (ValueError, AttributeError):
                    # Artist already removed or not in axes
                    pass
    
    def _draw_robot(self, pose: np.ndarray, radius: float, collision: bool):
        """Draw the robot as a circle with direction indicator."""
        x, y, theta = pose
        
        # Robot body - red for better contrast on blue background
        color = '#ff4444' if collision else '#ff6b6b'
        edge_color = '#ff0000' if collision else '#ff4444'
        alpha = 0.8
        self.robot_circle = Circle((x, y), radius, color=color, 
                                   alpha=alpha, zorder=5, edgecolor=edge_color, linewidth=2)
        self.ax.add_patch(self.robot_circle)
        
        # Direction indicator
        dir_length = radius * 1.5
        dx = dir_length * np.cos(theta)
        dy = dir_length * np.sin(theta)
        self.robot_direction = self.ax.arrow(x, y, dx, dy,
                                            head_width=radius*0.5,
                                            head_length=radius*0.3,
                                            fc=edge_color, ec=edge_color,
                                            alpha=1.0, zorder=6, linewidth=1.5)
    
    def _draw_lidar_rays(self, pose: np.ndarray, angles: np.ndarray, 
                        distances: np.ndarray):
        """Draw LiDAR rays - always visible."""
        x, y, _ = pose
        
        lines = []
        for angle, dist in zip(angles, distances):
            end_x = x + dist * np.cos(angle)
            end_y = y + dist * np.sin(angle)
            lines.append([(x, y), (end_x, end_y)])
        
        # More visible rays - brighter and slightly thicker
        lc = LineCollection(lines, colors='cyan', linewidths=0.8, 
                          alpha=0.4, zorder=3)
        self.lidar_rays = self.ax.add_collection(lc)
    
    def _draw_lidar_points(self, points: np.ndarray):
        """Draw detected LiDAR points in white for floor plan look."""
        self.lidar_points, = self.ax.plot(points[:, 0], points[:, 1], 
                                          'o', color='white', markersize=2, alpha=0.7, 
                                          markeredgewidth=0, zorder=4)
    
    def _draw_accumulated_map(self):
        """Draw the accumulated LiDAR points to build the map.
        These points persist across frames to build up the map."""
        if len(self.accumulated_points) > 0:
            points_array = np.array(self.accumulated_points)
            # Draw accumulated points as the map reconstruction
            # These points REMAIN on the map - they don't disappear!
            self.accumulated_plot, = self.ax.plot(points_array[:, 0], points_array[:, 1], 
                                                  'o', color='white', markersize=2.5, 
                                                  alpha=0.95, markeredgewidth=0, zorder=3)
    
    def clear_accumulated_map(self):
        """Clear the accumulated LiDAR points."""
        self.accumulated_points = []
    
    def toggle_walls(self):
        """Toggle visibility of pre-drawn walls."""
        self.show_walls = not self.show_walls
    
    def _draw_corners(self, corners: np.ndarray):
        """Draw detected corners."""
        self.corner_markers, = self.ax.plot(corners[:, 0], corners[:, 1],
                                           'y*', markersize=12, 
                                           markeredgecolor='orange',
                                           markeredgewidth=1, zorder=7)
    
    def _draw_edges(self, edges: List[Tuple[np.ndarray, np.ndarray]]):
        """Draw detected edges."""
        lines = [[(p1[0], p1[1]), (p2[0], p2[1])] for p1, p2 in edges]
        lc = LineCollection(lines, colors='lime', linewidths=2, 
                          alpha=0.8, zorder=6)
        self.edge_lines = self.ax.add_collection(lc)
    
    def show(self):
        """Display the visualization."""
        plt.show()
    
    def save(self, filename: str):
        """
        Save the current visualization to a file.
        
        Args:
            filename: Output filename
        """
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {filename}")
    
    def close(self):
        """Close the visualization."""
        plt.close(self.fig)


class InteractiveVisualizer(Visualizer):
    """
    Extended visualizer with interactive controls.
    """
    
    def __init__(self, environment: MapEnvironment, figsize=(12, 10)):
        """
        Initialize the interactive visualizer.
        
        Args:
            environment: Map environment
            figsize: Figure size
        """
        super().__init__(environment, figsize)
        self.callback = None
        
        # Connect mouse click event
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        
        # Add instructions
        self.add_instructions()
    
    def add_instructions(self):
        """Add usage instructions to the plot."""
        instructions = ""
        self.ax.text(0.5, 0.02, instructions,
                    transform=self.fig.transFigure,
                    ha='center', fontsize=10, color='white',
                    bbox=dict(boxstyle='round', facecolor='#2c3e50', alpha=0.9, edgecolor='white'))
    
    def set_click_callback(self, callback):
        """
        Set a callback function for mouse clicks.
        
        Args:
            callback: Function with signature callback(x, y)
        """
        self.callback = callback
    
    def _on_click(self, event):
        """Handle mouse click events."""
        if event.inaxes == self.ax and self.callback:
            self.callback(event.xdata, event.ydata)

