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
        self.setup_plot()
        
        # Store artists for efficient updating
        self.robot_circle = None
        self.robot_direction = None
        self.lidar_rays = None
        self.lidar_points = None
        self.lidar_points_history = None  # Historical points plot
        self.corner_markers = None
        self.edge_lines = None
        self.collision_indicator = None
        
        # Store all historical LiDAR points
        self.all_lidar_points = []
        
    def setup_plot(self):
        """Set up the matplotlib plot."""
        self.ax.set_xlim(-0.5, self.environment.width + 0.5)
        self.ax.set_ylim(-0.5, self.environment.height + 0.5)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X (meters)', fontsize=12)
        self.ax.set_ylabel('Y (meters)', fontsize=12)
        self.ax.set_title('2D Environment Perception Demo', fontsize=14, fontweight='bold')
        
        # Draw obstacles
        self.draw_obstacles()
        
        # Create legend
        self.create_legend()
        
        plt.tight_layout()
    
    def draw_obstacles(self):
        """Draw all obstacles on the map."""
        obstacles = self.environment.get_obstacles()
        
        for p1, p2 in obstacles:
            self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 
                        'k-', linewidth=2, solid_capstyle='round')
    
    def create_legend(self):
        """Create a legend for the visualization."""
        from matplotlib.lines import Line2D
        
        legend_elements = [
            Line2D([0], [0], color='black', linewidth=2, label='Obstacles'),
            Line2D([0], [0], color='blue', marker='o', linestyle='None',
                   markersize=10, label='Robot'),
            Line2D([0], [0], color='cyan', alpha=0.3, linewidth=1, label='LiDAR Rays'),
            Line2D([0], [0], color='red', marker='.', linestyle='None',
                   markersize=8, label='LiDAR Points'),
            Line2D([0], [0], color='yellow', marker='*', linestyle='None',
                   markersize=12, label='Corners'),
            Line2D([0], [0], color='green', linewidth=2, label='Edges'),
        ]
        
        self.ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    def update(self,
               robot_pose: np.ndarray,
               robot_radius: float,
               lidar_angles: Optional[np.ndarray] = None,
               lidar_distances: Optional[np.ndarray] = None,
               lidar_points: Optional[np.ndarray] = None,
               lidar_hit_mask: Optional[np.ndarray] = None,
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
        
        # Draw LiDAR data
        if lidar_points is not None and len(lidar_points) > 0:
            # Add only hit points to history (points that actually hit obstacles)
            if lidar_hit_mask is not None:
                hit_points = lidar_points[lidar_hit_mask]
                if len(hit_points) > 0:
                    self.all_lidar_points.extend(hit_points.tolist())
            else:
                # Fallback: add all points if hit_mask not provided
                self.all_lidar_points.extend(lidar_points.tolist())
            
            # Draw rays (subsample for performance)
            if show_rays and lidar_angles is not None and lidar_distances is not None:
                step = max(1, len(lidar_angles) // max_rays_display)
                self._draw_lidar_rays(robot_pose, lidar_angles[::step], 
                                     lidar_distances[::step])
            
            # Draw historical points (all previous scans)
            if len(self.all_lidar_points) > 0:
                self._draw_lidar_points_history()
            
            # Draw current detected points
            self._draw_lidar_points(lidar_points, lidar_hit_mask)
        
        # Draw extracted features
        if corners is not None and len(corners) > 0:
            self._draw_corners(corners)
        
        if edges is not None and len(edges) > 0:
            self._draw_edges(edges)
        
        # Update title with status information
        status = "COLLISION!" if collision else "Safe"
        num_corners = len(corners) if corners is not None else 0
        num_edges = len(edges) if edges is not None else 0
        
        title = f'2D Environment Perception Demo | Status: {status} | '
        title += f'Corners: {num_corners} | Edges: {num_edges}'
        self.ax.set_title(title, fontsize=14, fontweight='bold',
                         color='red' if collision else 'black')
        
        self.fig.canvas.draw_idle()
        plt.pause(0.001)
    
    def _clear_dynamic_artists(self):
        """Remove dynamic artists from previous frame."""
        artists = [
            self.robot_circle,
            self.robot_direction,
            self.lidar_rays,
            self.lidar_points,
            self.lidar_points_history,
            self.corner_markers,
            self.edge_lines,
            self.collision_indicator
        ]
        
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
        
        # Robot body
        color = 'red' if collision else 'blue'
        alpha = 0.4 if collision else 0.3
        self.robot_circle = Circle((x, y), radius, color=color, 
                                   alpha=alpha, zorder=5)
        self.ax.add_patch(self.robot_circle)
        
        # Direction indicator
        dir_length = radius * 1.5
        dx = dir_length * np.cos(theta)
        dy = dir_length * np.sin(theta)
        self.robot_direction = self.ax.arrow(x, y, dx, dy,
                                            head_width=radius*0.5,
                                            head_length=radius*0.3,
                                            fc=color, ec=color,
                                            alpha=0.8, zorder=6)
    
    def _draw_lidar_rays(self, pose: np.ndarray, angles: np.ndarray, 
                        distances: np.ndarray):
        """Draw LiDAR rays."""
        x, y, _ = pose
        
        lines = []
        for angle, dist in zip(angles, distances):
            end_x = x + dist * np.cos(angle)
            end_y = y + dist * np.sin(angle)
            lines.append([(x, y), (end_x, end_y)])
        
        lc = LineCollection(lines, colors='cyan', linewidths=0.5, 
                          alpha=0.3, zorder=3)
        self.lidar_rays = self.ax.add_collection(lc)
    
    def _draw_lidar_points_history(self):
        """Draw all historical LiDAR points."""
        if len(self.all_lidar_points) > 0:
            history_array = np.array(self.all_lidar_points)
            self.lidar_points_history, = self.ax.plot(
                history_array[:, 0], history_array[:, 1], 
                'r.', markersize=2, alpha=0.4, 
                zorder=3, label='Historical Points'
            )
    
    def _draw_lidar_points(self, points: np.ndarray, hit_mask: Optional[np.ndarray] = None):
        """Draw current detected LiDAR points."""
        if hit_mask is not None and len(hit_mask) > 0:
            # Draw hit points in red (brighter)
            hit_points = points[hit_mask]
            if len(hit_points) > 0:
                self.ax.plot(hit_points[:, 0], hit_points[:, 1], 
                           'r.', markersize=4, alpha=0.9, 
                           zorder=4, label='Hit Points')
            
            # Draw non-hit points (max range) in lighter red/gray
            miss_points = points[~hit_mask]
            if len(miss_points) > 0:
                self.ax.plot(miss_points[:, 0], miss_points[:, 1], 
                           'r.', markersize=2, alpha=0.3, 
                           zorder=3, label='Max Range')
        else:
            # Fallback: draw all points
            self.lidar_points, = self.ax.plot(points[:, 0], points[:, 1], 
                                              'r.', markersize=3, alpha=0.8, 
                                              zorder=4)
    
    def _draw_corners(self, corners: np.ndarray):
        """Draw detected corners."""
        self.corner_markers, = self.ax.plot(corners[:, 0], corners[:, 1],
                                           'y*', markersize=12, 
                                           markeredgecolor='orange',
                                           markeredgewidth=1, zorder=7)
    
    def _draw_edges(self, edges: List[Tuple[np.ndarray, np.ndarray]]):
        """Draw detected edges."""
        lines = [[(p1[0], p1[1]), (p2[0], p2[1])] for p1, p2 in edges]
        lc = LineCollection(lines, colors='green', linewidths=2, 
                          alpha=0.7, zorder=6)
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
    
    def clear_point_history(self):
        """Clear all historical LiDAR points."""
        self.all_lidar_points = []
        print("LiDAR point history cleared")
    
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
        instructions = "Click on the map to move the robot"
        self.ax.text(0.5, 0.02, instructions,
                    transform=self.fig.transFigure,
                    ha='center', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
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

