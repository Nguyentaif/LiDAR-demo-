"""
Map Environment Module
Defines the 2D map with obstacles represented as line segments.
"""

import numpy as np
from typing import List, Tuple


class MapEnvironment:
    """
    Represents a 2D environment with obstacles defined as line segments.
    """
    
    def __init__(self, width: float = 10.0, height: float = 10.0):
        """
        Initialize the map environment.
        
        Args:
            width: Map width in meters
            height: Map height in meters
        """
        self.width = width
        self.height = height
        self.obstacles = []
        self._create_default_map()
    
    def _create_default_map(self):
        """Create a default map with various obstacles."""
        # Boundary walls
        self.add_obstacle((0, 0), (self.width, 0))  # Bottom
        self.add_obstacle((self.width, 0), (self.width, self.height))  # Right
        self.add_obstacle((self.width, self.height), (0, self.height))  # Top
        self.add_obstacle((0, self.height), (0, 0))  # Left
        
        # Interior obstacles - creating an interesting environment
        
        # L-shaped obstacle (bottom left)
        self.add_obstacle((1, 1), (3, 1))
        self.add_obstacle((3, 1), (3, 3))
        
        # Rectangular room (top right)
        self.add_obstacle((6, 6), (9, 6))
        self.add_obstacle((9, 6), (9, 9))
        self.add_obstacle((9, 9), (6, 9))
        self.add_obstacle((6, 9), (6, 7.5))
        
        # Central pillar
        self.add_obstacle((4.5, 4.5), (5.5, 4.5))
        self.add_obstacle((5.5, 4.5), (5.5, 5.5))
        self.add_obstacle((5.5, 5.5), (4.5, 5.5))
        self.add_obstacle((4.5, 5.5), (4.5, 4.5))
        
        # Diagonal wall
        self.add_obstacle((2, 7), (4, 9))
        
        # Small vertical wall
        self.add_obstacle((7, 2), (7, 4))
        
        # Small horizontal obstacle
        self.add_obstacle((1.5, 5), (3.5, 5))
    
    def add_obstacle(self, p1: Tuple[float, float], p2: Tuple[float, float]):
        """
        Add a line segment obstacle to the map.
        
        Args:
            p1: Starting point (x, y)
            p2: Ending point (x, y)
        """
        self.obstacles.append((np.array(p1), np.array(p2)))
    
    def get_obstacles(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Get all obstacles in the map.
        
        Returns:
            List of tuples (p1, p2) representing line segments
        """
        return self.obstacles
    
    def clear_obstacles(self):
        """Remove all obstacles except boundary walls."""
        self.obstacles = []
        # Re-add boundary walls
        self.add_obstacle((0, 0), (self.width, 0))
        self.add_obstacle((self.width, 0), (self.width, self.height))
        self.add_obstacle((self.width, self.height), (0, self.height))
        self.add_obstacle((0, self.height), (0, 0))
    
    def is_point_in_bounds(self, point: np.ndarray) -> bool:
        """
        Check if a point is within the map bounds.
        
        Args:
            point: 2D point (x, y)
            
        Returns:
            True if point is within bounds
        """
        x, y = point
        return 0 <= x <= self.width and 0 <= y <= self.height

