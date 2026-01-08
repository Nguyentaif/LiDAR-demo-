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
    
    def __init__(self, width: float = 20.0, height: float = 10.0):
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
        """Create a map matching the specified layout with rectangular obstacles and line segments."""
        # Boundary walls
        self.add_obstacle((0, 0), (self.width, 0))  # Bottom
        self.add_obstacle((self.width, 0), (self.width, self.height))  # Right
        self.add_obstacle((self.width, self.height), (0, self.height))  # Top
        self.add_obstacle((0, self.height), (0, 0))  # Left
        
        # Solid rectangular obstacles
        
        # Top-left rectangle (wider than tall)
        self.add_obstacle((1, 7), (4, 7))  # Top edge
        self.add_obstacle((4, 7), (4, 8))  # Right edge
        self.add_obstacle((4, 8), (1, 8))  # Bottom edge
        self.add_obstacle((1, 8), (1, 7))  # Left edge
        
        # Mid-right rectangle (roughly square)
        self.add_obstacle((7, 4.5), (8.5, 4.5))  # Top edge
        self.add_obstacle((8.5, 4.5), (8.5, 6))  # Right edge
        self.add_obstacle((8.5, 6), (7, 6))  # Bottom edge
        self.add_obstacle((7, 6), (7, 4.5))  # Left edge
        
        # Bottom-center rectangle (wider than tall)
        self.add_obstacle((12.5,6), (17.5,6))  # Top edge
        self.add_obstacle((17.5, 6), (17.5, 8))  # Right edge
        self.add_obstacle((17.5, 8), (12.5, 8))  # Bottom edge
        self.add_obstacle((12.5, 6), (12.5, 8))  # Left edge
        
        # Line segment obstacles
        
        # Top-center vertical line (extends down from top wall)
        self.add_obstacle((10, self.height), (10, 10))
        
        # Mid-left horizontal line (extends right from left wall)
        self.add_obstacle((0, 5), (2, 5))
        
        # Bottom-right vertical line (extends up from bottom wall)
        self.add_obstacle((7.5, 0), (7.5, 2))
        
        
    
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

