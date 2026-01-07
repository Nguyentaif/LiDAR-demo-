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
        """Create a floor plan with multiple rooms."""
        # Outer boundary walls
        self.add_obstacle((0, 0), (self.width, 0))  # Bottom
        self.add_obstacle((self.width, 0), (self.width, self.height))  # Right
        self.add_obstacle((self.width, self.height), (0, self.height))  # Top
        self.add_obstacle((0, self.height), (0, 0))  # Left
        
        # Create a floor plan with rooms
        
        # Living room (bottom left) - large open space
        self.add_obstacle((0, 4), (3.5, 4))  # Top wall of living room
        
        # Kitchen (top left)
        self.add_obstacle((3.5, 4), (3.5, 7))  # Right wall of kitchen
        self.add_obstacle((3.5, 7), (1, 7))  # Top wall of kitchen (with opening)
        
        # Bedroom 1 (bottom right)
        self.add_obstacle((6, 0), (6, 3.5))  # Left wall with door opening
        self.add_obstacle((6, 4.5), (6, 5))  # Continued left wall
        self.add_obstacle((6, 5), (10, 5))  # Top wall
        
        # Bedroom 2 (top right)
        self.add_obstacle((6, 5), (6, 8))  # Left wall with door opening
        self.add_obstacle((6, 9), (6, 10))  # Continued left wall
        
        # Bathroom (middle top)
        self.add_obstacle((3.5, 7), (3.5, 10))  # Left wall of bathroom
        self.add_obstacle((3.5, 7), (6, 7))  # Bottom wall of bathroom
        
        # Hallway walls
        self.add_obstacle((3.5, 4), (6, 4))  # Horizontal hallway wall
        
        # Additional interior details
        # Small closet in bedroom 1
        self.add_obstacle((8, 1), (9, 1))  # Closet front
        self.add_obstacle((9, 1), (9, 2))  # Closet side
        
        # Kitchen counter/island
        self.add_obstacle((1.5, 5.5), (2.5, 5.5))
        self.add_obstacle((2.5, 5.5), (2.5, 6.5))
        self.add_obstacle((2.5, 6.5), (1.5, 6.5))
        self.add_obstacle((1.5, 6.5), (1.5, 5.5))
    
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

