"""
Collision Detection Module
Implements collision checking for a circular robot body.
"""

import numpy as np
from typing import List, Tuple
from map_environment import MapEnvironment


class CollisionDetector:
    """
    Detects collisions between a circular robot and map obstacles.
    """
    
    def __init__(self, robot_radius: float = 0.3):
        """
        Initialize the collision detector.
        
        Args:
            robot_radius: Radius of the circular robot body in meters
        """
        self.robot_radius = robot_radius
    
    def check_collision(self,
                       position: np.ndarray,
                       environment: MapEnvironment) -> Tuple[bool, float]:
        """
        Check if the robot collides with any obstacles.
        
        Args:
            position: Robot position [x, y]
            environment: Map environment
            
        Returns:
            Tuple of:
                - collision: True if collision detected
                - penetration_depth: Maximum penetration depth (0 if no collision)
        """
        max_penetration = 0.0
        collision = False
        
        obstacles = environment.get_obstacles()
        
        for p1, p2 in obstacles:
            dist = self._distance_point_to_segment(position, p1, p2)
            
            if dist < self.robot_radius:
                collision = True
                penetration = self.robot_radius - dist
                max_penetration = max(max_penetration, penetration)
        
        return collision, max_penetration
    
    def _distance_point_to_segment(self,
                                   point: np.ndarray,
                                   seg_p1: np.ndarray,
                                   seg_p2: np.ndarray) -> float:
        """
        Compute the minimum distance from a point to a line segment.
        
        Args:
            point: Query point
            seg_p1: Segment start point
            seg_p2: Segment end point
            
        Returns:
            Minimum distance
        """
        # Vector from p1 to p2
        seg_vec = seg_p2 - seg_p1
        seg_length_sq = np.dot(seg_vec, seg_vec)
        
        # Handle degenerate case (segment is a point)
        if seg_length_sq < 1e-10:
            return np.linalg.norm(point - seg_p1)
        
        # Vector from p1 to point
        point_vec = point - seg_p1
        
        # Parameter t representing projection of point onto segment
        # t = 0 corresponds to p1, t = 1 corresponds to p2
        t = np.dot(point_vec, seg_vec) / seg_length_sq
        
        # Clamp t to [0, 1] to stay within segment
        t = np.clip(t, 0.0, 1.0)
        
        # Closest point on segment
        closest_point = seg_p1 + t * seg_vec
        
        # Distance from point to closest point
        return np.linalg.norm(point - closest_point)
    
    def is_path_clear(self,
                     start: np.ndarray,
                     end: np.ndarray,
                     environment: MapEnvironment,
                     num_checks: int = 10) -> bool:
        """
        Check if a path between two points is collision-free.
        
        Args:
            start: Start position [x, y]
            end: End position [x, y]
            environment: Map environment
            num_checks: Number of intermediate points to check
            
        Returns:
            True if path is clear
        """
        for i in range(num_checks + 1):
            t = i / num_checks
            position = start + t * (end - start)
            collision, _ = self.check_collision(position, environment)
            if collision:
                return False
        return True
    
    def get_collision_points(self,
                            position: np.ndarray,
                            environment: MapEnvironment) -> List[np.ndarray]:
        """
        Get the closest points on obstacles that the robot collides with.
        
        Args:
            position: Robot position [x, y]
            environment: Map environment
            
        Returns:
            List of collision points
        """
        collision_points = []
        obstacles = environment.get_obstacles()
        
        for p1, p2 in obstacles:
            closest = self._closest_point_on_segment(position, p1, p2)
            dist = np.linalg.norm(position - closest)
            
            if dist < self.robot_radius:
                collision_points.append(closest)
        
        return collision_points
    
    def _closest_point_on_segment(self,
                                  point: np.ndarray,
                                  seg_p1: np.ndarray,
                                  seg_p2: np.ndarray) -> np.ndarray:
        """
        Find the closest point on a line segment to a given point.
        
        Args:
            point: Query point
            seg_p1: Segment start point
            seg_p2: Segment end point
            
        Returns:
            Closest point on segment
        """
        seg_vec = seg_p2 - seg_p1
        seg_length_sq = np.dot(seg_vec, seg_vec)
        
        if seg_length_sq < 1e-10:
            return seg_p1
        
        point_vec = point - seg_p1
        t = np.dot(point_vec, seg_vec) / seg_length_sq
        t = np.clip(t, 0.0, 1.0)
        
        return seg_p1 + t * seg_vec
    
    def get_safe_radius(self,
                       position: np.ndarray,
                       environment: MapEnvironment) -> float:
        """
        Compute the maximum safe radius at the given position.
        
        Args:
            position: Position to check [x, y]
            environment: Map environment
            
        Returns:
            Maximum radius before collision
        """
        min_dist = float('inf')
        obstacles = environment.get_obstacles()
        
        for p1, p2 in obstacles:
            dist = self._distance_point_to_segment(position, p1, p2)
            min_dist = min(min_dist, dist)
        
        return min_dist

