"""
Raycasting Module
Implements 2D raycasting for LiDAR simulation.
"""

import numpy as np
from typing import List, Tuple, Optional
from map_environment import MapEnvironment


class LiDARSimulator:
    """
    Simulates a 2D LiDAR sensor using raycasting.
    """
    
    def __init__(self, 
                 num_rays: int = 360,
                 max_range: float = 10.0,
                 fov: float = 360.0,
                 noise_std: float = 0.0):
        """
        Initialize the LiDAR simulator.
        
        Args:
            num_rays: Number of rays to cast
            max_range: Maximum detection range in meters
            fov: Field of view in degrees
            noise_std: Standard deviation of Gaussian noise to add to measurements
        """
        self.num_rays = num_rays
        self.max_range = max_range
        self.fov = np.deg2rad(fov)
        self.noise_std = noise_std
    
    def scan(self, 
             pose: np.ndarray, 
             environment: MapEnvironment) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform a LiDAR scan from the given pose.
        
        Args:
            pose: Robot pose [x, y, theta] where theta is in radians
            environment: Map environment to scan
            
        Returns:
            Tuple of:
                - angles: Array of ALL ray angles (radians) for visualization
                - distances: Array of ALL measured distances (meters) for visualization
                - hit_data: List of tuples (angle, distance, point) for ONLY actual wall hits
        """
        x, y, theta = pose
        origin = np.array([x, y])
        
        # Generate ray angles relative to robot orientation
        start_angle = theta - self.fov / 2
        all_angles = np.linspace(start_angle, start_angle + self.fov, self.num_rays)
        
        all_distances = []
        hit_data = []  # List of (angle, distance, point) tuples for actual hits
        
        obstacles = environment.get_obstacles()
        
        for angle in all_angles:
            # Ray direction
            ray_dir = np.array([np.cos(angle), np.sin(angle)])
            
            min_dist = self.max_range
            closest_point = None
            
            # Check intersection with all obstacles
            for p1, p2 in obstacles:
                intersection = self._ray_segment_intersection(origin, ray_dir, p1, p2)
                
                if intersection is not None:
                    dist = np.linalg.norm(intersection - origin)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = intersection
            
            # Add noise if specified
            if self.noise_std > 0:
                noise = np.random.normal(0, self.noise_std)
                min_dist = max(0, min_dist + noise)
                if closest_point is not None:
                    # Update point based on noisy distance
                    closest_point = origin + ray_dir * min_dist
            
            # Store ALL distances (including max range for ray visualization)
            all_distances.append(min_dist)
            
            # But only store data for actual hits (for logging and map building)
            if closest_point is not None:
                hit_data.append({
                    'angle': angle,
                    'distance': min_dist,
                    'point': closest_point
                })
        
        # Convert to numpy arrays
        angles = np.array(all_angles)  # All angles for ray visualization
        distances = np.array(all_distances)  # All distances for ray visualization
        
        return angles, distances, hit_data
    
    def _ray_segment_intersection(self,
                                   ray_origin: np.ndarray,
                                   ray_dir: np.ndarray,
                                   seg_p1: np.ndarray,
                                   seg_p2: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute intersection between a ray and a line segment.
        
        Uses parametric line equations:
        Ray: P = ray_origin + t * ray_dir (t >= 0)
        Segment: Q = seg_p1 + s * (seg_p2 - seg_p1) (0 <= s <= 1)
        
        Args:
            ray_origin: Ray origin point
            ray_dir: Ray direction (normalized)
            seg_p1: Segment start point
            seg_p2: Segment end point
            
        Returns:
            Intersection point or None if no intersection
        """
        # Segment direction
        seg_dir = seg_p2 - seg_p1
        
        # Solve: ray_origin + t * ray_dir = seg_p1 + s * seg_dir
        # Rearrange: t * ray_dir - s * seg_dir = seg_p1 - ray_origin
        
        # Using cross product for 2D (determinant)
        denominator = ray_dir[0] * seg_dir[1] - ray_dir[1] * seg_dir[0]
        
        # Parallel or coincident lines
        if abs(denominator) < 1e-10:
            return None
        
        diff = seg_p1 - ray_origin
        
        # Solve for t and s
        t = (diff[0] * seg_dir[1] - diff[1] * seg_dir[0]) / denominator
        s = (diff[0] * ray_dir[1] - diff[1] * ray_dir[0]) / denominator
        
        # Check if intersection is valid (t >= 0 for ray, 0 <= s <= 1 for segment)
        if t >= 0 and 0 <= s <= 1:
            intersection = ray_origin + t * ray_dir
            return intersection
        
        return None
    
    def get_ray_endpoints(self,
                          pose: np.ndarray,
                          angles: np.ndarray,
                          distances: np.ndarray) -> np.ndarray:
        """
        Get the endpoints of rays for visualization.
        
        Args:
            pose: Robot pose [x, y, theta]
            angles: Array of ray angles
            distances: Array of ray distances
            
        Returns:
            Nx2 array of ray endpoint coordinates
        """
        x, y, _ = pose
        origin = np.array([x, y])
        
        endpoints = []
        for angle, dist in zip(angles, distances):
            ray_dir = np.array([np.cos(angle), np.sin(angle)])
            endpoint = origin + ray_dir * dist
            endpoints.append(endpoint)
        
        return np.array(endpoints)

