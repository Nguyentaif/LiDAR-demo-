"""
Feature Extraction Module
Extracts geometric features (edges and corners) from LiDAR point clouds.
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial.distance import cdist


class FeatureExtractor:
    """
    Extracts edges and corners from 2D LiDAR point clouds.
    """
    
    def __init__(self,
                 corner_threshold: float = 0.3,
                 edge_distance_threshold: float = 0.1,
                 edge_min_points: int = 5,
                 discontinuity_threshold: float = 0.5):
        """
        Initialize the feature extractor.
        
        Args:
            corner_threshold: Threshold for corner detection (change in angle)
            edge_distance_threshold: Max distance for point-to-line for edge fitting
            edge_min_points: Minimum points required to form an edge
            discontinuity_threshold: Distance threshold for detecting discontinuities
        """
        self.corner_threshold = corner_threshold
        self.edge_distance_threshold = edge_distance_threshold
        self.edge_min_points = edge_min_points
        self.discontinuity_threshold = discontinuity_threshold
    
    def extract_features(self,
                        points: np.ndarray,
                        distances: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        """
        Extract corners and edges from point cloud.
        
        Args:
            points: Nx2 array of detected points
            distances: Array of distances for each point
            
        Returns:
            Tuple of:
                - corners: Mx2 array of corner points
                - edges: List of tuples (start_point, end_point) representing edges
        """
        if len(points) < 3:
            return np.array([]), []
        
        # Extract corners
        corners = self._extract_corners(points, distances)
        
        # Extract edges
        edges = self._extract_edges(points, distances)
        
        return corners, edges
    
    def _extract_corners(self, points: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """
        Detect corners using discontinuities and angle changes.
        
        Args:
            points: Nx2 array of points
            distances: Array of distances
            
        Returns:
            Mx2 array of corner points
        """
        corners = []
        n = len(points)
        
        for i in range(1, n - 1):
            # Check for discontinuity in distance
            dist_diff_prev = abs(distances[i] - distances[i-1])
            dist_diff_next = abs(distances[i+1] - distances[i])
            
            if (dist_diff_prev > self.discontinuity_threshold or 
                dist_diff_next > self.discontinuity_threshold):
                corners.append(points[i])
                continue
            
            # Check for sharp angle change
            v1 = points[i] - points[i-1]
            v2 = points[i+1] - points[i]
            
            # Normalize vectors
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 < 1e-6 or norm2 < 1e-6:
                continue
            
            v1_norm = v1 / norm1
            v2_norm = v2 / norm2
            
            # Compute angle between vectors
            cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            
            # If angle change is significant, it's a corner
            if angle > self.corner_threshold:
                corners.append(points[i])
        
        return np.array(corners) if corners else np.array([]).reshape(0, 2)
    
    def _extract_edges(self,
                      points: np.ndarray,
                      distances: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Extract edges using clustering and line fitting.
        
        Args:
            points: Nx2 array of points
            distances: Array of distances
            
        Returns:
            List of tuples (start_point, end_point) representing edges
        """
        if len(points) < self.edge_min_points:
            return []
        
        # Segment points into clusters based on discontinuities
        clusters = self._segment_points(points, distances)
        
        edges = []
        for cluster in clusters:
            if len(cluster) >= self.edge_min_points:
                # Fit a line to the cluster using least squares
                edge = self._fit_line_segment(cluster)
                if edge is not None:
                    edges.append(edge)
        
        return edges
    
    def _segment_points(self,
                       points: np.ndarray,
                       distances: np.ndarray) -> List[np.ndarray]:
        """
        Segment points into clusters based on spatial continuity.
        
        Args:
            points: Nx2 array of points
            distances: Array of distances
            
        Returns:
            List of point clusters
        """
        clusters = []
        current_cluster = [points[0]]
        
        for i in range(1, len(points)):
            # Check if point is continuous with previous point
            dist_diff = abs(distances[i] - distances[i-1])
            spatial_dist = np.linalg.norm(points[i] - points[i-1])
            
            if (dist_diff < self.discontinuity_threshold and 
                spatial_dist < self.discontinuity_threshold):
                current_cluster.append(points[i])
            else:
                # Start new cluster
                if len(current_cluster) >= self.edge_min_points:
                    clusters.append(np.array(current_cluster))
                current_cluster = [points[i]]
        
        # Add last cluster
        if len(current_cluster) >= self.edge_min_points:
            clusters.append(np.array(current_cluster))
        
        return clusters
    
    def _fit_line_segment(self, points: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Fit a line segment to a set of points using least squares.
        
        Args:
            points: Nx2 array of points
            
        Returns:
            Tuple (start_point, end_point) or None if fitting fails
        """
        if len(points) < 2:
            return None
        
        # Use PCA to find principal direction
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        
        # Compute covariance matrix
        cov = np.cov(centered.T)
        
        # Get principal direction (eigenvector with largest eigenvalue)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        principal_dir = eigenvectors[:, np.argmax(eigenvalues)]
        
        # Project points onto principal direction
        projections = np.dot(centered, principal_dir)
        
        # Find endpoints
        min_proj = np.min(projections)
        max_proj = np.max(projections)
        
        start_point = centroid + min_proj * principal_dir
        end_point = centroid + max_proj * principal_dir
        
        # Verify that points are close to the fitted line
        # Compute distances from points to line
        line_vec = end_point - start_point
        line_length = np.linalg.norm(line_vec)
        
        if line_length < 1e-6:
            return None
        
        line_dir = line_vec / line_length
        
        # Distance from each point to the line
        distances_to_line = []
        for point in points:
            point_vec = point - start_point
            projection = np.dot(point_vec, line_dir)
            closest_point = start_point + projection * line_dir
            dist = np.linalg.norm(point - closest_point)
            distances_to_line.append(dist)
        
        # Check if most points are within threshold
        mean_dist = np.mean(distances_to_line)
        if mean_dist > self.edge_distance_threshold:
            return None
        
        return (start_point, end_point)
    
    def visualize_features(self, corners: np.ndarray, edges: List[Tuple[np.ndarray, np.ndarray]]):
        """
        Print summary of extracted features.
        
        Args:
            corners: Array of corner points
            edges: List of edge segments
        """
        print(f"Extracted {len(corners)} corners and {len(edges)} edges")

