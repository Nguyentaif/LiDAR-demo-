"""
Example Usage Script
Demonstrates how to use the perception demo components programmatically.
"""

import numpy as np
import matplotlib.pyplot as plt
from map_environment import MapEnvironment
from raycasting import LiDARSimulator
from feature_extraction import FeatureExtractor
from collision_detection import CollisionDetector
from visualization import Visualizer


def example_basic_scan():
    """Example: Perform a basic LiDAR scan and visualize."""
    print("Example 1: Basic LiDAR Scan")
    print("-" * 40)
    
    # Create environment
    env = MapEnvironment(width=10.0, height=10.0)
    
    # Create LiDAR simulator
    lidar = LiDARSimulator(num_rays=360, max_range=10.0)
    
    # Define robot pose
    robot_pose = np.array([3.0, 3.0, np.pi/4])  # x, y, theta
    
    # Perform scan
    angles, distances, points, hit_mask = lidar.scan(robot_pose, env)
    
    print(f"Detected {len(points)} points")
    print(f"Distance range: {distances.min():.2f}m to {distances.max():.2f}m")
    
    # Visualize
    vis = Visualizer(env)
    vis.update(
        robot_pose=robot_pose,
        robot_radius=0.3,
        lidar_angles=angles,
        lidar_distances=distances,
        lidar_points=points,
        show_rays=True
    )
    plt.savefig('example_basic_scan.png', dpi=150)
    print("Saved visualization to 'example_basic_scan.png'")
    plt.close()


def example_feature_extraction():
    """Example: Extract geometric features from scan."""
    print("\nExample 2: Feature Extraction")
    print("-" * 40)
    
    # Create components
    env = MapEnvironment(width=10.0, height=10.0)
    lidar = LiDARSimulator(num_rays=360, max_range=10.0)
    feature_extractor = FeatureExtractor()
    
    # Scan from a position
    robot_pose = np.array([7.0, 3.0, np.pi])
    angles, distances, points, hit_mask = lidar.scan(robot_pose, env)
    
    # Extract features
    corners, edges = feature_extractor.extract_features(points, distances)
    
    print(f"Extracted {len(corners)} corners")
    print(f"Extracted {len(edges)} edges")
    
    # Visualize with features
    vis = Visualizer(env)
    vis.update(
        robot_pose=robot_pose,
        robot_radius=0.3,
        lidar_points=points,
        corners=corners,
        edges=edges,
        show_rays=False
    )
    plt.savefig('example_features.png', dpi=150)
    print("Saved visualization to 'example_features.png'")
    plt.close()


def example_collision_detection():
    """Example: Check collision at various positions."""
    print("\nExample 3: Collision Detection")
    print("-" * 40)
    
    # Create environment and collision detector
    env = MapEnvironment(width=10.0, height=10.0)
    collision_detector = CollisionDetector(robot_radius=0.3)
    
    # Test positions
    test_positions = [
        (5.0, 5.0, "Center"),
        (0.2, 0.2, "Near corner"),
        (1.5, 1.5, "Near L-obstacle"),
        (7.5, 7.5, "Inside room"),
    ]
    
    for x, y, description in test_positions:
        pos = np.array([x, y])
        collision, penetration = collision_detector.check_collision(pos, env)
        
        status = "COLLISION" if collision else "Safe"
        if collision:
            print(f"  {description:20s} ({x:.1f}, {y:.1f}): {status} - penetration {penetration:.3f}m")
        else:
            print(f"  {description:20s} ({x:.1f}, {y:.1f}): {status}")


def example_path_checking():
    """Example: Check if a path is collision-free."""
    print("\nExample 4: Path Collision Checking")
    print("-" * 40)
    
    env = MapEnvironment(width=10.0, height=10.0)
    collision_detector = CollisionDetector(robot_radius=0.3)
    
    # Define paths to check
    paths = [
        ((2.0, 2.0), (8.0, 2.0), "Horizontal path"),
        ((2.0, 2.0), (2.0, 8.0), "Vertical path"),
        ((1.0, 1.0), (9.0, 9.0), "Diagonal path"),
    ]
    
    for start, end, description in paths:
        start_arr = np.array(start)
        end_arr = np.array(end)
        is_clear = collision_detector.is_path_clear(start_arr, end_arr, env, num_checks=20)
        
        status = "Clear" if is_clear else "Blocked"
        print(f"  {description:20s}: {status}")


def example_custom_map():
    """Example: Create a custom map with specific obstacles."""
    print("\nExample 5: Custom Map")
    print("-" * 40)
    
    # Create empty environment
    env = MapEnvironment(width=10.0, height=10.0)
    env.clear_obstacles()  # Remove default obstacles, keep boundary
    
    # Add custom obstacles
    # Vertical walls
    env.add_obstacle((3.0, 2.0), (3.0, 8.0))
    env.add_obstacle((7.0, 2.0), (7.0, 8.0))
    
    # Horizontal wall with gap
    env.add_obstacle((3.0, 5.0), (4.5, 5.0))
    env.add_obstacle((5.5, 5.0), (7.0, 5.0))
    
    print(f"Created custom map with {len(env.get_obstacles())} obstacles")
    
    # Scan and visualize
    lidar = LiDARSimulator(num_rays=180, max_range=10.0, fov=180.0)
    robot_pose = np.array([5.0, 3.0, np.pi/2])
    
    angles, distances, points, hit_mask = lidar.scan(robot_pose, env)
    
    vis = Visualizer(env)
    vis.update(
        robot_pose=robot_pose,
        robot_radius=0.3,
        lidar_angles=angles,
        lidar_distances=distances,
        lidar_points=points,
        show_rays=True
    )
    plt.savefig('example_custom_map.png', dpi=150)
    print("Saved visualization to 'example_custom_map.png'")
    plt.close()


def main():
    """Run all examples."""
    print("=" * 60)
    print("2D Environment Perception - Example Usage")
    print("=" * 60)
    print()
    
    try:
        example_basic_scan()
        example_feature_extraction()
        example_collision_detection()
        example_path_checking()
        example_custom_map()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

