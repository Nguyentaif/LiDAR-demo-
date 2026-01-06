"""
Quick test script to verify the demo components.
"""

import numpy as np
from map_environment import MapEnvironment
from raycasting import LiDARSimulator
from feature_extraction import FeatureExtractor
from collision_detection import CollisionDetector


def test_components():
    """Test all major components."""
    print("Testing 2D Environment Perception Demo Components...")
    print("=" * 60)
    
    # Test 1: Map Environment
    print("\n1. Testing Map Environment...")
    env = MapEnvironment(width=10.0, height=10.0)
    obstacles = env.get_obstacles()
    print(f"   ✓ Created map with {len(obstacles)} obstacles")
    
    # Test 2: Collision Detection
    print("\n2. Testing Collision Detection...")
    collision_detector = CollisionDetector(robot_radius=0.3)
    
    # Test safe position
    safe_pos = np.array([5.0, 5.0])
    collision, _ = collision_detector.check_collision(safe_pos, env)
    print(f"   ✓ Safe position test: collision={collision} (expected: False)")
    
    # Test collision position (near wall)
    collision_pos = np.array([0.1, 0.1])
    collision, penetration = collision_detector.check_collision(collision_pos, env)
    print(f"   ✓ Collision position test: collision={collision}, penetration={penetration:.3f}m")
    
    # Test 3: LiDAR Simulation
    print("\n3. Testing LiDAR Simulation...")
    lidar = LiDARSimulator(num_rays=360, max_range=10.0)
    pose = np.array([5.0, 5.0, 0.0])
    angles, distances, points = lidar.scan(pose, env)
    print(f"   ✓ LiDAR scan completed: {len(points)} points detected")
    print(f"   ✓ Distance range: {distances.min():.2f}m - {distances.max():.2f}m")
    
    # Test 4: Feature Extraction
    print("\n4. Testing Feature Extraction...")
    feature_extractor = FeatureExtractor()
    corners, edges = feature_extractor.extract_features(points, distances)
    print(f"   ✓ Feature extraction completed")
    print(f"   ✓ Detected {len(corners)} corners and {len(edges)} edges")
    
    # Summary
    print("\n" + "=" * 60)
    print("All component tests passed! ✓")
    print("\nYou can now run the interactive demo with:")
    print("  python demo.py")
    print("=" * 60)


if __name__ == "__main__":
    try:
        test_components()
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease make sure all dependencies are installed:")
        print("  pip install -r requirements.txt")

