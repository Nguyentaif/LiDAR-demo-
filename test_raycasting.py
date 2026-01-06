"""
Test file for raycasting.py module
Tests all functions in the LiDARSimulator class.
"""

import numpy as np
import matplotlib.pyplot as plt
from map_environment import MapEnvironment
from raycasting import LiDARSimulator


def test_initialization():
    """Test LiDARSimulator initialization."""
    print("=" * 60)
    print("Test 1: Initialization")
    print("=" * 60)
    
    lidar = LiDARSimulator(
        num_rays=120,
        max_range=10.0,
        fov=120.0,
        noise_std=0.01
    )
    
    assert lidar.num_rays == 120, "num_rays should be 120"
    assert lidar.max_range == 10.0, "max_range should be 10.0"
    assert np.isclose(lidar.fov, np.deg2rad(120.0)), "fov should be 120 degrees in radians"
    assert lidar.noise_std == 0.01, "noise_std should be 0.01"
    
    print("✓ Initialization test passed")
    print(f"  - num_rays: {lidar.num_rays}")
    print(f"  - max_range: {lidar.max_range}")
    print(f"  - fov: {np.rad2deg(lidar.fov):.1f} degrees")
    print(f"  - noise_std: {lidar.noise_std}")
    print()


def test_ray_segment_intersection():
    """Test ray-segment intersection function."""
    print("=" * 60)
    print("Test 2: Ray-Segment Intersection")
    print("=" * 60)
    
    lidar = LiDARSimulator()
    
    # Test case 1: Simple intersection
    ray_origin = np.array([0.0, 0.0])
    ray_dir = np.array([1.0, 0.0])  # Ray pointing right
    seg_p1 = np.array([2.0, -1.0])
    seg_p2 = np.array([2.0, 1.0])  # Vertical segment at x=2
    
    intersection = lidar._ray_segment_intersection(ray_origin, ray_dir, seg_p1, seg_p2)
    assert intersection is not None, "Should find intersection"
    assert np.isclose(intersection[0], 2.0), "Intersection x should be 2.0"
    assert np.isclose(intersection[1], 0.0), "Intersection y should be 0.0"
    print("✓ Test 2.1: Simple intersection passed")
    
    # Test case 2: No intersection (ray misses segment)
    ray_dir = np.array([0.0, 1.0])  # Ray pointing up
    intersection = lidar._ray_segment_intersection(ray_origin, ray_dir, seg_p1, seg_p2)
    assert intersection is None, "Should not find intersection"
    print("✓ Test 2.2: No intersection (miss) passed")
    
    # Test case 3: Ray behind origin (negative t)
    ray_origin = np.array([3.0, 0.0])
    ray_dir = np.array([-1.0, 0.0])  # Ray pointing left
    intersection = lidar._ray_segment_intersection(ray_origin, ray_dir, seg_p1, seg_p2)
    assert intersection is None, "Should not find intersection (ray goes backward)"
    print("✓ Test 2.3: Ray behind origin passed")
    
    # Test case 4: Segment endpoint intersection
    ray_origin = np.array([0.0, 0.0])
    ray_dir = np.array([1.0, 1.0])
    ray_dir = ray_dir / np.linalg.norm(ray_dir)  # Normalize
    seg_p1 = np.array([2.0, 2.0])
    seg_p2 = np.array([4.0, 4.0])
    intersection = lidar._ray_segment_intersection(ray_origin, ray_dir, seg_p1, seg_p2)
    assert intersection is not None, "Should find intersection at segment start"
    print("✓ Test 2.4: Segment endpoint intersection passed")
    
    # Test case 5: Parallel lines (no intersection)
    ray_dir = np.array([1.0, 0.0])
    seg_p1 = np.array([0.0, 1.0])
    seg_p2 = np.array([5.0, 1.0])  # Horizontal segment
    intersection = lidar._ray_segment_intersection(ray_origin, ray_dir, seg_p1, seg_p2)
    assert intersection is None, "Should not find intersection (parallel lines)"
    print("✓ Test 2.5: Parallel lines passed")
    
    print()


def test_scan_function():
    """Test the scan function."""
    print("=" * 60)
    print("Test 3: Scan Function")
    print("=" * 60)
    
    # Create simple environment
    env = MapEnvironment(width=10.0, height=10.0)
    env.clear_obstacles()
    # Add a simple obstacle
    env.add_obstacle((2.0, 2.0), (8.0, 2.0))  # Horizontal wall
    
    lidar = LiDARSimulator(num_rays=120, max_range=10.0, fov=120.0, noise_std=0.0)
    
    # Test scan from center
    pose = np.array([5.0, 5.0, 0.0])  # Facing right
    angles, distances, points, hit_mask = lidar.scan(pose, env)
    
    assert len(angles) == 120, "Should return 120 angles"
    assert len(distances) == 120, "Should return 120 distances"
    assert len(points) == 120, "Should return 120 points"
    assert points.shape == (120, 2), "Points should be Nx2 array"
    
    print("✓ Test 3.1: Scan output dimensions passed")
    print(f"  - Angles: {len(angles)}")
    print(f"  - Distances: {len(distances)}")
    print(f"  - Points: {points.shape}")
    
    # Check that angles are in correct range
    start_angle = pose[2] - lidar.fov / 2
    end_angle = pose[2] + lidar.fov / 2
    assert np.all(angles >= start_angle - 1e-6), "Angles should be >= start_angle"
    assert np.all(angles <= end_angle + 1e-6), "Angles should be <= end_angle"
    print("✓ Test 3.2: Angle range validation passed")
    
    # Check that distances are within max_range
    assert np.all(distances <= lidar.max_range + 1e-6), "Distances should be <= max_range"
    assert np.all(distances >= 0), "Distances should be >= 0"
    print("✓ Test 3.3: Distance range validation passed")
    
    # Check that some rays hit the obstacle (distance < max_range)
    hits = np.sum(distances < lidar.max_range - 0.1)
    assert hits > 0, "Some rays should hit obstacles"
    print(f"✓ Test 3.4: Obstacle detection passed ({hits} rays hit obstacles)")
    
    # Check hit_mask
    assert len(hit_mask) == len(angles), "hit_mask should have same length as angles"
    assert np.sum(hit_mask) == hits, "hit_mask should match distance-based hit detection"
    assert np.all(distances[hit_mask] < lidar.max_range - 0.1), "All hit_mask=True should have distance < max_range"
    print(f"✓ Test 3.5: Hit mask validation passed ({np.sum(hit_mask)} hits detected)")
    
    print()


def test_scan_with_noise():
    """Test scan function with noise."""
    print("=" * 60)
    print("Test 4: Scan with Noise")
    print("=" * 60)
    
    env = MapEnvironment(width=10.0, height=10.0)
    lidar_no_noise = LiDARSimulator(num_rays=10, max_range=10.0, fov=120.0, noise_std=0.0)
    lidar_with_noise = LiDARSimulator(num_rays=10, max_range=10.0, fov=120.0, noise_std=0.1)
    
    pose = np.array([5.0, 5.0, 0.0])
    
    angles1, distances1, _, _ = lidar_no_noise.scan(pose, env)
    angles2, distances2, _, _ = lidar_with_noise.scan(pose, env)
    
    # Angles should be the same (noise only affects distances)
    assert np.allclose(angles1, angles2), "Angles should be identical"
    print("✓ Test 4.1: Angles unchanged by noise passed")
    
    # Distances should be different (with some randomness)
    # Note: This test might occasionally fail due to randomness, but very unlikely
    differences = np.abs(distances1 - distances2)
    max_diff = np.max(differences)
    assert max_diff > 0.01, "Noise should affect distances"
    print(f"✓ Test 4.2: Noise affects distances passed (max difference: {max_diff:.4f})")
    
    print()


def test_get_ray_endpoints():
    """Test get_ray_endpoints function."""
    print("=" * 60)
    print("Test 5: Get Ray Endpoints")
    print("=" * 60)
    
    lidar = LiDARSimulator()
    
    pose = np.array([0.0, 0.0, 0.0])
    angles = np.array([0.0, np.pi/4, np.pi/2])
    distances = np.array([5.0, 3.0, 2.0])
    
    endpoints = lidar.get_ray_endpoints(pose, angles, distances)
    
    assert endpoints.shape == (3, 2), "Endpoints should be Nx2 array"
    
    # Check first endpoint (angle=0, distance=5)
    expected = np.array([5.0, 0.0])
    assert np.allclose(endpoints[0], expected), "First endpoint should be (5, 0)"
    print("✓ Test 5.1: Endpoint calculation passed")
    
    # Check that endpoints are correct distance from origin
    for i, (angle, dist) in enumerate(zip(angles, distances)):
        computed_dist = np.linalg.norm(endpoints[i] - pose[:2])
        assert np.isclose(computed_dist, dist), f"Endpoint {i} distance should match"
    print("✓ Test 5.2: Endpoint distances validation passed")
    
    print()


def test_fov_limitation():
    """Test that FOV limits the scan range."""
    print("=" * 60)
    print("Test 6: FOV Limitation")
    print("=" * 60)
    
    env = MapEnvironment(width=10.0, height=10.0)
    
    # Test with 120-degree FOV
    lidar = LiDARSimulator(num_rays=120, max_range=10.0, fov=120.0, noise_std=0.0)
    pose = np.array([5.0, 5.0, np.pi/2])  # Facing up (90 degrees)
    
    angles, _, _, _ = lidar.scan(pose, env)
    
    # FOV should be centered on robot direction
    expected_start = pose[2] - np.deg2rad(120.0) / 2
    expected_end = pose[2] + np.deg2rad(120.0) / 2
    
    assert np.isclose(angles[0], expected_start, atol=1e-3), "First angle should match FOV start"
    assert np.isclose(angles[-1], expected_end, atol=1e-3), "Last angle should match FOV end"
    
    angle_span = angles[-1] - angles[0]
    expected_span = np.deg2rad(120.0)
    assert np.isclose(angle_span, expected_span, atol=1e-3), "Angle span should match FOV"
    
    print("✓ Test 6.1: FOV centering passed")
    print(f"  - Robot direction: {np.rad2deg(pose[2]):.1f}°")
    print(f"  - Scan range: {np.rad2deg(angles[0]):.1f}° to {np.rad2deg(angles[-1]):.1f}°")
    print(f"  - FOV span: {np.rad2deg(angle_span):.1f}°")
    
    print()


def visualize_test():
    """Visualize raycasting results."""
    print("=" * 60)
    print("Test 7: Visualization")
    print("=" * 60)
    
    env = MapEnvironment(width=10.0, height=10.0)
    lidar = LiDARSimulator(num_rays=120, max_range=10.0, fov=120.0, noise_std=0.01)
    
    # Test from different poses
    poses = [
        np.array([5.0, 5.0, 0.0]),      # Center, facing right
        np.array([2.0, 2.0, np.pi/4]), # Corner, facing diagonal
        np.array([8.0, 3.0, np.pi]),   # Right side, facing left
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, pose in enumerate(poses):
        ax = axes[idx]
        
        # Draw obstacles
        obstacles = env.get_obstacles()
        for p1, p2 in obstacles:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k-', linewidth=2)
        
        # Perform scan
        angles, distances, points, hit_mask = lidar.scan(pose, env)
        
        # Draw robot
        ax.plot(pose[0], pose[1], 'bo', markersize=10, label='Robot')
        
        # Draw direction indicator
        dir_length = 0.5
        dx = dir_length * np.cos(pose[2])
        dy = dir_length * np.sin(pose[2])
        ax.arrow(pose[0], pose[1], dx, dy, head_width=0.2, head_length=0.15,
                fc='blue', ec='blue')
        
        # Draw rays (subsample for clarity)
        step = max(1, len(angles) // 30)
        for i in range(0, len(angles), step):
            angle = angles[i]
            dist = distances[i]
            end_x = pose[0] + dist * np.cos(angle)
            end_y = pose[1] + dist * np.sin(angle)
            ax.plot([pose[0], end_x], [pose[1], end_y], 'c-', alpha=0.3, linewidth=0.5)
        
        # Draw detected points
        ax.plot(points[:, 0], points[:, 1], 'r.', markersize=3, alpha=0.6, label='Points')
        
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Pose: ({pose[0]:.1f}, {pose[1]:.1f}), θ={np.rad2deg(pose[2]):.0f}°')
        if idx == 0:
            ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('test_raycasting_visualization.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to 'test_raycasting_visualization.png'")
    print()


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RAYCASTING MODULE TEST SUITE")
    print("=" * 60 + "\n")
    
    try:
        test_initialization()
        test_ray_segment_intersection()
        test_scan_function()
        test_scan_with_noise()
        test_get_ray_endpoints()
        test_fov_limitation()
        visualize_test()
        
        print("=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()

