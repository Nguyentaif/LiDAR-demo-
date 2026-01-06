"""
Main Demo Application
Interactive 2D environment perception demo with raycasting, feature extraction, and collision detection.
"""

import numpy as np
import matplotlib.pyplot as plt
from map_environment import MapEnvironment
from raycasting import LiDARSimulator
#from feature_extraction import FeatureExtractor
from collision_detection import CollisionDetector
from visualization import InteractiveVisualizer


class PerceptionDemo:
    """
    Main demo application integrating all perception components.
    """
    
    def __init__(self):
        """Initialize the perception demo."""
        # Create environment
        self.environment = MapEnvironment(width=10.0, height=10.0)
        
        # Initialize robot state
        self.robot_pose = np.array([5.0, 5.0, 0.0])  # [x, y, theta]
        self.robot_radius = 0.3
        
        # Initialize sensors and detectors
        self.lidar = LiDARSimulator(
            num_rays=6,
            max_range=2.0,
            fov=120.0,
            noise_std=0.01
        )
        
        #self.feature_extractor = FeatureExtractor(
        #    corner_threshold=0.3,
        #    edge_distance_threshold=0.1,
        #    edge_min_points=5,
        #    discontinuity_threshold=0.5
        #)
        
        self.collision_detector = CollisionDetector(
            robot_radius=self.robot_radius
        )
        
        # Initialize visualization
        self.visualizer = InteractiveVisualizer(self.environment)
        self.visualizer.set_click_callback(self.on_click)
        
        # State variables
        self.show_rays = True
        self.auto_rotate = False
        self.rotation_speed = 0.05  # radians per frame
        self.auto_rotate_timer = None  # Timer for auto-rotation
        
        # Connect keyboard events
        self.visualizer.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        print("=" * 60)
        print("2D Environment Perception Demo")
        print("=" * 60)
        print("\nControls:")
        print("  - Press 'r' to toggle ray visualization")
        print("  - Press 'a' to toggle auto-rotation")
        print("  - Press 'c' to clear LiDAR point history")
        print("  - Press arrow keys to move robot manually")
        print("  - Press 'q' to quit")
        print("\nFeatures:")
        print("  - Real-time LiDAR simulation with raycasting")
        print("  - Geometric feature extraction (edges and corners)")
        print("  - Collision detection with circular robot body")
        print("=" * 60)
        print()
    
    def on_click(self, x, y):
        """
        Handle mouse click events.
        
        Args:
            x: Click x-coordinate
            y: Click y-coordinate
        """
        if x is None or y is None:
            return
        
        # Check if target position is valid
        target = np.array([x, y])
        
        if not self.environment.is_point_in_bounds(target):
            print(f"Target position ({x:.2f}, {y:.2f}) is out of bounds")
            return
        
        # Check if target is collision-free
        collision, _ = self.collision_detector.check_collision(target, self.environment)
        
        if collision:
            print(f"Cannot move to ({x:.2f}, {y:.2f}) - collision detected")
            return
        
        # Update robot position and orientation
        dx = x - self.robot_pose[0]
        dy = y - self.robot_pose[1]
        theta = np.arctan2(dy, dx)
        
        self.robot_pose = np.array([x, y, theta])
        print(f"Robot moved to ({x:.2f}, {y:.2f}), theta={np.rad2deg(theta):.1f}°")
        
        # Update visualization
        self.update()
    
    def on_key_press(self, event):
        """
        Handle keyboard events.
        
        Args:
            event: Keyboard event
        """
        if event.key == 'q':
            print("Quitting demo...")
            plt.close('all')
            return
        elif event.key == 'r':
            self.show_rays = not self.show_rays
            print(f"Ray visualization: {'ON' if self.show_rays else 'OFF'}")
            self.update()
        elif event.key == 'a':
            self.auto_rotate = not self.auto_rotate
            print(f"Auto-rotation: {'ON' if self.auto_rotate else 'OFF'}")
            if self.auto_rotate:
                self.start_auto_rotation()
        elif event.key == 'c':
            self.visualizer.clear_point_history()
            self.update()
        elif event.key in ['up', 'down', 'left', 'right']:
            self.move_robot(event.key)
    
    def move_robot(self, direction: str):
        """
        Move robot in specified direction.
        
        Args:
            direction: 'up', 'down', 'left', or 'right'
        """
        step_size = 0.2
        
        if direction == 'up':
            dx, dy = 0, step_size
            theta = np.pi / 2
        elif direction == 'down':
            dx, dy = 0, -step_size
            theta = -np.pi / 2
        elif direction == 'left':
            dx, dy = -step_size, 0
            theta = np.pi
        elif direction == 'right':
            dx, dy = step_size, 0
            theta = 0
        else:
            return
        
        # New position
        new_x = self.robot_pose[0] + dx
        new_y = self.robot_pose[1] + dy
        new_pos = np.array([new_x, new_y])
        
        # Check bounds and collision
        if not self.environment.is_point_in_bounds(new_pos):
            print("Cannot move - out of bounds")
            return
        
        collision, _ = self.collision_detector.check_collision(new_pos, self.environment)
        if collision:
            print("Cannot move - collision detected")
            return
        
        self.robot_pose = np.array([new_x, new_y, theta])
        self.update()
    
    def start_auto_rotation(self):
        """Start automatic rotation animation."""
        if not self.auto_rotate:
            # Stop timer if auto-rotate is disabled
            if self.auto_rotate_timer is not None:
                self.auto_rotate_timer.stop()
                self.auto_rotate_timer = None
            return
        
        # Rotate robot
        self.robot_pose[2] += self.rotation_speed
        self.robot_pose[2] = self.robot_pose[2] % (2 * np.pi)
        self.update()
        
        # Schedule next rotation using timer (avoids recursion)
        if self.auto_rotate:
            import matplotlib
            if self.auto_rotate_timer is None:
                self.auto_rotate_timer = self.visualizer.fig.canvas.new_timer(
                    interval=50  # 50ms = ~20 FPS
                )
                self.auto_rotate_timer.add_callback(self.start_auto_rotation)
                self.auto_rotate_timer.start()
    
    def update(self):
        """Update all sensors and visualization."""
        # Perform LiDAR scan
        angles, distances, points, hit_mask = self.lidar.scan(self.robot_pose, self.environment)
        
        # Log ray hits in real-time
        num_hits = np.sum(hit_mask)
        if num_hits > 0:
            hit_distances = distances[hit_mask]
            hit_angles_deg = np.rad2deg(angles[hit_mask])
            hit_points = points[hit_mask]
            
            print(f"\nRAY HITS DETECTED: {num_hits}/{len(angles)} rays hit obstacles")
            for i, (angle_deg, dist, point) in enumerate(zip(hit_angles_deg, hit_distances, hit_points)):
                print(f"   Ray {i+1}: Angle={angle_deg:6.1f}° | Distance={dist:5.2f}m | Hit at ({point[0]:5.2f}, {point[1]:5.2f})")
        
        # Extract features
        #corners, edges = self.feature_extractor.extract_features(points, distances)
        
        # Check collision
        collision, penetration = self.collision_detector.check_collision(
            self.robot_pose[:2], self.environment
        )
        
        if collision:
            print(f"WARNING: Collision detected! Penetration depth: {penetration:.3f}m")
        
        # Update visualization
        self.visualizer.update(
            robot_pose=self.robot_pose,
            robot_radius=self.robot_radius,
            lidar_angles=angles,
            lidar_distances=distances,
            lidar_points=points,
            lidar_hit_mask=hit_mask,
            #corners=corners,
            #edges=edges,
            collision=collision,
            show_rays=self.show_rays,
            max_rays_display=180
        )
        
        # Print statistics
        print(f"Scan Summary: {len(points)} total points | "
              f"{num_hits} hits | {len(points) - num_hits} max-range | "
              f"Status: {'COLLISION' if collision else 'Safe'}")
    
    def run(self):
        """Run the demo."""
        # Initial update
        self.update()
        
        # Show visualization
        print("\nDemo running. Interact with the visualization window.")
        self.visualizer.show()


def main():
    """Main entry point."""
    try:
        demo = PerceptionDemo()
        demo.run()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

