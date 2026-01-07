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
import time
from datetime import datetime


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
            fov=90.0,
            noise_std=0.01
        )
        
        #self.feature_extractor = FeatureExtractor(
            #corner_threshold=0.3,
            #edge_distance_threshold=0.1,
            #edge_min_points=5,
            #discontinuity_threshold=0.5
        #)
        
        self.collision_detector = CollisionDetector(
            robot_radius=self.robot_radius
        )
        
        # Initialize visualization
        self.visualizer = InteractiveVisualizer(self.environment)
        self.visualizer.set_click_callback(self.on_click)
        
        # State variables
        self.show_rays = True  # Always show rays
        self.auto_rotate = False
        self.rotation_speed = 0.05  # radians per frame
        self.rotation_timer = None
        
        # Logging setup
        self.log_file = f"lidar_hits_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self.log_hits = True
        self._initialize_log()
        
        # Connect keyboard events
        self.visualizer.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        

        print(f"Logging LiDAR hits to: {self.log_file}")
        
    
    def _initialize_log(self):
        """Initialize the log file with header."""
        with open(self.log_file, 'w') as f:
            f.write("LiDAR Hit Log\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("Format: [Timestamp] Robot Pose (x, y, theta) | Ray Angle | Distance | Hit Point (x, y)\n")
            
    
    def _log_hits(self, robot_pose, hit_data):
        """
        Log all LiDAR hits to file.
        
        Args:
            robot_pose: Robot pose [x, y, theta]
            hit_data: List of dicts with 'angle', 'distance', 'point' for each hit
        """
        if not self.log_hits or len(hit_data) == 0:
            return
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        x, y, theta = robot_pose
        theta_deg = np.rad2deg(theta)
        
        with open(self.log_file, 'a') as f:
            f.write(f"\n--- Scan at {timestamp} ---\n")
            f.write(f"Robot Pose: x={x:.3f}m, y={y:.3f}m, theta={theta_deg:.1f}°\n")
            f.write(f"Total Hits: {len(hit_data)}\n")
            f.write("-" * 80 + "\n")
            
            for i, hit in enumerate(hit_data):
                angle_deg = np.rad2deg(hit['angle'])
                dist = hit['distance']
                point = hit['point']
                f.write(f"  Hit #{i+1:3d}: Angle={angle_deg:7.2f}° | Distance={dist:.3f}m | "
                       f"Point=({point[0]:.3f}, {point[1]:.3f})\n")
            
            f.write("\n")
    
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
            # Rays are now always visible, but keep the key for future use
            print("Rays are always visible in this mode")
            # self.show_rays = not self.show_rays
            # print(f"Ray visualization: {'ON' if self.show_rays else 'OFF'}")
            # self.update()
        elif event.key == 'a':
            self.auto_rotate = not self.auto_rotate
            print(f"Auto-rotation: {'ON' if self.auto_rotate else 'OFF'}")
            if self.auto_rotate:
                self.start_auto_rotation()
        elif event.key == 'c':
            self.visualizer.clear_accumulated_map()
            print("Accumulated map cleared. Start scanning to rebuild the map!")
            self.update()
        elif event.key == 'w':
            self.visualizer.toggle_walls()
            print(f"Wall visibility: {'ON' if self.visualizer.show_walls else 'OFF'}")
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
        if self.rotation_timer is not None:
            self.rotation_timer.stop()
            self.rotation_timer = None
        
        if self.auto_rotate:
            # Use a timer instead of draw_event to avoid recursion
            self.rotation_timer = self.visualizer.fig.canvas.new_timer(interval=50)  # 50ms = ~20fps
            self.rotation_timer.add_callback(self._rotate_step)
            self.rotation_timer.start()
    
    def _rotate_step(self):
        """Perform one rotation step."""
        if not self.auto_rotate:
            if self.rotation_timer is not None:
                self.rotation_timer.stop()
            return
        
        self.robot_pose[2] += self.rotation_speed
        self.robot_pose[2] = self.robot_pose[2] % (2 * np.pi)
        self.update()
    
    def update(self):
        """Update all sensors and visualization."""
        # Perform LiDAR scan - returns all angles/distances for viz, hit_data for logging
        angles, distances, hit_data = self.lidar.scan(self.robot_pose, self.environment)
        
        # Extract points from hit_data
        points = np.array([hit['point'] for hit in hit_data]) if hit_data else np.empty((0, 2))
        
        # Log hits to file
        if len(hit_data) > 0:
            self._log_hits(self.robot_pose, hit_data)
        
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
            #corners=corners,
            #edges=edges,
            collision=collision,
            show_rays=True,  # Always show rays
            max_rays_display=360  # Show all rays for complete visualization
        )
        
        # Print scan header
        print(f"Scan at Pose: ({self.robot_pose[0]:.2f}, {self.robot_pose[1]:.2f}, {np.rad2deg(self.robot_pose[2]):.0f}°) | "
              f"Total Hits: {len(hit_data)}")
        
        # Print each ray with distance and angle
        if len(hit_data) > 0:
            for i, hit in enumerate(hit_data, 1):
                angle_deg = np.rad2deg(hit['angle'])
                distance = hit['distance']
                print(f"Ray {i:3d}: Distance={distance:.3f}m, Angle={angle_deg:7.2f}°")
        
        

    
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

