# 2D Environment Perception Demo

A lightweight SLAM-style perception demo featuring raycasting-based LiDAR simulation, geometric feature extraction, and collision detection.

## Features

- **Raycasting LiDAR Simulation**: Simulates a 2D LiDAR sensor by emitting rays from a robot pose and computing intersections with obstacles
- **Geometric Feature Extraction**: Detects edges and corners from simulated point cloud data
- **Collision Detection**: Circular robot body collision checking with map obstacles
- **Interactive Visualization**: Real-time visualization of the environment, robot, rays, and detected features

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python demo.py
```

## Controls

- Use arrow keys or click on the map to move the robot
- The demo will show:
  - Map obstacles (black)
  - Robot position and orientation (blue circle with direction)
  - LiDAR rays (light blue lines)
  - Detected LiDAR points (red dots)
  - Extracted corners (yellow markers)
  - Extracted edges (green lines)
  - Collision warnings (red highlight when robot collides with obstacles)

## Project Structure

- `map_environment.py`: Map representation and obstacle definitions
- `raycasting.py`: 2D LiDAR simulation using raycasting
- `feature_extraction.py`: Geometric feature detection (edges and corners)
- `collision_detection.py`: Circular robot collision checking
- `visualization.py`: Matplotlib-based visualization system
- `demo.py`: Main demo application

## Technical Details

### Raycasting
- Emits multiple rays (default: 360 rays over 360°)
- Computes ray-line segment intersections using parametric equations
- Returns distance and angle for each ray hit

### Feature Extraction
- **Edge Detection**: Uses RANSAC to fit line segments to point clusters
- **Corner Detection**: Identifies discontinuities and intersection points in the scan data

### Collision Detection
- Models robot as a circular body with configurable radius
- Checks for circle-line segment intersections with all map obstacles
- Reports collision status and penetration depth

## License

MIT License

