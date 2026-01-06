# Algorithms Used in 2D Environment Perception Demo

This document lists all algorithms and computational methods used in this project.

## 1. Raycasting Algorithms

### 1.1 Ray-Line Segment Intersection
**Location:** `raycasting.py` → `_ray_segment_intersection()`

**Algorithm:** Parametric Line Intersection using Cross Product (2D Determinant Method)

**Description:**
- Uses parametric equations for both ray and line segment
- Ray: `P = ray_origin + t * ray_dir` (where t ≥ 0)
- Segment: `Q = seg_p1 + s * (seg_p2 - seg_p1)` (where 0 ≤ s ≤ 1)
- Solves system using 2D cross product (determinant) to find intersection parameters
- Validates intersection by checking parameter constraints

**Time Complexity:** O(1) per intersection check

**Mathematical Basis:**
- Cross product (determinant) for solving 2D linear system
- Parameter clamping for boundary validation

---

### 1.2 Raycasting for LiDAR Simulation
**Location:** `raycasting.py` → `scan()`

**Algorithm:** Multi-Ray Casting with Closest Hit Detection

**Description:**
- Emits multiple rays from robot pose at evenly spaced angles
- For each ray, tests intersection with all obstacles
- Selects closest intersection point (minimum distance)
- Returns point cloud with distances and angles

**Time Complexity:** O(N × M) where N = number of rays, M = number of obstacles

**Key Features:**
- Field-of-view (FOV) limiting (120° centered on robot direction)
- Maximum range clipping
- Optional Gaussian noise injection for realistic simulation

---

## 2. Feature Extraction Algorithms

### 2.1 Corner Detection
**Location:** `feature_extraction.py` → `_extract_corners()`

**Algorithm:** Discontinuity Detection + Angle-Based Corner Detection

**Description:**
- **Method 1 - Distance Discontinuity:** Detects sudden changes in LiDAR distance measurements
  - Compares `|distances[i] - distances[i-1]|` and `|distances[i+1] - distances[i]|`
  - Threshold-based detection
  
- **Method 2 - Angle Change Detection:**
  - Computes vectors between consecutive points: `v1 = points[i] - points[i-1]`, `v2 = points[i+1] - points[i]`
  - Normalizes vectors and computes angle using dot product: `angle = arccos(v1_norm · v2_norm)`
  - Detects corners when angle exceeds threshold (sharp turns)

**Time Complexity:** O(N) where N = number of points

**Mathematical Basis:**
- Vector normalization
- Dot product for angle computation: `cos(θ) = (v1 · v2) / (||v1|| × ||v2||)`
- Arccosine for angle extraction

---

### 2.2 Point Clustering/Segmentation
**Location:** `feature_extraction.py` → `_segment_points()`

**Algorithm:** Sequential Clustering Based on Spatial Continuity

**Description:**
- Iterates through points sequentially
- Groups consecutive points that are spatially continuous
- Continuity criteria:
  - Distance difference: `|distances[i] - distances[i-1]| < threshold`
  - Spatial distance: `||points[i] - points[i-1]|| < threshold`
- Creates new cluster when discontinuity detected

**Time Complexity:** O(N) where N = number of points

**Type:** Greedy clustering algorithm (single-pass)

---

### 2.3 Edge Detection via PCA Line Fitting
**Location:** `feature_extraction.py` → `_fit_line_segment()`

**Algorithm:** Principal Component Analysis (PCA) for Line Fitting

**Description:**
1. **Centroid Calculation:** `centroid = mean(points)`
2. **Covariance Matrix:** Computes 2×2 covariance matrix of centered points
3. **Eigenvalue Decomposition:** Finds principal direction (eigenvector with largest eigenvalue)
4. **Projection:** Projects all points onto principal direction
5. **Endpoint Extraction:** Finds min/max projections to determine line segment endpoints
6. **Validation:** Computes point-to-line distances and verifies mean distance < threshold

**Time Complexity:** O(N) where N = number of points in cluster

**Mathematical Basis:**
- PCA (Principal Component Analysis)
- Eigenvalue decomposition
- Orthogonal projection
- Point-to-line distance computation

**Alternative to:** RANSAC (simpler, faster for well-behaved data)

---

### 2.4 Point-to-Line Distance Computation
**Location:** `feature_extraction.py` → `_fit_line_segment()` (validation step)

**Algorithm:** Orthogonal Projection Distance

**Description:**
- Projects point onto line using dot product
- Computes distance from point to projected point
- Formula: `distance = ||point - (start + projection * line_dir)||`

**Time Complexity:** O(1) per point

---

## 3. Collision Detection Algorithms

### 3.1 Point-to-Line Segment Distance
**Location:** `collision_detection.py` → `_distance_point_to_segment()`

**Algorithm:** Orthogonal Projection with Parameter Clamping

**Description:**
1. Computes segment vector: `seg_vec = seg_p2 - seg_p1`
2. Projects point onto infinite line: `t = (point - seg_p1) · seg_vec / ||seg_vec||²`
3. Clamps parameter: `t = clip(t, 0, 1)` to stay within segment
4. Finds closest point: `closest = seg_p1 + t * seg_vec`
5. Returns distance: `||point - closest||`

**Time Complexity:** O(1) per segment

**Mathematical Basis:**
- Vector projection
- Parameter clamping
- Euclidean distance

---

### 3.2 Circular Robot Collision Detection
**Location:** `collision_detection.py` → `check_collision()`

**Algorithm:** Minimum Distance Comparison

**Description:**
- For each obstacle segment, computes distance from robot center to segment
- Compares distance with robot radius
- Collision if: `distance < robot_radius`
- Penetration depth: `penetration = robot_radius - distance`

**Time Complexity:** O(M) where M = number of obstacles

**Type:** Geometric distance-based collision detection

---

### 3.3 Path Collision Checking
**Location:** `collision_detection.py` → `is_path_clear()`

**Algorithm:** Discretized Path Sampling

**Description:**
- Samples multiple points along linear path from start to end
- Checks collision at each sampled point
- Returns false if any point is in collision

**Time Complexity:** O(K × M) where K = number of samples, M = number of obstacles

**Type:** Conservative collision checking (may miss some collisions if sampling is too sparse)

---

## 4. Computational Geometry Algorithms

### 4.1 Vector Operations
**Used Throughout:** All modules

**Operations:**
- Vector addition/subtraction
- Dot product: `a · b = a_x * b_x + a_y * b_y`
- Cross product (2D determinant): `det(a, b) = a_x * b_y - a_y * b_x`
- Vector normalization: `v_norm = v / ||v||`
- Euclidean distance: `||v|| = sqrt(v_x² + v_y²)`

---

### 4.2 Eigenvalue Decomposition
**Location:** `feature_extraction.py` → `_fit_line_segment()`

**Algorithm:** NumPy's `np.linalg.eig()` for 2×2 covariance matrix

**Purpose:** Find principal direction for line fitting

**Time Complexity:** O(1) for 2×2 matrix

---

### 4.3 Statistical Operations
**Used In:** Feature extraction, noise injection

**Operations:**
- Mean calculation: `mean = sum(points) / N`
- Covariance matrix computation
- Gaussian noise generation: `np.random.normal(0, std)`

---

## 5. Data Structures and Algorithms

### 5.1 Array Operations
**Library:** NumPy

**Operations:**
- Vectorized computations
- Array slicing and indexing
- Broadcasting

---

### 5.2 Spatial Data Organization
**Type:** Sequential point cloud (ordered by scan angle)

**Note:** No spatial indexing (KD-tree, grid) used - simple sequential processing

---

## Summary Table

| Algorithm | Module | Complexity | Type |
|-----------|--------|------------|------|
| Ray-Segment Intersection | raycasting.py | O(1) | Geometric |
| Multi-Ray Casting | raycasting.py | O(N×M) | Raycasting |
| Corner Detection | feature_extraction.py | O(N) | Feature Detection |
| Point Clustering | feature_extraction.py | O(N) | Clustering |
| PCA Line Fitting | feature_extraction.py | O(N) | Dimensionality Reduction |
| Point-to-Segment Distance | collision_detection.py | O(1) | Geometric |
| Circular Collision Detection | collision_detection.py | O(M) | Collision Detection |
| Path Collision Checking | collision_detection.py | O(K×M) | Path Planning |

Where:
- N = number of LiDAR points/rays
- M = number of obstacles
- K = number of path samples

---

## Algorithm Categories

1. **Geometric Algorithms:** Raycasting, intersection detection, distance computation
2. **Feature Detection:** Corner detection, edge extraction
3. **Dimensionality Reduction:** PCA for line fitting
4. **Clustering:** Sequential point clustering
5. **Collision Detection:** Distance-based geometric collision checking
6. **Statistical Methods:** Mean, covariance, Gaussian noise

---

## References and Related Algorithms

- **Raycasting:** Similar to DDA (Digital Differential Analyzer) line algorithm
- **PCA Line Fitting:** Alternative to RANSAC (faster, less robust to outliers)
- **Point-to-Line Distance:** Standard computational geometry algorithm
- **Corner Detection:** Similar to Harris corner detector (simplified version)

---

## Potential Algorithm Improvements

1. **Spatial Indexing:** Use KD-tree or grid for faster obstacle queries
2. **RANSAC:** More robust line fitting for noisy data
3. **Hough Transform:** Alternative edge detection method
4. **Bresenham's Algorithm:** For rasterized raycasting
5. **Sweep Line Algorithm:** For efficient segment intersection queries

