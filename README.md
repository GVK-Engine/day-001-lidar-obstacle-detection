# Day 1: LiDAR Obstacle Detection Pipeline

**Vamshikrishna Gadde | MS Robotics and Autonomous Systems, ASU, Dec 2026**

---

## The Problem

A LiDAR sensor returns 100,000 floating points in 3D space per scan. No labels. No object names. Just coordinates.

A self-driving car staring at raw point cloud data cannot brake for a pedestrian it does not know exists. This pipeline goes from a raw binary file to labeled 3D bounding boxes in real time.

---

## Pipeline

```
Raw KITTI .bin
    |
    v
ROI Crop            x: 0-60m, y: +/-20m, z: -3 to 2m
    |
    v
Voxel Downsample    120k points to ~15k, 0.2m cube per point
    |
    v
RANSAC Ground       1000 iterations, 0.3m threshold
    |
    v
DBSCAN Cluster      eps=0.6m, min 10 points per cluster
    |
    v
Bounding Boxes      15 to 3000 points per valid cluster
    |
    v
Open3D Viewer       interactive 3D visualization
```

---

## The Finding: Voxel Size Has Safety Consequences

Most implementations pick a voxel size and move on. I tested three across 10 frames.

| Voxel | Runtime | Clusters | Verdict |
|-------|---------|----------|---------|
| 0.1m | 9.2ms | 5.0 | Minimal gain over 0.2m |
| **0.2m** | **8.3ms** | **4.9** | **Optimal** |
| 0.4m | 6.7ms | 8.5 | Creates ghost detections |

At 0.4m the pipeline finds 8.5 clusters when 3 to 4 real objects exist. Those extra detections are objects that do not exist on the road. In a deployed system they cause unnecessary emergency braking. The 1.6ms speed gain is not worth that risk.

voxel=0.2m is the only setting that is fast enough for real-time and accurate enough for safe operation.

---

## Results

### Demo: 3 Known Objects at Exact Positions

```
Cluster 0:  (15.1, -2.0, -0.8)  4.3 x 1.7 x 1.1m  Car
Cluster 1:  (30.2,  3.0, -0.8)  4.1 x 1.8 x 1.1m  Car
Cluster 2:  ( 8.0, -4.0, -0.6)  0.5 x 0.5 x 1.4m  Pedestrian

Detected: 3    Runtime: 16.9ms
```

![Demo result 3D viewer](ScreenCapture_2026-05-15-22-02-26.png)

![Demo result alternate view](ScreenCapture_2026-05-15-22-02-34.png)

---

### Real KITTI Data: 2011_09_26_drive_0001, Frame 1

Velodyne HDL-64E, Karlsruhe Germany, 2011.

```
Input:       121,151 points
After ROI:    59,923 points
After voxel:  15,759 points
Ground:        9,507 points removed
Objects:       6,252 points remaining

Detected: 28 objects    Runtime: 86.3ms
```

Sample detections:

```
ID    Distance    Size (L x W x H)    Class
 0      29.3m    2.8 x 1.5 x 1.5m    Cyclist
 7      20.0m    0.5 x 0.2 x 1.6m    Person
 8      21.6m    7.7 x 4.5 x 2.7m    Car
 9      25.2m    4.2 x 1.9 x 1.7m    Car
18      21.6m    0.4 x 0.5 x 1.8m    Person
```

![Real KITTI result 3D viewer](ScreenCapture_2026-05-15-21-57-10.png)

---

## Runtime Notes

Demo runs at 16.9ms, inside the 50ms constraint for a 20Hz LiDAR.
Real KITTI runs at 86.3ms on CPU. The larger point cloud (121k vs 20k) explains the gap.

---

## What I Learned

RANSAC ground removal is sensitive to the distance threshold. Too small and bumpy road surfaces leak into the object cloud. Too large and low vehicles get removed as ground. The right value comes from examining actual failure cases, not nominal results.

DBSCAN eps and voxel size are not independent. At voxel=0.4m the point spacing changes enough that eps=0.6m starts merging adjacent cars. Both parameters must be chosen together.

---

## Run It

```bash
git clone https://github.com/GVK-Engine/day-001-lidar-obstacle-detection
cd day-001-lidar-obstacle-detection
pip install -r requirements.txt

py -3.11 my_pipeline.py      # demo, no dataset needed
py -3.11 benchmark.py        # voxel trade-off analysis
py -3.11 run_kitti.py        # real KITTI data (update path first)
```

KITTI download (free after registration):
https://www.cvlibs.net/datasets/kitti/raw_data.php
Sequence: 2011_09_26_drive_0001

---

## Stack

`Python 3.11` `Open3D 0.19` `NumPy` `SciPy` `KITTI`
