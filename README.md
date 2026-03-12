# Camera Control GUI Framework

This project provides a modular Python framework for controlling cameras via a graphical user interface (GUI).
The system is designed to allow easy integration of additional cameras, modification of processing pipelines, and clear separation between GUI logic, hardware access, and data handling.

The architecture separates the following responsibilities:

* **GUI / Application Control**
* **Camera Workers**
* **Hardware Interface (C++ Wrapper)**
* **Data Storage**

---

# Project Structure

```
project/
│
├── main.py
├── camera_app.py
├── camera_worker.py
│
├── cam_wrapper.cpp
├── mycam.pyd
│
├── cpp/
│
├── save_dir/
│   ├── cam1/
│   └── cam2/
│
└── README.md
```

---

# Component Overview

## 1. main.py

`main.py` is the **entry point of the application**.

Responsibilities:

* Start the application
* Initialize the GUI
* Create camera workers
* Connect all components

Typical workflow:

```
Start application
      │
Initialize GUI
      │
Create camera workers
      │
Start camera acquisition
```

---

# 2. camera_app.py

This module contains the **GUI logic**.

Responsibilities:

* GUI creation
* Displaying camera images
* User interaction
* Triggering camera actions

The GUI **does not directly communicate with camera hardware**.
Instead, it communicates with the **camera workers**.

This keeps the GUI responsive and independent of hardware implementation.

---

# 3. camera_worker.py

The camera worker is responsible for **camera communication and image acquisition**.

Each worker typically runs in a **separate thread** and performs:

* camera initialization
* continuous frame acquisition
* forwarding frames to the GUI
* saving raw camera data

Typical responsibilities:

```
Initialize camera
Acquire frame
Send frame to GUI
Save frame to disk
```

This design allows multiple cameras to run **in parallel without blocking the GUI**.

---

# 4. C++ Camera Interface

The actual hardware communication is implemented in C++.

Files involved:

```
cam_wrapper.cpp
mycam.pyd
```

### cam_wrapper.cpp

Contains the C++ interface to the camera SDK.

Responsibilities:

* low-level camera control
* frame acquisition
* exposure and camera settings
* providing frames to Python

### mycam.pyd

Compiled Python module created from the C++ wrapper.

Python interacts with the camera hardware **through this compiled module**.

---

# 5. cpp Directory

This directory contains the C++ source files used to build the camera interface.

Typical contents:

* SDK integration
* hardware communication
* wrapper code for Python bindings

---

# 6. Data Storage

All captured raw camera data is stored in:

```
save_dir/
```

Subdirectories are organized by camera.

```
save_dir/
    cam1/
    cam2/
```

Each camera worker writes its raw frames into its corresponding directory.

This structure allows:

* independent recording of multiple cameras
* clear separation of camera streams
* easy post-processing of recorded data

---

# Application Workflow

The interaction between the components follows this pipeline:

```
GUI (camera_app.py)
        │
        ▼
Camera Worker (camera_worker.py)
        │
        ▼
C++ Camera Interface (mycam.pyd)
        │
        ▼
Camera Hardware
```

Frame flow:

```
Camera → C++ wrapper → Worker → GUI
                           │
                           └── save_dir/camX
```

---

# Adding a New Camera

To integrate an additional camera:

### 1. Create a new save directory

```
save_dir/cam3
```

### 2. Create a new worker instance

Modify `main.py` to initialize another camera worker.

Example:

```
cam1_worker = CameraWorker(camera_id=0)
cam2_worker = CameraWorker(camera_id=1)
cam3_worker = CameraWorker(camera_id=2)
```

### 3. Connect the worker to the GUI

The GUI must subscribe to the worker's frame output to display the stream.
Extend camera_app.py with camera number specific methods (Like shutdown cameras).\

---

# Modifying Data Processing

If additional data processing is required (e.g. filtering, feature extraction, reconstruction), the best place to integrate it is inside:

```
camera_worker.py
```

Example pipeline:

```
frame = acquire_frame()

frame = preprocess(frame)

frame = algorithm(frame)

display(frame)
save(frame)
```

Keeping the processing in the worker ensures:

* the GUI remains responsive
* processing is applied consistently to all frames

---

# Development Guidelines

To maintain a clean and extendable architecture:

### GUI

Only responsible for:

* display
* user interaction

Avoid putting camera logic here.

---

### Workers

Responsible for:

* frame acquisition
* processing
* saving data

---

### C++ Wrapper

Responsible only for:

* hardware communication
* fast frame acquisition

#
