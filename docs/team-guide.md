# Padel Technique Analysis

A detailed team guide from the foundations to the implemented system

Updated 9 December 2026. Describes the application at commit `590c5c0`, including the optional backhand ball cue, adaptive advice, source-based advice phases, automatic result retention and the shared testing set.

This project analyses a short video of one padel forehand or backhand. It estimates the player's body points, calculates movement measurements, and compares the selected movement with statistical references built from professional strokes. It presents similarity scores, tracking information, movement comparisons and practical coaching cues.

The essential idea is that **estimating a pose and assessing a movement are different jobs**. A pretrained neural network supplies estimated body locations. Our application selects the relevant movement, calculates its measurements, aligns it with the professional reference, and decides how to present the comparison. The pose network does not give the technique score.

The explanations below introduce prerequisites before using them. Numerical examples marked as imaginary are teaching examples. Measured project values are identified separately. The guide is about the current implementation; older planning files remain useful historical records but do not override the behaviour described here.

## Contents

- [1 The purpose and scope of the project](#1-the-purpose-and-scope-of-the-project)
- [2 Software, data and environment basics](#2-software-data-and-environment-basics)
- [3 The tools used and why they are needed](#3-the-tools-used-and-why-they-are-needed)
- [4 Images video frames and numerical pose data](#4-images-video-frames-and-numerical-pose-data)
- [5 The pose model and the lecture concepts](#5-the-pose-model-and-the-lecture-concepts)
- [6 Turning body points into movement measurements](#6-turning-body-points-into-movement-measurements)
- [7 The professional source data](#7-the-professional-source-data)
- [8 Preparing individual professional strokes](#8-preparing-individual-professional-strokes)
- [9 Putting different strokes on a comparable timeline](#9-putting-different-strokes-on-a-comparable-timeline)
- [10 Building and storing the professional references](#10-building-and-storing-the-professional-references)
- [11 Processing a newly uploaded clip](#11-processing-a-newly-uploaded-clip)
- [12 Estimating the hitting action from movement](#12-estimating-the-hitting-action-from-movement)
- [13 The optional backhand ball cue](#13-the-optional-backhand-ball-cue)
- [14 Quality checks, missing measurements and confidence](#14-quality-checks-missing-measurements-and-confidence)
- [15 Calculating the similarity scores](#15-calculating-the-similarity-scores)
- [16 Selecting advice and assigning its phase](#16-selecting-advice-and-assigning-its-phase)
- [17 Reading the result screen and comparison charts](#17-reading-the-result-screen-and-comparison-charts)
- [18 Producing the analysed video and PDF](#18-producing-the-analysed-video-and-pdf)
- [19 The website, server and temporary storage](#19-the-website-server-and-temporary-storage)
- [20 Installing and running the project](#20-installing-and-running-the-project)
- [21 Testing the implementation and interpreting the evidence](#21-testing-the-implementation-and-interpreting-the-evidence)
- [22 What the current system can and cannot establish](#22-what-the-current-system-can-and-cannot-establish)
- [23 One complete imaginary example](#23-one-complete-imaginary-example)
- [24 Questions the team should be able to answer](#24-questions-the-team-should-be-able-to-answer)
- [25 Finding the implementation in the repository](#25-finding-the-implementation-in-the-repository)
- [26 Glossary built around this project](#26-glossary-built-around-this-project)
- [27 Sources and how to use the older documents](#27-sources-and-how-to-use-the-older-documents)

## 1 The purpose and scope of the project

### 1.1 The problem we are trying to address

A player can watch a recording and notice something unusual without knowing precisely what to compare or when it occurs. A system can help by turning the recording into measurements: how bent the knee is, where the racket arm sits relative to the torso, how the projected shoulder and hip lines change, and how these values develop through the stroke.

Imagine two people both performing a forehand. Their videos may differ in duration, their bodies may occupy different numbers of pixels, and their preparation may take different amounts of time. Directly comparing video frame 20 from each recording would usually be meaningless. We need a representation of the movement, a suitable reference, and a way to compare corresponding portions of the action.

That is the main engineering problem in this project. Producing a number is easy; producing a number whose inputs and limitations can be explained is the more important part.

### 1.2 What the user supplies and receives

The user supplies a short recording containing one intended stroke, selects **Forehand** or **Backhand**, and specifies the racket hand. The system follows one player and returns either one scored movement or an explanation that it could not analyse the clip reliably enough.

A successful result includes:

- An overall similarity score out of 100.
- Four grouped aspect scores and nine possible detailed feature scores.
- A pose-confidence display describing measurement coverage.
- Advice selected from sufficiently different feature scores, with expandable practice drills.
- Charts comparing the player's aligned feature curves with the professional reference.
- An analysed video showing a skeleton overlay, or a skeleton on a black background if that option was selected.
- Separate downloads for the analysed video and a generated PDF report.

The supported stroke types are forehand and backhand. The user selects the type; there is no automatic forehand/backhand classifier in the deployed workflow. The analysis is of one selected player and one intended stroke, even though the underlying pose model can detect several people.

### 1.3 Why the output is similarity rather than an objective technique grade

Our professional source data contain poses and shot-event labels. They do not contain the coach-verified technique-quality targets needed to train and validate a supervised good-technique/bad-technique model for our task.

We therefore build a reference describing selected professional movements and measure how similar a new movement is to it. A score of 90 means high similarity under our selected features, alignment and scoring settings. It does not mean a 90% probability that the player's technique is correct, a coach's 90/100 grade, or a prediction of winning a point.

Different effective shots can legitimately use different preparation heights or body positions. Camera viewpoint, incoming ball height, shot intention and pose-estimation errors also affect the measurements. A professional performing a different shot situation is not guaranteed to receive the highest score against a pooled reference.

### 1.4 The two kinds of model in the project

We use the word model for two different things:

| Item | What it contains | Its job |
|---|---|---|
| `yolo11m-pose.pt` | Pretrained neural-network parameters and model information | Estimate people and body keypoints from an image |
| `reference/forehand.npz` and `reference/backhand.npz` | Arrays describing selected professional movement statistics | Provide comparison curves for a new stroke |

The first is a learned pose estimator. The second is our statistical movement reference. Building the reference does not retrain the YOLO network, and analysing a new clip does not update either file.

## 2 Software, data and environment basics

### 2.1 Programs, source code, libraries and algorithms

A **program** is a set of instructions that a computer executes. Our own instructions are mainly stored in Python files ending in `.py`. The **Python interpreter** is the executable program that runs those instructions.

A **library** is reusable code that our program calls. OpenCV, for example, provides functions to read video and draw lines. We do not need to write a video decoder from scratch before analysing a player.

A **package** is a software bundle that can be installed. A library is often distributed as a package. A **framework** is a larger toolkit that supplies structure for building an application; FastAPI supplies the structure for our web API.

A library is real software stored in files, not a physical device. Calling it from Python does not mean all its internals are written in Python. Libraries such as NumPy and OpenCV expose Python interfaces while carrying out substantial work in compiled lower-level code. Our Python program coordinates these operations through the functions they expose.

An **algorithm** is a procedure for solving a problem. Dynamic Time Warping is an algorithm. It is not a desktop application or a separate package that we install for this project: its implementation is in our own Python code.

These distinctions explain how the project can combine existing software with our own work. Using a library's numerical operations is different from having that library define our technique measurements or scoring policy.

### 2.2 Data are different from the instructions that process them

A video, an array of knee angles and a saved reference file are data. The functions that read them, calculate values or compare them are code.

For example:

```text
Code:       calculate the angle between hip-to-knee and ankle-to-knee vectors
Input data: three body-point coordinates
Output data: a knee angle such as 145 degrees
```

Changing the input coordinates can change the angle while the formula remains exactly the same. Similarly, correcting the estimated contact time can change a score without changing the score formula, because a different movement window is being compared.

### 2.3 What an environment actually is

An environment is the software setup in which a program runs. It includes the Python version, installed packages and versions, available system programs, relevant settings and supported processing hardware.

It is not one application called env. However, the project's **`.venv` is a real directory**. It contains the environment's Python entry point, configuration and installed Python packages. Python's built-in `venv` module creates it on top of an existing Python installation. See the [Python virtual-environment documentation](https://docs.python.org/3.12/library/venv.html).

A simplified layout is:

```text
Project/
    .venv/       Python environment and installed packages on this computer
    padel/       Our analysis and application code
    scripts/     Preparation and evaluation programs
    reference/   Professional numerical reference files
    tests/       Automated checks
```

A virtual environment isolates Python packages for this project from packages used by another project. It does not create a complete separate computer, install a different operating system, or automatically include standalone programs such as FFmpeg.

For example, one teammate might have Python 3.12 with a compatible Ultralytics/PyTorch installation, while another has Python 3.10 with older packages. One may have FFmpeg available and another may not. One may have an NVIDIA GPU and suitable software support, while another runs on a CPU. These differences can affect whether the program starts, which APIs are available, processing time and video playback compatibility.

Sharing the repository shares our source files and selected data. It does not reproduce the entire software environment. Each teammate should create an environment on their own computer; copying a Mac `.venv` to Windows is not a portable installation method.

### 2.4 Installing importing and using are separate actions

Consider NumPy:

```bash
.venv/bin/python -m pip install numpy
```

This is an installation command. It asks this environment's Python to run the package installer and place NumPy in that environment.

Inside a Python file, we can then write:

```python
import numpy as np
average = np.mean([80, 90, 100])
```

The first line **imports** the installed library. The second **uses** one of its functions. Installing a package does not automatically add its functions to every Python file, and writing an import does not necessarily install a missing package.

The abbreviation `np` is simply a conventional name chosen in our code. It does not refer to another package. Similar distinctions explain why we install `opencv-python` but write `import cv2`.

### 2.5 Environment variables and file paths

An environment variable is a named setting supplied to a running program. Our server reads `PADEL_WEIGHTS` to find a model file when a custom path is needed. This variable is a setting; it is not the `.venv` directory itself.

A relative path is interpreted from some starting directory. An absolute path names a location from the filesystem root. The application calculates its own project root for important defaults, which helps avoid depending on where a user opened Terminal.

The default weights location is a `models/` folder **next to** the project folder:

```text
Parent folder/
    models/
        yolo11m-pose.pt
    Project/
        padel/
        reference/
        Start Padel.command
```

Installing Ultralytics and supplying a particular model file are related but separate setup tasks. The library must be available, and the application must be able to find the chosen weights.

## 3 The tools used and why they are needed

### 3.1 Python and pip

**Python** is both the language in which we write most of the application and, when referring to the interpreter, the program that executes that code. It coordinates video reading, model inference, numerical analysis, the web API and report generation.

We use Python because these computer-vision, scientific and web libraries can be combined through one language. Our code is the part that tells them which tasks to perform and in what order.

**pip** is the installer for Python packages. It normally obtains them from the Python Package Index, PyPI, and resolves their dependencies. We use `python -m pip` so the installer belongs to the Python interpreter we selected. A plain `pip` command can accidentally refer to another environment.

Python is installed first. Its `venv` module creates the project environment. The packages described below are installed into it with pip. The setup section provides commands for teammates.

### 3.2 Ultralytics

Ultralytics is an organization and the name of the Python package we use to operate our chosen YOLO pose model. The package supplies model loading, image preparation, inference and result objects.

Its essential use in our project looks like:

```python
from ultralytics import YOLO
model = YOLO("yolo11m-pose.pt")
result = model(frame)
```

This means: load the saved pose model and ask it to predict the contents of one image frame. Our wrapper extracts bounding boxes, keypoint coordinates and keypoint confidence values from the returned result.

The installation name is `ultralytics`. Its main application use is in [`padel/pose.py`](../padel/pose.py), particularly `yolo_detector`. Reference preparation and benchmarks also use it.

It is useful because it gives us a practical pretrained model and the body-point layout we need without building a neural-network implementation ourselves. It does not contain our professional reference, choose our technique-score formula, or generate the project's coaching text.

### 3.3 YOLO11m pose

YOLO11m-pose is the particular **trained neural-network model** operated through Ultralytics. It is not a separate desktop program that the user opens. The file `yolo11m-pose.pt` contains its saved model parameters and information.

Our application uses pretrained weights. It has not trained YOLO from scratch or fine-tuned it on coach-labelled padel technique. The model estimates body locations; it has not learned the project's final interpretation of good and bad strokes.

The standard pose checkpoint was pretrained using COCO pose data. COCO stands for Common Objects in Context, a computer-vision dataset; its human-pose task supplies annotated body landmarks. That gives the network a starting ability to locate people and their points across images. It does not supply labels saying that a padel elbow movement is technically good or bad. COCO also gives us the seventeen-point convention explained in Section 4.

The name contains three choices: `11` is the model generation, `m` is its medium size, and `pose` is the task. The detailed model and lecture sections explain these choices and what the model actually outputs.

### 3.4 PyTorch and TorchVision

**PyTorch** is a machine-learning framework. It supplies tensors and the operations needed to execute neural networks, including calculations involving their learned weights. The installation name is `torch`.

In the main application, we mostly use it indirectly:

```text
Our Python code
    calls Ultralytics
        which executes the YOLO network using PyTorch
```

The pose wrapper also converts returned PyTorch tensors to CPU NumPy arrays before our later analysis. Some benchmark code calls PyTorch directly to inspect hardware availability. Therefore, saying that our team never interacts with PyTorch would be too absolute, even though we did not build a separate PyTorch scoring network.

**TorchVision**, installed as `torchvision`, is a companion package supplying computer-vision facilities in the PyTorch ecosystem. It is part of the chosen software stack rather than another technique-scoring model.

The weights remain fixed during inference. The CPU or a supported GPU performs calculations using them; the hardware does not decide which coaching cue to display.

### 3.5 OpenCV

**OpenCV** is a library for image and video processing. Its Python package is installed as `opencv-python` and imported as `cv2`.

We use it to open videos, read their image frames and frame-rate information, crop professional source images during preparation, process colours and connected regions for the optional backhand ball cue, draw the analysed skeleton, and write an initial output video.

Relevant code includes [`pose.py`](../padel/pose.py), [`contact.py`](../padel/contact.py), [`overlay.py`](../padel/overlay.py) and [`repose_strokes.py`](../scripts/repose_strokes.py).

OpenCV is not interchangeable with YOLO. OpenCV supplies image/video operations. YOLO supplies estimated body-point coordinates. Our overlay code asks OpenCV to draw dots and lines at those coordinates.

For example, YOLO might estimate a wrist at pixel `(710, 430)`. OpenCV can then draw a circle at that position. The drawing does not verify that the point really is the wrist; it visualizes the prediction we have.

### 3.6 NumPy

**NumPy** supplies multidimensional numerical arrays and efficient operations on them. We install `numpy` and usually write `import numpy as np`.

Ordinary Python already supports arithmetic and lists. NumPy is useful because our data consist of large structured collections of numbers, and its operations work over these collections conveniently and efficiently.

For example:

```python
[80, 90] + [5, 5]                         # [80, 90, 5, 5]
np.array([80, 90]) + np.array([5, 5])     # array([85, 95])
```

The first expression joins two Python lists. The second adds corresponding numerical elements.

A 90-frame selected-player pose has shape `90 × 17 × 3`. We can subtract coordinates across frames, compute distances for many points, mark missing values, or average professional features without manually writing a separate calculation for every entry. Many array operations execute through optimized compiled routines.

NumPy also saves and loads the `.npz` files used for our reference and intermediate data. It supplies the numerical tools; our code defines what a feature means and how its differences influence a score.

### 3.7 SciPy

**SciPy** supplies established scientific algorithms built around numerical arrays. We install it as `scipy`.

The application uses its Savitzky–Golay filter to smooth coordinate trajectories. This filter fits a small polynomial over a moving group of samples, reducing frame-to-frame jitter while retaining more movement shape than simply replacing every value with a broad constant average.

SciPy's `linear_sum_assignment` also helps associate detections with existing tracks. The professional-data tracker uses it for player positions. The backhand ball cue uses it for candidate ball regions. The assignment chooses a collection of pairings with a low total matching cost instead of having every old track independently choose the same detection.

Our uses are in [`pose.py`](../padel/pose.py), [`tracking.py`](../padel/tracking.py) and [`contact.py`](../padel/contact.py).

**Our DTW implementation is in our own code.** We do not call a SciPy DTW implementation to do the stroke alignment.

### 3.8 FastAPI

**FastAPI** is the Python web API framework. An API is an interface through which another program requests an operation or data. Here the browser sends requests to our laptop application.

In [`padel/server/app.py`](../padel/server/app.py), FastAPI connects routes such as `/analyze`, `/status/...` and `/result/...` to our functions. It also serves the page, analysed video and report downloads.

We install it as `fastapi`. We use it to make the analysis accessible through a browser without asking the player to run analysis scripts manually.

FastAPI is mainly the backend framework. It does not itself design the page's colours, spacing, buttons or charts; those are defined by our HTML, CSS and JavaScript.

### 3.9 Uvicorn

The server is called **Uvicorn**, not Unicorn. It is the web-server program that runs the FastAPI application and listens for requests. We install it as `uvicorn`.

The distinction is easiest to understand through a request:

```text
The browser sends an upload
    Uvicorn receives the network request
        FastAPI dispatches it to our upload handler
            our handler saves and queues the clip
```

Uvicorn handles the server connection. FastAPI and our route functions define what the application does with the request. [`padel/server/__main__.py`](../padel/server/__main__.py) starts the server on port 8000.

### 3.10 Upload parsing and supporting web libraries

**python-multipart** is the package FastAPI uses to interpret a request containing both file data and ordinary form fields. Our upload includes a video, the selected hand, stroke type and skeleton-only setting. The parser separates these parts so the upload handler can use them. It does not analyse video content.

**Starlette** supplies underlying web facilities used by FastAPI, including response handling. **Pydantic** supplies data-validation facilities in the FastAPI ecosystem. These are supporting dependencies, not extra pose estimators or scoring models.

Our application does not need a separate call to each dependency at every analysis step. A framework may use another package internally, just as Ultralytics uses PyTorch internally.

### 3.11 ReportLab

**ReportLab**, installed as `reportlab`, creates PDF documents programmatically. In [`padel/report.py`](../padel/report.py), our code uses it to place headings, scores, advice and movement-comparison charts into the downloadable result report.

The PDF is generated from the result data already calculated for the job. Requesting the report does not run YOLO, choose a new hit time or score the video again. It is another presentation of that existing result.

The PDF charts are drawn with ReportLab's own drawing facilities. They are not screenshots of the browser charts, and Matplotlib is not required to render these result charts.

### 3.12 FFmpeg

**FFmpeg** is a separate media-processing executable. Our code calls it after OpenCV draws and writes the initial analysed video. It encodes the result as H.264 in an MP4 container with settings intended for browser playback.

The sequence is:

```text
OpenCV draws and writes frames
    FFmpeg converts the video encoding
        the browser plays the resulting MP4
```

Python starts the executable using its built-in `subprocess` module. Installing a similarly named Python package does not supply the exact standalone executable our renderer looks for.

On the development Mac it is installed through Homebrew, outside `.venv`, at `/opt/homebrew/bin/ffmpeg`. `brew install ffmpeg` is the corresponding Mac installation command. Another operating system needs its own installation of the executable, available on its `PATH`.

If FFmpeg is unavailable, the code retains the initial MP4V output. That fallback may not play in all phone browsers. This is why the normal setup includes FFmpeg even though OpenCV can already write a video file.

### 3.13 HTML, CSS, JavaScript and SVG

These are browser technologies, not Python packages to install on the player's phone.

| Technology | Meaning in this project |
|---|---|
| HTML | The page's structure: input fields, buttons, video player and result sections |
| CSS | Its appearance and layout: colours, fonts, spacing and responsive presentation |
| JavaScript | Its behaviour: upload the clip, check job progress and update the result |
| SVG | Vector graphics used to draw the browser's comparison curves and labels |

They are implemented together in [`padel/server/static/index.html`](../padel/server/static/index.html). The browser already knows how to interpret them.

The browser is the interface. The laptop runs pose estimation and scoring. Opening the interface on a phone does not move the neural-network calculations into that phone.

### 3.14 pytest, HTTPX and development tools

**pytest** runs automated tests written as Python functions. We use it to check movement selection, scoring calculations, missing-data behaviour, handedness, uploads, downloads, reports and cleanup. Its installation name is `pytest`; the tests are in [`tests/`](../tests/).

**HTTPX**, installed as `httpx`, is an HTTP client used by test and diagnostic code to make requests without manually clicking through a browser. Test requests can check that an uploaded clip reaches the result endpoint or that a download returns the expected type of data.

**Matplotlib**, installed as `matplotlib`, is a plotting library used in professional-data preparation and development diagnostics. It is not the library drawing the production webpage charts or PDF charts.

**MediaPipe** is an alternative pose-estimation toolkit evaluated during model comparison. It is not the deployed detector. It is not installed in the current development `.venv`; an old benchmark using it requires its optional installation. The main application does not require it.

These tools support development or specific preparation scripts. They should not all be described as independent stages run for every uploaded stroke.

### 3.15 Git, GitHub, GitHub Desktop and clip preparation

**Git** records versions of files as commits. It lets us inspect changes, compare versions and recover an earlier implementation. **GitHub** hosts the shared repository. **GitHub Desktop** is the graphical application used to operate Git and synchronize the repository.

A **commit** records a snapshot locally. A **push** sends committed history to the remote repository. Creating a file or committing it locally does not by itself upload it to teammates.

**LosslessCut** is the separate desktop application used to prepare short stroke clips from longer recordings. Our analysis application does not launch it. Selecting a usable short clip is a data-preparation activity, whereas analysing that clip is the application's task.

**Terminal** is the application in which commands are entered. **zsh** is the shell interpreting commands on the Mac. The launcher is a script that starts the project's Python server; Terminal is not itself performing the vision calculations.

### 3.16 Homebrew and Docker

**Homebrew** is a package manager for macOS. In our setup it supplies the standalone FFmpeg executable. pip supplies Python packages inside the Python environment. These managers install different kinds of software and do not replace one another.

**Docker** is a platform for packaging and running applications in containers. A container image can describe an application together with operating-system-level dependencies and libraries. This is broader packaging than a Python `.venv`, which mainly isolates Python packages on an existing operating system.

For example, a `.venv` can contain NumPy and FastAPI while relying on FFmpeg installed elsewhere on the computer. A Docker image could include Python packages and FFmpeg together. It would still need the model and reference files arranged correctly, and hardware access still needs configuration.

Docker is not implemented in this project. There is no required Dockerfile or container-based startup procedure. Teammates run the current Python application with their own local environment. Understanding Docker helps distinguish environment-reproduction approaches, but it is not an explanation of how the current app starts.

## 4 Images video frames and numerical pose data

### 4.1 A video becomes a sequence of images

A digital image is a grid of pixels. Each colour pixel has numerical channel values. OpenCV commonly represents a colour frame as an array with shape `height × width × 3`, using blue, green and red channel order.

A video stores a timed sequence of images together with information needed to decode them. OpenCV reads the video and produces decoded frames. Our application sends these frames individually to the pose model.

At 30 frames per second, a three-second clip contains roughly 90 images. A frame index is an image's position in the decoded sequence. With a constant 30-fps interpretation, frame 45 corresponds to approximately `45 / 30 = 1.5` seconds from the start.

The actual decoded frame count and reported video metadata need not match perfectly in every trimmed or variable-rate file. Our analysis uses the decoded frames and the video's reported frame rate; its timestamps are therefore approximate. A high-resolution file also does not mean the model uses every original pixel at its original scale: the prediction pipeline resizes images for the network.

### 4.2 Image coordinates are not physical court coordinates

Our image coordinates use the image's upper-left corner as the origin:

```text
(0, 0) ------------------> increasing x
   |
   |
   v
increasing y
```

An invented wrist coordinate `(710, 430)` means 710 pixels across and 430 pixels down from that origin. It does not say the wrist is 710 centimetres across the court or 430 centimetres high.

A point's apparent position changes when the camera moves, the person moves, the image is resized or the person turns. This is why the project uses joint geometry, body-relative movement and torso-length normalization rather than comparing absolute screen locations.

### 4.3 Bounding boxes and keypoints

A **bounding box** is a rectangle locating an object. Our pose wrapper reads person boxes as `[x1, y1, x2, y2]`: two opposing corners in pixels.

A **keypoint** is an estimated body landmark. Our model predicts 17 points per person. Some are anatomical joints; eyes, ears and the nose are landmarks rather than joints.

An imaginary result for one person could include:

```text
Person box:      [480, 160, 790, 900]
Right shoulder: [620, 310, 0.96]
Right elbow:    [660, 390, 0.93]
Right wrist:    [710, 430, 0.88]
```

The third keypoint value is model confidence/visibility evidence. It is **not a z-coordinate or depth**. Our representation is `[x, y, confidence]`, not `[x, y, z]`; this is a 2D analysis system.

### 4.4 What the array dimensions mean

For one person in one frame, the body-point array has shape `17 × 3`. For several people in that frame, the result has shape `N × 17 × 3`. After our application follows one selected person over `T` frames, it has an array shaped `T × 17 × 3`.

For example, `kp[20, 10, 0]` means the x-coordinate of keypoint 10, the anatomical right wrist, in decoded frame 20. It does not mean player 10 or the tenth detected person.

The COCO-17 order used in our code is:

| Index | Point | Index | Point |
|---:|---|---:|---|
| 0 | Nose | 9 | Left wrist |
| 1 | Left eye | 10 | Right wrist |
| 2 | Right eye | 11 | Left hip |
| 3 | Left ear | 12 | Right hip |
| 4 | Right ear | 13 | Left knee |
| 5 | Left shoulder | 14 | Right knee |
| 6 | Right shoulder | 15 | Left ankle |
| 7 | Left elbow | 16 | Right ankle |
| 8 | Right elbow | | |

Left and right refer to the person's anatomical sides, not necessarily the left and right of the displayed image. A person turning sideways or crossing the arms does not change which wrist is anatomically right.

### 4.5 From coordinates to a feature sequence

A pose point is a location. A **feature** is a measurement calculated from locations. An elbow angle needs shoulder, elbow and wrist points. A speed needs positions at different times.

After feature extraction, one selected stroke has a `T × 10` array: one row per source frame and one column per calculated feature. It is still a sequence, not one final score. Later processing aligns these sequences and calculates similarities.

## 5 The pose model and the lecture concepts

### 5.1 What is learned and what inference means

A neural network contains numerical parameters, usually called weights. During training, examples are used to adjust those parameters so the network learns to predict a target. For pose estimation, the target concerns body landmarks in images.

**Inference** means applying the trained network to a new image with its weights fixed. Our ordinary analysis performs inference. It does not train the network again for each player or save the player's coordinates into the weights file.

A simple imaginary mathematical model illustrates the distinction:

```text
Rule:       y = a × x + b
Parameters: a and b
New input:  x
Prediction: a newly calculated y
```

YOLO is vastly more complex, but its saved parameters have the same broad role: the same model file can produce different predictions for different images.

`.pt` is a commonly used extension for saved PyTorch models or checkpoints. The exact contents depend on how a model was saved; our Ultralytics checkpoint includes the pretrained pose-model information and parameters. It is not a table of body points from our recordings. See the [PyTorch model-saving explanation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

### 5.2 The meaning of YOLO11m pose

YOLO is a family of computer-vision models. Our chosen implementation is operated through the Ultralytics Python package; the idea of YOLO is not inherently restricted to Python.

In `yolo11m-pose`:

- **11** identifies a model generation or family. It is not an accuracy percentage, power level, frame rate or number of keypoints.
- **m** identifies the medium-size variant within that family.
- **pose** identifies the task of estimating body landmarks alongside person detections.

The standard size letters are `n`, `s`, `m`, `l` and `x`: nano, small, medium, large and extra large. They still use the same 17-point body layout. A larger variant generally increases model capacity and computation, but it does not guarantee a better prediction in every individual frame.

The [official YOLO11 model card](https://huggingface.co/Ultralytics/YOLO11/blob/main/README.md) reports COCO pose mAP50–95 values of 50.0, 58.9, 64.9, 66.1 and 69.5 for these variants respectively. These are benchmark metrics under a particular evaluation setup, not percentages of correct padel-technique judgements.

We chose YOLO11-pose because it supplies compatible COCO-17 points, detects multiple people, has available pretrained weights and was practical to integrate. The project comparison on a small broadcast sample found the tested YOLO configuration more successful at finding distant players than the tested MediaPipe configuration.

Medium was chosen to prioritize pose quality over the smallest-model speed. Historical project timings showed it was slower on CPU, while the tested n/s/m GPU times were similar. Those measurements were from a different laptop and limited samples; they are not a speed guarantee for the current Mac or every teammate's computer. The project did not exhaustively test every model family or prove YOLO11m is universally best.

### 5.3 One frame at a time

For each decoded image, the Ultralytics prediction path prepares the image, runs the trained network, decodes its outputs, filters detections and exposes the resulting boxes and keypoints.

Our wrapper then reads the numerical coordinates and confidences. The model does not remember the whole stroke through our calls. The application adds temporal processing afterwards: following the person, smoothing points, calculating speed, selecting an action and aligning movement sequences.

Within one clip, the model instance is loaded and reused for its frame predictions. The current default application creates that detector for each analysed clip; it does not keep one global pose model loaded permanently across every job. Some batch preparation/evaluation tools load a detector once across a collection of clips. This distinction matters when interpreting processing times.

### 5.4 Top-down, bottom-up and one-stage approaches

The professor's paradigm slide concerns how a system locates people and associates their body parts.

A **top-down** system first finds people, then estimates a pose for each person's region:

```text
Full image → person detection → individual person regions → pose estimation
```

A **bottom-up** system first locates body parts in the image, then groups them into individual people:

```text
Full image → body-part detections → associate parts → individual poses
```

A **one-stage** system predicts person candidates and their associated keypoints together:

```text
Full image → one pose/detection network → decode and filter → per-person poses
```

**Our YOLO11 pose model matches the one-stage column of the lecture.** Each person prediction carries an ordered set of keypoints. Our application does not assemble a person's skeleton from a scene-wide pool of unassigned wrists and elbows.

One-stage does not mean one neural-network layer, one person, one frame for the whole video or no post-processing. The model has many layers, coordinate decoding and duplicate-detection filtering. It is the organization of detection and pose prediction that the term describes.

The additional player-following logic across frames does not turn the pose network into a conventional separate detector-plus-pose top-down system. Similarly, our professional-data preparation can crop an already selected hitter and still run a one-stage model inside that crop.

### 5.5 Which output representation we use

The professor's output slide lists different ways a model can represent a keypoint's location.

| Representation | Basic idea | Our keypoint head |
|---|---|---|
| Coordinate regression | Predict numerical location parameters and decode coordinates | This is the closest match |
| Heatmaps | Predict a spatial location-score map for each point, then decode a location | Not the representation used by our keypoint head |
| Vector or offset fields | Predict displacements or associations between parts | Grid-relative decoding uses an offset idea, but we do not use PAF grouping |
| Coordinate classification | Predict separate x/y location-bin distributions, such as SimCC | Not our keypoint representation |

The precise description is **box-associated 2D keypoint coordinate regression with grid-relative decoding and point confidence**.

The model's raw coordinate parameters are not necessarily absolute pixel values. They are decoded relative to feature-grid reference points and strides, then adjusted for image resizing/padding to return positions in the source image's coordinate system.

A heatmap-based model can also eventually return `(x, y)`. Therefore, merely seeing a coordinate array at an API does not establish the model's internal representation. Our classification is supported by the actual loaded `Pose` head and its implementation, not only by the final coordinate output.

The keypoint head does not output separate joint-location heatmaps or SimCC-style x/y bins. Distribution-based bounding-box operations elsewhere in the detection branch do not change that description of the keypoint branch.

### 5.6 Backbone, feature fusion, head and decoding

The architecture can be understood in four parts:

1. **Backbone.** Learned convolutional filters transform image pixels into useful internal feature maps.
2. **Multi-scale feature fusion.** Information at different spatial resolutions is combined so the prediction stage has both local detail and broader context.
3. **Prediction head.** The pose/detection head produces person information and body-point parameters.
4. **Decoding and filtering.** Those parameters become usable image coordinates, boxes and retained detections.

The loaded checkpoint includes `Conv`, `C3k2`, `SPPF`, `C2PSA`, upsampling, concatenation and `Pose` modules. These names identify implementation blocks. The useful underlying ideas are learned visual features, wider context, attention, combining resolutions and task-specific prediction.

The checkpoint's pose head uses shape `[17, 3]`, giving 51 keypoint values per candidate. Its feature-map strides are 8, 16 and 32. For an illustrative 640 × 640 prepared input, these correspond to spatial grids of 80 × 80, 40 × 40 and 20 × 20. Actual prepared image shapes can differ.

An **internal image feature map** is a numerical representation learned from image appearance. It is different from a later project feature such as knee angle. The network learns the former; our geometric equations define the latter.

The model includes attention through C2PSA. That does not make it a ViTPose-style transformer-backbone pose model. It is best described here as a convolutional one-stage architecture incorporating attention and multi-scale feature fusion. The loaded checkpoint predicts the object class `person`, not professional identities or forehand/backhand classes.

### 5.7 Connecting all the lecture terminology

The terms describe different design axes:

| Question | Answer for our implementation |
|---|---|
| How are people and body parts organized? | One-stage detection and pose prediction |
| What represents each keypoint? | Regressed 2D coordinate parameters plus confidence |
| What kind of network processes the image? | Mainly convolutional, with attention and multi-scale fusion |
| How do we follow a player across time? | Our separate box-overlap association for uploaded clips |
| Where do joint angles come from? | Our equations applied to predicted points |
| Where does technique interpretation come from? | Our reference comparison and scoring/advice code |

A skeleton connection is also separate from a physical constraint. Drawing a shoulder-to-elbow line does not enforce a complete biomechanical body model or prove that the joint estimate is correct.

The broader architecture and output descriptions can be compared with the [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) and [pose documentation](https://docs.ultralytics.com/tasks/pose/). Our application-specific choices are visible in the linked project code.

## 6 Turning body points into movement measurements

### 6.1 Why use measurements instead of raw pixel locations

Two players can perform similar movements while standing at different screen positions. The same person can also appear twice as large in a closer recording. Comparing their wrist x-coordinates directly would confuse camera framing with technique.

Our features use joint angles, directions of body lines and distances normalized by torso length. These choices reduce sensitivity to translation and uniform image scaling. They do not remove perspective differences or recover missing depth.

A **feature curve** is one measurement over time. If a 50-frame movement has a usable knee angle in every frame, its knee curve contains 50 values. The overall score comes much later, after selecting the movement and aligning these curves.

### 6.2 Torso length and body centre

Let the mid-shoulder point be the average of the left and right shoulder coordinates, and the mid-hip point be the average of the two hips. Their image-plane distance is the torso length used for normalization.

```text
mid_shoulders = (left_shoulder + right_shoulder) / 2
mid_hips      = (left_hip + right_hip) / 2
torso_length  = distance(mid_shoulders, mid_hips)
body_centre   = (left_shoulder + right_shoulder + left_hip + right_hip) / 4
```

A movement of 40 pixels when the torso is 200 pixels long is 0.2 torso lengths. If the image is uniformly doubled, those become 80 pixels and 400 pixels: still 0.2 torso lengths.

The units are body-size-normalized image units. They are not metres. Foreshortening and perspective can still change the apparent torso and limb geometry.

### 6.3 Calculating a joint angle

For a knee, use hip H, knee K and ankle A. Form the vectors meeting at the knee:

```text
u = H − K
v = A − K
angle = arccos((u · v) / (length(u) × length(v)))
```

The dot product multiplies corresponding vector components and adds the products. Dividing by the vector lengths removes their magnitudes. The code clips the computed cosine to its valid range and converts the result to degrees.

An imaginary example makes the geometry clearer:

```text
Hip   = (100, 100)
Knee  = (100, 200)
Ankle = (200, 200)
```

One vector points upward and the other points right, so the angle is 90 degrees. If the ankle were `(100, 300)`, the points would form a straight line and the angle would be 180 degrees. Thus a smaller knee angle generally means a more bent knee in the projected image.

The same three-point equation gives the elbow angle from shoulder, elbow and wrist. These are projected angles. A body turning relative to the camera can change them even if the true 3D joint configuration changes less.

### 6.4 The ten calculated features

![Illustrated memory sheet of the nine default scored movement features](images/movement-features-memory-sheet.png)

Memory grouping: **2 arm + 2 knee + 4 body + 1 hand**. The tenth calculated feature, wrist speed, is excluded from the default score. The drawings explain measurement geometry, not ideal technique targets.

The equations are in [`padel/features.py`](../padel/features.py). The default score uses the first nine; wrist speed is also calculated and stored in reference data.

| Internal name | Required geometry | Meaning and unit |
|---|---|---|
| `elbow_angle` | Racket-side shoulder, elbow and wrist | Elbow bend, degrees |
| `shoulder_angle` | Racket-side hip, shoulder and elbow | Arm angle relative to the torso-side line, degrees |
| `knee_angle_dom` | Racket-side hip, knee and ankle | Racket-side knee bend, degrees |
| `knee_angle_off` | Other hip, knee and ankle | Other knee bend, degrees |
| `shoulder_rotation` | Left-to-right shoulder line | Projected shoulder-line direction, degrees |
| `hip_rotation` | Left-to-right hip line | Projected hip-line direction, degrees |
| `separation` | Difference between shoulder and hip directions | Wrapped projected line-angle difference, degrees |
| `torso_lean` | Mid-hip to mid-shoulder line | Signed sideways lean relative to image vertical, degrees |
| `wrist_height` | Racket shoulder y, racket wrist y and torso length | Shoulder-relative hand height, torso lengths |
| `wrist_speed` | Racket-wrist displacement across frames and torso length | Image movement rate, torso lengths per second |

The internal names shoulder rotation and hip rotation must be interpreted carefully. A line connecting the shoulders in a single 2D camera image is not a direct measurement of the body's full 3D axial rotation. The interface therefore uses more cautious labels such as Shoulder position and Hip position.

Likewise, separation is the difference between two **projected line directions**, not a complete biomechanical measurement of 3D trunk twist. Torso lean is the sideways projection visible to this camera, not a general measurement of forward/backward bending.

### 6.5 What hand height actually measures

The implemented formula is:

```text
wrist_height = (racket_shoulder_y − racket_wrist_y) / torso_length
```

Because image y increases downward, a wrist below the shoulder usually produces a negative value. Suppose the shoulder is at y = 300, the wrist at y = 450 and torso length is 250 pixels:

```text
(300 − 450) / 250 = −0.6 torso lengths
```

This is height relative to the shoulder and body scale. It is not the ball's height above the court, the racket-face height, or a wrist-joint flexion angle. The broad coaching suggestion about a waist-level path is explanatory guidance, not a separate waist-height measurement in the code.

### 6.6 Stored wrist speed and movement-selection speed

The stored `wrist_speed` feature uses frame-to-frame wrist displacement normalized by torso length and frame rate. The movement selector uses a related **body-relative** wrist speed, subtracting body-centre movement before measuring displacement.

For an imaginary one-frame example, the player moves 10 pixels across the image while the wrist moves 50 pixels. The wrist's movement relative to that body centre is about 40 pixels in that direction. If everything moves together by 10 pixels with no arm action, body-relative wrist motion can be near zero.

Subtracting body-centre movement reduces the influence of running and camera translation. It does not perfectly compensate for camera rotation, zoom or all perspective effects.

Wrist speed is excluded from the default technique score. Wrist motion already participates in selecting and anchoring many strokes, and its projected magnitude is sensitive to tracking and view. The optional backhand ball cue does not change the default scored-feature list.

### 6.7 Handedness normalization and label correction

Before calculating features, a left-handed stroke is transformed into a common right-handed representation: corresponding left/right points are exchanged and the horizontal coordinate is mirrored. This lets one forehand reference and one backhand reference serve both racket hands. Racket-side knee means the knee on the racket-hand side, not an assumption that a particular leg is always in front.

Separately, the pose model can temporarily confuse anatomical left and right. Our `fix_lr_all` processing tries to correct these label changes using temporal continuity and a weak orientation preference suited to the intended rear-view setup. It first considers global side exchanges, then a separate lower-body exchange.

The global correction is a two-state dynamic-programming procedure: keep the labels or swap them for a frame, choosing a sequence with plausible continuity and the orientation preference. The lower-body pass allows hips/legs to be corrected separately from shoulders. Observation and interpolation masks are exchanged with the same points so their evidence does not become attached to the wrong joint.

These corrections are heuristics, not perfect anatomical identity tracking. Side-on views and crossed arms remain difficult. The rendered overlay uses the prepared pose returned by the clip extractor, while analysis performs its additional side correction internally; an overlay should not be treated as a guaranteed display of every side label used in feature analysis.

### 6.8 Missing points and the hip-width safeguard

If a feature needs three points and one is missing, the feature can be unavailable even if another part of the body remains visible. An unseen wrist does not make a visible knee angle unavailable.

A second problem arises when the two hip points project almost onto each other. The direction of a very short hip line can swing dramatically under a tiny coordinate error. The current code marks hip-direction measurements unavailable when projected hip width is less than **0.15 torso lengths**. Separation becomes unavailable there too because it needs the hip direction.

This prevents a nearly zero-length line from masquerading as a reliable rotation measurement. It is a geometric reliability safeguard, not a penalty for a player's technique.

## 7 The professional source data

### 7.1 Start with what a reference means

A reference is a comparison standard. Here it is a numerical summary of selected professional strokes, rather than a particular professional video played beside the user or a database of coach grades.

There are four representations that must remain distinct:

```text
Original match video pixels
    → estimated/annotated body-point coordinates
        → our calculated movement features for individual strokes
            → pooled aligned feature means and spreads
```

The application ultimately compares the user's features with the last representation. The earlier representations are used to prepare or audit the reference.

### 7.2 The dataset and its supplied material

The source is **PadelTracker100**, created from two professional matches at the 2022 World Padel Tour Finals. The source records describe roughly 100,000 annotated frames, with player poses, ball locations and shot-event information. The two matches contain four players each, giving eight source players. See the authors' [dataset record](https://zenodo.org/records/17020011).

The supplied material includes:

| Material | What it tells us |
|---|---|
| Original match videos | The image pixels and movement visible in each frame |
| Pose JSON files | Separate body-point and person-box records within frames |
| Shot CSV files | Whether a labelled shot is present and its category |
| Ball JSON files | Ball bounding boxes/positions in frames |
| Court homography data | A mapping between the court plane in the image and court coordinates |

The source resolution and frame rate recorded in the project are 1920 × 1080 at 30 fps. The shot labels cover a shorter portion than the full pose exports; pose frames are not automatically equivalent to labelled technique examples.

A JSON file is structured data, often containing named fields, lists and numbers. A CSV is a table stored as text. Our shot loader uses semicolon-separated columns named `file_name`, `has_shot` and `category`. It groups consecutive labelled frames of the same relevant category into event windows.

### 7.3 What the researchers already did

The researchers supplied the video-derived annotations, rather than asking our team to hand-label every original frame. Their published preparation used person detection followed by ViTPose-L for body keypoints. They also created shot-event labels and ball-localization annotations through a semi-automatic process involving manual annotations and iterative YOLOv8 predictions. See the [PadelTracker100 paper](https://doi.org/10.1016/j.dib.2026.112546).

These annotations help us locate events, players and image regions. They do not provide our knee-angle equations, pooled references, similarity scores, application advice, or verified good/bad technique labels. They also do not provide the application with ball locations in a new user recording.

The original pose export's third keypoint field follows the dataset's visibility convention. New YOLO predictions contain model confidence values. These must not be described as an identical calibrated probability simply because both appear as a third number.

### 7.4 Three different player-separation problems

**First, separate people within one frame.** A pose annotation has an ordered set of points belonging to one person. We do not initially receive one mixed list of everyone's shoulders and wrists.

For an imaginary frame:

```text
Frame 1000
    person record A → A's 17 points
    person record B → B's 17 points
    person record C → C's 17 points
    person record D → D's 17 points
```

**Second, associate a person across frames.** Record A in one image is not necessarily stored first in the next image. The dataset pose files do not supply the stable track IDs needed by our preparation workflow. Our own tracker associates detections using position over time.

**Third, decide who hit a particular shot.** Knowing where four players are does not tell us which player performed the labelled stroke. We must select the hitter before extracting the movement used as a reference example.

These are separate questions. Solving detection does not automatically solve tracking, and solving tracking does not automatically identify the hitter.

### 7.5 What the professional-data tracker does

[`padel/tracking.py`](../padel/tracking.py) uses each person's hip centre, falling back to available body-point positions when needed. It constructs distances from existing track positions to new detections and uses SciPy's assignment routine to choose pairings. Distance gates reject implausibly distant matches; the allowed distance grows when a track has not been seen for more frames.

The tracker assumes the same four players remain on court and creates at most four tracks. It is a position-based association method, not face recognition or a learned athlete-identification system.

For example, a person near `(500, 650)` in one frame is more plausibly associated with a detection near `(510, 648)` in the next than one near `(1400, 300)`. This reasoning helps maintain short-term continuity. Crossings, missing detections and changes of court position can still cause mistakes.

A track number such as 2 is a temporary computational identifier. It is not a verified named professional whose identity remains guaranteed throughout a match.

### 7.6 How the ball helps select the professional hitter

Our preparation code reads the researchers' ball boxes and converts each to its centre:

```text
ball_centre_x = box_x + box_width / 2
ball_centre_y = box_y + box_height / 2
```

Within a supplied shot neighbourhood, it looks for the largest change between incoming and outgoing ball directions, requiring consecutive neighbouring observations. It examines tracked players' wrists around that turn and chooses the nearest plausible wrist/player in torso-normalized image distance. If the ball supplies no usable turn or selection, it can fall back to the wrist-speed rule.

The ball cue primarily helps answer **who performed the event**. In this professional preparation path, the stored action/contact proxy remains the selected wrist's speed peak within the event neighbourhood. The crop script later retains that metadata; it does not replace those historical anchors with the newest uploaded-clip selector.

A ball turn can also arise from a bounce or wall contact. The event labels and nearby-player information constrain the heuristic, but this is not proof of exact physical racket impact.

### 7.7 Court mapping and the near-side choice

A **homography** is a projective mapping between two views of a plane. The supplied court mapping lets our preparation transform an estimated ground position into court coordinates and select the camera-side half.

The code uses the average available ankle position as a ground-point estimate, with a hip fallback when necessary. It checks whether the mapped position lies on the camera side of the net. The fallback is approximate because a hip is not on the ground plane.

Near-side strokes provide larger, more comparable views of the player. They also align better with the intended rear-view filming arrangement. This selection reduces some viewpoint variation; it does not make all camera geometry identical.

A court-plane mapping does not automatically recover the 3D position of an airborne ball or a shoulder. We do not use it to turn the new user's projected hand motion into a physically calibrated speed.

### 7.8 Handedness and source-label corrections

Final handedness decisions were checked per stroke window using visual inspection of the racket hand. They are not inferred permanently from a track ID. A temporary position track is not sufficient evidence that every stroke on it belongs to one named left- or right-handed athlete.

The source pose metadata also contain a documented left/right naming problem in the men's file: its listed names are swapped, while the coordinates follow the canonical COCO order. `NAMES_TRUSTED` in [`padel/data.py`](../padel/data.py) therefore trusts the women's name ordering and retains the standard column order for the men's export.

Suspect or ambiguous stroke labels were recorded in [`label-suspects.md`](label-suspects.md). The reference builder excludes listed source IDs. These checks matter because a wrongly labelled backhand included as a forehand would distort the comparison standard before any user clip is analysed.

## 8 Preparing individual professional strokes

### 8.1 What we add to the supplied annotations

Our team preparation adds event grouping, player association, hitter selection, court-side filtering, handedness decisions, source-label checks, pose re-estimation on selected crops, feature extraction, temporal alignment and statistical reference construction.

This is the division of work:

| Already supplied | Performed in our project |
|---|---|
| Match footage and per-frame person/pose annotations | Group relevant events and track the per-frame people |
| Shot-presence/category labels | Select a hitter and an estimated action anchor |
| Ball-localization annotations | Use them to support hitter selection |
| Court mapping | Use it for near-side selection |
| Source body coordinates | Use them to guide hitter crops, then obtain fresh YOLO poses for the chosen build |
| No technique-quality grades | Calculate features and build our own comparison statistics |

### 8.2 The unit of preparation is one stroke by one hitter

The intermediate records are organized by selected stroke, with one selected hitter for each. They are not a separate final statistical profile for every named professional.

A stroke ID such as `FinalF_000045` identifies the source match and the start frame of an event. It does not mean professional player 45.

A typical intermediate archive stores several arrays for each stroke:

```text
meta
feature_names
FinalF_000045/kp
FinalF_000045/feat
FinalF_000597/kp
FinalF_000597/feat
```

For each selected stroke, `kp` holds a `T × 17 × 3` pose sequence, while `feat` holds a `T × 10` feature sequence. Metadata record the source match, stroke type, hitter track, racket hand, start, estimated contact, end and first extracted frame.

There can be pose outputs and calculated-feature outputs in the same physical archive. A separate file is not required for every player or stroke array.

### 8.3 Why run YOLO when the researchers already supplied poses

The selected reference build uses a fresh YOLO estimate on a focused view of the hitter. This serves two practical purposes: the small broadcast player occupies more of the model input, and the professional measurements come from the same pose-model family used for user clips.

The supplied poses help tell us **where to crop and which person is expected**. They are not merely fed back to YOLO for approval, and we do not average the old and new body points together. The new pose predictions supply the points used for the crop-based feature curves.

This is re-estimation, not a guarantee of greater accuracy. Resizing a blurry source crop cannot recover image detail that was never recorded. New poses can still contain occlusion and side-label errors.

### 8.4 Exactly what is cropped and how often the model runs

For one hitter and selected stroke segment:

1. Extract its event interval with ten source frames of context on each side.
2. Calculate a square crop covering the hitter's sufficiently confident supplied points across that interval, with a padding factor of 1.4.
3. Keep that same square region for the frames of this segment.
4. Read each needed original match frame and extract/resize that region to 640 × 640 pixels.
5. Run the loaded YOLO pose model on that image.
6. Retain the detection with the greatest overlap with the expected hitter box, requiring IoU of at least 0.3.
7. Convert the predicted coordinates back to the original frame's coordinate system.
8. Collect the frame predictions into the stroke's new pose sequence.

For an imaginary 31-frame segment, this means one fixed crop region and 31 frame predictions using the same loaded model. It does not mean one network prediction for the entire stroke, a new model for every stroke, or a crop of the entire match that follows one professional indefinitely.

The crop is calculated from the observed positions over the short segment, rather than repositioned around the player every frame. A different stroke can have a different crop and hitter. The crops are processed in memory; the core output is numerical data, not one cropped MP4 per stroke.

### 8.5 Which preparation operations need original video pixels

Grouping labels, associating supplied poses and calculating features from saved points are numerical operations. They do not require decoding the full match again at every step.

Re-estimating pose on crops does require the original video pixels. The CSV and JSON records guide the operation but cannot replace the images. Visual checking of handedness or source labels also requires viewing appropriate frames or image sheets.

The current app does not perform any of these professional-data operations on each upload. They were done during preparation; the final reference arrays are reused.

### 8.6 Intermediate files and current availability

| File or group | Meaning |
|---|---|
| `2022_BCN_FinalF_1.mp4` and `2022_BCN_FinalM_1.mp4` | Original source-match image sequences |
| `*_pose.json` | Researchers' per-frame people and body points |
| `*_shots.csv` | Researchers' shot-presence and category labels |
| `*_ball.json` | Researchers' ball boxes/positions |
| `*_homography.json` | Supplied court-plane mapping |
| `data/strokes_index.csv` | Grouped relevant event windows |
| `data/strokes_hitters.csv` | Events with inferred hitter and contact-proxy fields |
| `data/strokes_index_full.csv` | Extended event information including court-side and handedness fields |
| `data/check/hand/hand_labels.csv` | Visually checked per-window racket-hand labels |
| `data/processed/stroke_features.npz` | Selected stroke poses, features and metadata from the original pose source |
| `data/processed/stroke_features_crop.parts/<stroke_id>.npz` | Per-stroke raw crop-YOLO prediction caches for that output basename |
| `data/processed/stroke_features_crop.npz` | Combined crop-based poses/features |
| A recomputed/masked feature archive | Feature arrays after applying the selected measurement settings |
| `reference/forehand.npz` and `reference/backhand.npz` | Final statistical movement templates used by the app |

Some intermediate filenames are script arguments rather than compulsory fixed names. The `.parts` directory comes from replacing the output archive's suffix; it is not a second extension added after `.npz`.

This checkout contains the final two references and the preparation scripts. At the time of this guide, the full source dataset and `data/processed/` preparation archives are **not present in this checkout**. The `data/jobs/` directory is application output, not the professional dataset.

The final files preserve source IDs and statistics, but not every original body-point sequence or raw video. They cannot recreate all missing intermediate data by themselves. Running the app is possible with the final references; rebuilding them needs the appropriate source/intermediate inputs again.

### 8.7 Viewing the original professional source footage

The authors' dataset record supplies two video links:

- [First source-video link](https://www.youtube.com/watch?v=Mdq42o4jdg0).
- [Second source-video link](https://www.youtube.com/watch?v=tCuZ6i-aVbY).

For the original downloadable archive, [version 1](https://zenodo.org/records/14653706) includes `padel-data-labels.zip`, approximately 7.1 GB. [Version 2](https://zenodo.org/records/17020011) contains the smaller labels/scripts distribution rather than the full match MP4 files.

These source matches are different from the four selected inputs in `testing-set/`. That folder contains the team's chosen demonstration clips, not the full reference-building dataset or player-specific reference profiles.

## 9 Putting different strokes on a comparable timeline

For a slower illustrated lesson, including a worked matching grid and the exact project settings, see [Understanding DTW step by step](dtw-walkthrough.md).

### 9.1 Why equal frame numbers do not imply equal movement

Suppose one player's preparation lasts half a second and another's lasts one second. Even if both clips have 30 fps, their frame 20 can represent different stages of the stroke. A direct frame-by-frame subtraction would measure a mixture of posture differences and timing mismatch.

We first give movements a common sampled layout using their estimated action anchors. We then use Dynamic Time Warping to accommodate remaining local timing differences. These operations act on feature sequences, not by modifying the original recorded video.

### 9.2 Estimating an event and assigning it an index are different jobs

An **index** is an array position. A 60-item Python array has indices 0 through 59. Index 40 is its 41st item. It does not mean 40 seconds, 40 fps or source video frame 40.

Our code first estimates an action frame in the source movement. It then resamples the selected features so that this already estimated frame initially occupies normalized index 40.

For an imaginary professional segment:

```text
Original source frames:     1000 ------------ 1018 -------- 1030
                                                ↑ estimated action
Local segment indices:        0 ------------   18 --------   30
                                                ↑ same instant
Normalized indices:           0 ------------   40 --------   59
                                                ↑ same anchor after resampling
```

The algorithm is not declaring that the hit must occur two-thirds through the original video. It is assigning an estimated event to a shared analysis position so that variable-length movements can be compared.

### 9.3 The exact 60 sample layout

[`resample_positions`](../padel/reference.py) creates 40 samples before the estimated anchor and 20 samples for the anchor and remaining interval:

| Normalized positions | Initial meaning |
|---|---|
| 0–39 | Samples before the selected action anchor |
| 40 | The anchor |
| 41–59 | Samples after the anchor |

For a 31-frame input with local contact index 18, the current function maps normalized index 0 to source position 0, index 39 to 17.55, index 40 to 18, and index 59 to 30.

The fractional position 17.55 is obtained by interpolation between feature measurements. It is not a newly captured video frame. Resampling changes the numerical representation, not the amount of evidence originally observed.

The selected interval may be compact or have little preparation/follow-through. A common layout does not create a missing textbook phase. It represents the available selected context on the same array structure.

### 9.4 Dynamic Time Warping from a simple example

**DTW means Dynamic Time Warping.** It finds an ordered correspondence between two sequences that develop at different local speeds.

Imagine these simplified elbow-angle sequences:

```text
Reference: 90,     110, 140,      120
Player:    90, 90, 110, 140, 140, 120
```

The player spends longer at 90 and 140 degrees. The shapes can still describe a similar movement progression. DTW permits one reference value to correspond to several player samples, rather than requiring an equal-numbered pairing everywhere.

This is more flexible than uniformly stretching the whole clip. A person can spend longer in preparation and then move quickly through the next portion; a uniform time scaling cannot correct both local differences independently.

### 9.5 How the project calculates the matching path

Our implementation is in [`padel/reference.py`](../padel/reference.py).

First, it calculates a local cost for comparing each candidate pair of time samples. A sample is a vector of features, rather than one pixel or one joint. Distances are calculated after feature scaling. Missing feature components are handled by the local-cost routine, although the runtime scorer first selects feature columns that remain usable after resampling.

Next, dynamic programming accumulates the cheapest ordered path. Conceptually:

```text
accumulated_cost[i, j] = local_cost[i, j] + minimum of:
    accumulated_cost[i − 1, j]
    accumulated_cost[i, j − 1]
    accumulated_cost[i − 1, j − 1]
```

The three predecessor choices allow time to advance on one sequence or on both. The path cannot arbitrarily jump backward through the stroke. Backtracking from the final cell recovers the chosen correspondence.

A **Sakoe–Chiba band** restricts the path to within 12 normalized steps of the diagonal. In plain language, corresponding positions cannot drift without limit. The setting limits flexibility and computation; it does not certify that every remaining match is biomechanically correct.

Our path is not explicitly hard-pinned through index 40 after the initial contact-based resampling. Therefore, saying that DTW guarantees exact impact-to-impact alignment would be inaccurate.

### 9.6 Why feature scaling is needed

An angle might have values around 150 while a normalized hand height might be −0.5. If we calculate Euclidean distances directly from those numbers, the larger numerical units can dominate even when the smaller-valued feature is informative.

The reference stores a scale for each feature, derived from the overall variation of its resampled professional sequences. Dividing by scale gives the alignment a more balanced numerical representation. Zero or unavailable scales receive a safe fallback in the reference builder.

This alignment scale is different from the per-step spread used later to calculate standardized scoring errors. One balances units during matching; the other expresses variation around the professional mean at a particular aligned step.

### 9.7 What path averaging means

If several player samples match one reference position, `align_to` averages their feature vectors for that reference position. The resulting player array has the same timeline length as the reference.

The current runtime alignment uses the scored feature columns together to choose one common time warp. It does not give the knee one independently optimized DTW path and the elbow a completely different one.

The reference builder aligns its stored ten-feature sequences when constructing the templates. The default runtime score selects nine feature columns and aligns those available scoring features. This distinction is visible in the code and is another reason to avoid describing every stage as an identical operation.

### 9.8 What DTW can and cannot solve

DTW helps compare similar movement patterns performed with different local timing. It cannot discover which of four people hit a ball, locate the correct stroke in an arbitrary clip, reconstruct an unseen wrist, or guarantee that the initial action estimate was right.

It can also absorb some timing differences. Consequently, a good aligned similarity score is not strong proof that the player has professional timing or rhythm. The separate optional timing score in the code is disabled in the current default system.

## 10 Building and storing the professional references

### 10.1 The intuition behind a mean and a spread

Suppose three imaginary aligned professional knee curves have these values:

| Stroke | Early | Around the action | Late |
|---|---:|---:|---:|
| A | 150° | 130° | 155° |
| B | 154° | 134° | 159° |
| C | 146° | 126° | 151° |
| Mean | 150° | 130° | 155° |

At the middle position the mean is `(130 + 134 + 126) / 3 = 130`. The spread describes how much the examples differ around that mean. Standard deviation is the square root of the mean squared distance from the mean.

The real reference has 60 positions and ten feature columns rather than three simplified stages. It stores a mean curve and a spread curve for every feature.

A spread is necessary because professional movements are not identical. It also includes the effects of shot situation, view and pose measurement. It must not be described as pure variation among equally ideal, coach-certified techniques.

### 10.2 Why choose a medoid before averaging

A simple average before alignment can blur a movement because corresponding peaks happen at slightly different sample positions. We therefore first select a representative example to supply a temporal template.

A **medoid** is an actual sequence whose total DTW distance to the other examples is smallest. It is a central example under our chosen distance, not an invented averaged athlete and not necessarily the best-performing professional.

The current reference-building procedure:

1. Collect selected strokes of one type and resample them to 60 positions.
2. Calculate feature scales.
3. Compute pairwise DTW distances between the scaled sequences.
4. Select the medoid with the lowest total distance.
5. Align every sequence to that medoid's timeline.
6. Stack the aligned sequences and calculate mean and standard deviation at each position/feature.
7. Apply a minimum spread floor of `0.25 × feature_scale`.
8. Save the result and source metadata.

The floor prevents an almost zero stored spread from creating an excessively brittle comparison. The final mean includes the selected contributors; it is not simply the medoid's own values.

### 10.3 The final grouping is by stroke type

The application has two reference files, not eight named-player profiles. It pools selected forehands together and selected backhands together after extracting one hitter's movement per event.

An imaginary collection illustrates the distinction:

```text
Player A stroke A1 ─┐
Player A stroke A2 ─┼─ selected forehands → align → mean and spread → forehand.npz
Player B stroke B1 ─┘

Selected backhands → a separate backhand.npz
```

We do not average all four visible people in each frame. We do not score against each named professional and average eight personal scores. We also do not first give each named athlete an equally weighted individual mean: the aggregation is per selected stroke. A player contributing more selected strokes can have greater influence.

Source match IDs and stroke IDs preserve some provenance. Temporary hitter track IDs in intermediate data are not guaranteed named identities, and the final files do not contain athlete-specific statistical profiles.

### 10.4 What is inside the actual files

The shipped files were inspected for this guide:

| File | Contributing strokes | Mean and spread shape | File size |
|---|---:|---|---:|
| `reference/forehand.npz` | 125 | 60 × 10 each | 7,711 bytes |
| `reference/backhand.npz` | 128 | 60 × 10 each | 7,703 bytes |

An `.npz` is a collection of NumPy arrays and related values stored in one archive. It is not a video and does not need to be large enough to store the original images.

| Field | Meaning |
|---|---|
| `mean` | Mean aligned value for every normalized position and feature |
| `std` | Stored per-position spread, including its floor |
| `scale` | Feature scaling used during alignment |
| `feature_names` | Names and order of the ten columns |
| `n_strokes` | Number of contributing examples |
| `n_steps` and `contact_step` | 60 positions and initial action position 40 |
| `medoid` | Source ID of the representative alignment stroke |
| `stroke_ids` | Contributing event identifiers |
| `matches` | Source match identifiers, `FinalF` and `FinalM` |
| `timing_mean` and `timing_std` | Data for an optional timing term, disabled by default |

For a real numerical lookup, the forehand file at normalized position 40 stores an elbow mean of approximately **104.765°** and a spread of **45.959°**. These are processed reference statistics. They do not prescribe a universal elbow angle at every forehand impact.

### 10.5 What must be repeated for a new user clip

Only the new user's pixels need fresh pose estimation and analysis. The chosen reference is loaded from disk and reused.

```text
Earlier professional preparation                   New clip analysis

professional footage and annotations                uploaded clip
        ↓                                                 ↓
selected hitter poses and feature curves            new player poses/features
        ↓                                                 ↓
aligned mean and spread ───── saved reference ───── align and compare
                                                          ↓
                                                    scores and advice
```

The app does not reopen the original professional match, rerun ViTPose, recrop professional strokes or rebuild the reference on every upload.

Rebuilding the reference would be a deliberate preparation operation after changing the source examples, relevant pose processing, measurement definitions or reference method. New datasets or different feature definitions should not be mixed into an existing calibration without checking their effects.

## 11 Processing a newly uploaded clip

### 11.1 The full order before scoring

For a normal application request, the broad sequence is:

```text
Receive and queue video
    → load the selected professional reference
    → decode frames and predict per-person poses
    → follow one player and prepare their points
    → optionally obtain a backhand ball-timing hint
    → correct side labels for analysis
    → choose one movement episode and action anchor
    → check whether that action has enough usable evidence
    → calculate and select its feature curves
    → resample, align and score
    → select advice and prepare comparison data
    → render the analysed video
    → return the result; generate the PDF when requested
```

The optional ball hint is calculated from the new clip. It is not read from the professional dataset's ball annotations. The action selector decides whether the hint belongs to the selected movement episode.

### 11.2 Input limits and initial failures

The supported recording should contain one intended stroke and be no more than 20 seconds. A header-based duration check can refuse an overlong clip before pose inference, and the decoded sequence duration is checked again in keypoint analysis.

The application accepts common video extensions/form content, but an extension alone does not guarantee the computer can decode every possible video codec. A processing exception produces an application error response rather than a technique score.

If no usable person coordinates are present, the result is `no_person`. If there is no supported movement episode, it is `no_swing`. Ambiguous motion or insufficient evidence have separate failure codes explained later.

### 11.3 Choosing and following one player

In [`extract_keypoints`](../padel/pose.py), the application begins with the **largest detected person box**. In later frames it selects the box with the greatest overlap with the last selected box, requiring an IoU of at least 0.1.

**IoU means intersection over union.** If two boxes cover mostly the same region, their shared area is large relative to their combined area and IoU is high. Boxes in unrelated image regions have little or no overlap.

This makes the follower less likely to jump to a partner merely because that partner temporarily looks larger. After 15 missed frames, it permits initialization from the largest detected person again. That reset uses a fixed frame count, unlike the time-based pose-gap limit.

The user does not click a target person in this version. Filming should make the intended player the clear large foreground person. The follower is a simple box association, not guaranteed identity recognition.

The routine can record multiple-person detections, but the application suppresses the routine notice that more than one person is visible. Tracking still happens; only that unhelpful message is removed. Lost-player notices and meaningful arm-tracking cautions remain.

### 11.4 Cleaning low-confidence points

A keypoint must have finite x/y coordinates and model confidence at least **0.3** to begin as an accepted observation. Rejected points use missing coordinates, represented by `NaN`, and confidence zero.

`NaN` means a numerical value is unavailable. It must not be confused with zero. A missing elbow angle does not mean an elbow angle of zero degrees.

The code also rejects a particular isolated out-and-back coordinate spike before smoothing: an estimated point jumps implausibly far for one frame and immediately returns near its previous position. Rejecting it first prevents smoothing from spreading one bad sample into a longer apparent movement.

This filter does not detect every pose error. A wrist can remain consistently misplaced for several frames, or switch between nearby arms, without looking like a one-frame spike.

### 11.5 Filling short gaps with an imaginary example

A short bounded gap can be estimated using the points before and after it. Suppose the wrist x-position is 100, then unavailable twice, then 130:

```text
Observed:       100, missing, missing, 130
Interpolated:   100,   110,     120,   130
```

The intermediate numbers are plausible estimates, not extra image observations. The maximum permitted gap is approximately **0.1 seconds**: three missing frames at 30 fps, or six at 60 fps. The code uses a rounded frame count derived from the frame rate.

A longer gap is left missing. A gap at the start or end of the clip is not filled by this pose stage because it lacks both bounding observations. The system does not extend a complete wrist trajectory through a long occlusion here.

### 11.6 Observation and interpolation masks

A **mask** is an array of true/false entries associated with the data. We retain separate masks describing accepted model observations and short interpolations.

For example:

```text
Frame                 10     11     12     13
Accepted prediction   yes    no     no     yes
Short interpolation   no     yes    yes    no
Usable position       yes    yes    yes    yes
```

This lets the system use a short estimate without claiming that the model observed it directly. Here observed means an accepted model prediction rather than a verified ground-truth body location. An accepted prediction can still be wrong.

When anatomical side labels are exchanged during analysis, these masks follow the same exchanged points. Otherwise, the system could accidentally describe an interpolated left wrist as an observed right wrist.

### 11.7 Smoothing and its limits

The point-coordinate smoother uses a seven-sample, second-order Savitzky–Golay filter on uninterrupted available runs. It does not smooth across long missing runs, and it leaves runs shorter than the filter window unchanged.

Smoothing reduces jitter in trajectories that should vary continuously. It cannot restore a hidden hand with no supporting observations or guarantee that a wrong anatomical label becomes correct. Excessive smoothing can also blur rapid movement; the chosen settings are part of the implementation, not universal laws of human motion.

For movement selection, speed curves receive another limited preparation: short bounded speed gaps can be filled, and a five-sample moving average smooths each finite run. Long missing speed intervals remain unavailable.

### 11.8 The professional and uploaded pose paths are related but not identical

Both paths use the same keypoint layout and feature definitions. The selected professional reference was constructed from crop-based YOLO estimates with confidence cleaning, short gap filling, smoothing and side corrections.

The current uploaded-clip preparation additionally retains observation/interpolation masks, rejects the isolated coordinate spike described above, and uses the newer single-episode selection and optional backhand ball cue. The stored professional anchors come from the earlier event preparation metadata.

Therefore, the correct claim is shared measurement conventions with a deliberately prepared reference, not that every historical reference value passed through an identical copy of every current upload function.

## 12 Estimating the hitting action from movement

### 12.1 The meaning of the estimated contact frame

The application needs an anchor around which it can extract the relevant action and compare its timing structure. The result calls this `contact_frame`, but the basic detector supplies an **approximate hitting-action anchor** from arm movement.

A motion peak is often near contact. It does not prove the exact instant the ball touches the racket. Backhands with crossed or obscured arms can produce a strong apparent movement during recovery instead.

### 12.2 Calculate wrist and elbow speed relative to the body

For each frame, the selector subtracts body-centre position from the racket wrist and elbow positions. It measures changes in those relative positions, normalizes by torso length and multiplies by frame rate.

In an imaginary example, a body-relative displacement of 20 pixels between frames, torso length 200 pixels and frame rate 30 fps gives:

```text
(20 / 200) × 30 = 3 torso lengths per second
```

This is image-plane body-relative movement, not a physical hand speed in metres per second.

### 12.3 Combine the two motion signals

The activity signal is:

```text
activity[t] = max(smoothed_wrist_speed[t], 1.5 × smoothed_elbow_speed[t])
```

The factor **1.5 multiplies elbow speed**. It is not a wrist-to-shoulder ratio or a requirement that the wrist travel 1.5 shoulder widths. It is also unrelated to scoring softness, which currently equals 1.75.

For imaginary samples:

| Sample | Wrist speed | Elbow speed | Weighted elbow | Activity |
|---|---:|---:|---:|---:|
| A | 5.0 | 2.0 | 3.0 | 5.0 |
| B | 2.0 | 3.0 | 4.5 | 4.5 |

The elbow supplies independent support when wrist motion is weak or unavailable. The code does not require wrist and elbow peaks to occur together. If both signals are unavailable, it does not manufacture a measured movement.

### 12.4 Find sustained movement episodes

A single unusually fast sample is not enough. The selector estimates quiet background activity using the tenth percentile of finite activity values, then sets two thresholds:

```text
high = max(2.0, 2.0 × background)
low  = max(0.4, min(1.5 × background, 0.5 × high))
```

Runs above the low threshold are candidate movement episodes. Brief known quiet pauses can be joined for up to about 0.12 seconds, but an interval with no measured arm activity cannot be bridged in the same way.

A candidate needs at least three samples, or about 0.08 seconds at higher frame rates, and sustained raw-motion support. Its short averaged activity must exceed the high threshold. These conditions help prevent an isolated point jump or standing-still jitter from becoming a scored stroke.

The thresholds are project heuristics. They are not expert-validated physical definitions of padel contact or desirable technique.

### 12.5 Choose an episode independently of its score

Candidate episodes are ranked by accumulated activity above the low threshold. A brief huge peak does not automatically outrank a more sustained action. Projected shoulder-line movement can add a small supporting contribution, capped at 15%.

If a second separated episode has at least 75% of the strongest episode's support, the clip is marked unclear. The system does not score both and select whichever has the desired technique result.

Within the selected episode, the provisional action anchor is the maximum of a short moving-average support curve, approximately 0.1 seconds with a minimum of three samples. This is why peak does not simply mean the highest wrist coordinate or largest raw wrist speed anywhere in the entire clip.

The professional reference and similarity score do not participate in choosing the episode. Choosing whichever anchor made the player look most professional would bias the measurement process.

### 12.6 Guard against an uncertain returning wrist

A point is **reacquired** when it becomes available again after being missing. Its return can create an exaggerated movement estimate, especially during recovery.

The selector marks the first roughly 0.15 seconds after a wrist or elbow returns from a bounded missing run longer than 0.1 seconds. For competing peak candidates, it examines a neighbourhood of about 0.1 seconds on each side and calculates the median confidence of directly observed predictions.

It reduces that joint's motion contribution only if the neighbourhood overlaps the marked return interval and the median confidence is below 0.5. The reduction multiplies the contribution by the local confidence; it is not a deduction from the technique score. The other joint remains available as independent support.

Only if the original winning peak depends on such a reduced joint does the code reconsider its competitors. Ordinary continuous peaks retain their existing decision. Initial acquisition at the start of a clip and short filled gaps do not trigger this long-gap rule.

### 12.7 An imaginary example of the guard

Assume wrist motion dominates these simplified neighbourhoods:

| Candidate | Original support | Evidence | Approximate adjusted support |
|---|---:|---|---:|
| Hitting action at 1.2s | 4.0 | Continuous movement | 4.0 |
| Apparent recovery peak at 1.7s | 5.0 | Recently returned after a long gap, confidence 0.35 | 1.75 |

The earlier action can now win. In the actual code, wrist/elbow maxima are recomputed before averaging; directly multiplying the combined support is only a teaching simplification for the wrist-dominated case.

If the later action is well tracked, the guard leaves it alone. If the later wrist is uncertain but the elbow strongly supports that action, the elbow can preserve it. The rule does not always choose the first peak or the most visible preparation.

A consistently wrong but accepted wrist without a qualifying missing run can escape this guard. That is one reason for the additional independent backhand cue described next.

### 12.8 Define the analysis window

After selecting the anchor, the window extends around its episode with about 0.1 seconds of context, capped at 0.7 seconds on either side of the anchor. In frame indices, its boundaries are:

```text
start = max(0, episode_start − round(0.1 × fps), anchor − round(0.7 × fps))
end   = min(last_frame, episode_end + round(0.1 × fps), anchor + round(0.7 × fps))
```

It is not automatically the entire uploaded clip or an unconditional 1.4-second slice. Episode boundaries and clip edges can shorten it. A long visible preparation or complete follow-through is not compulsory.

This selection happens before quality checks, feature resampling and DTW. The anchor is then mapped to normalized index 40; index 40 did not choose the original hit.

## 13 The optional backhand ball cue

### 13.1 Why it was added

A wrist can be misplaced while still passing the model-confidence threshold. Its movement can create a false speed peak during recovery even though there was no long missing interval to trigger the reacquisition guard.

The current backhand path therefore checks an additional source of timing evidence: a short, clearly changing trajectory of a visible yellow-green ball near the racket hand. This is implemented in [`padel/contact.py`](../padel/contact.py).

It is **not another trained YOLO ball model**. It uses colour-based image processing, candidate association and trajectory fitting. The human-pose checkpoint itself still predicts people and body points, not a ball path.

Forehands retain their previous movement-only selection path. The ball cue is also not an extra scored feature: it can affect the selected anchor and resulting comparison window, but there is no ball-speed or ball-accuracy term in the technique score.

### 13.2 Find candidate regions

The code defines a bounded image region around the tracked player's upper-body positions, enlarged using torso size. It decodes the original video again and inspects this area, without retaining all decoded images in memory.

OpenCV converts the area to **HSV**, a colour representation separating hue, saturation and brightness/value. The current mask accepts hue values 22–48, saturation at least 90 and value at least 110 in the OpenCV representation.

It groups connected accepted pixels into regions and keeps small, sufficiently compact candidates. Candidate size is normalized using torso scale. A large yellow shirt is not one valid ball candidate merely because it has a similar colour. Small clothing fragments or other yellow-green objects can still be candidates, so colour alone is not the final decision.

### 13.3 Associate candidates across frames

The routine predicts where each existing short track might move next and compares new candidate positions and sizes. SciPy's assignment algorithm selects pairings with low total cost. Large position errors or large size-ratio changes are rejected.

Tracks can bridge a short interruption of about 0.17 seconds. They must contain at least eight observed candidate positions and enough overall movement to be useful. A stationary practice ball on the floor cannot supply the required moving trajectory.

A track is a proposed association of image regions, not proof that every region belongs to the ball. The next stage checks whether the geometry supports a coherent contact-like event.

### 13.4 Distinguish smooth flight from a sudden change

A ball tossed upward naturally slows, reaches an apex and falls. A direction change alone is therefore not sufficient evidence of a hit.

For each plausible event time, the code fits a smooth trajectory and another trajectory that additionally permits a sudden velocity change. In time measured relative to that candidate event, the latter has the form:

```text
position(τ) = a + b × τ + d × τ² + velocity_change × max(τ, 0)
```

The parameters are fitted separately for image x and y using least squares. The quadratic portion can represent a smooth curved flight over a short interval. The extra term permits an abrupt change in velocity at the candidate time.

The code requires observations on both sides and a much better fit with the extra change. It is looking for independent timing support, not simulating the full three-dimensional ball physics or measuring spin.

### 13.5 The current acceptance conditions

The principal conditions are:

| Condition | Current requirement |
|---|---|
| Candidate track movement | At least 0.7 torso lengths across its image extent |
| Observations around a proposed event | At least three before and three after |
| Fit neighbourhood | Approximately 0.23 seconds each side |
| Fitting error | Below 0.025 torso lengths |
| Velocity change | Greater than 3 torso lengths per second |
| Improvement over smooth flight | More than eightfold |
| Event position relative to racket wrist | Within 1.5 torso lengths |
| Distinct plausible events | Treated as ambiguous if separated by more than about 0.2 seconds |

Half-frame candidate times are fitted, then rounded to an available video frame. This helps represent an impact that occurs between decoded frames, especially at lower frame rates.

These numbers are initial geometric heuristics. They are not coach-validated biomechanical constants or calibrated probabilities that a collision has occurred.

### 13.6 How the hint is allowed to affect selection

The selector must first find a dominant arm-motion episode using the existing rules. A ball hint can refine the anchor only if its frame lies inside that episode and arm activity is known there. It may fall in a short quiet pause within the episode; the wrist does not have to be fastest at physical impact.

The cue cannot create a stroke from an idle clip, choose between two similarly strong separated episodes, or bypass pose-quality checks. Those restrictions prevent an unrelated moving yellow object from independently forcing a technique result.

If there is no sufficiently reliable, unambiguous ball hint, the original wrist/elbow estimate remains. A hidden, blurred or unsuitable-colour ball therefore does not automatically reject an otherwise analysable stroke.

This fallback also means some backhands can still be anchored late. The cue corrected specific tested cases, but it is not guaranteed contact detection for arbitrary footage. The known approximation in the shared team backhand is recorded with its example in Section 21.

### 13.7 Keep the three ball roles separate

| Role | Where the ball information comes from | What it changes |
|---|---|---|
| Professional hitter selection | Researchers' supplied ball annotations | Helps choose which professional player's body movement to extract |
| Optional uploaded backhand timing | Our colour/trajectory cue in the new recording | Can refine the action anchor within an existing episode |
| Technique score itself | Body-derived feature comparisons | Contains no ball trajectory, speed, spin or shot-success feature |

A source dataset's ball labels do not automatically provide ball positions for new phone recordings. The two selection/timing mechanisms are different implementations serving different parts of the workflow.

## 14 Quality checks, missing measurements and confidence

### 14.1 Selection and eligibility are separate decisions

The motion selector asks which movement episode should be analysed. The quality checks ask whether that selected action contains enough evidence to compare.

A failed main action does not cause the code to fall back to an easier-to-track preparation. Otherwise, the system could grade the wrong movement simply because it was visible.

The gates concern usable evidence, not whether a posture looks professional. An awkward but well-observed stroke should not fail merely because it differs from the reference.

### 14.2 The exact arm checks

The critical arm consists of the racket-side shoulder, elbow and wrist. The current conditions are:

1. At least **50% of frames in the selected window** must have all three arm points usable together.
2. In a neighbourhood of about **0.15 seconds on each side of the anchor**, at least **80% of the arm point-by-frame entries** must be usable.
3. In that critical neighbourhood, at least **60% of those entries** must be directly observed predictions rather than short interpolations.
4. The critical neighbourhood must contain at least three frames.
5. At least **60% of the values across the nine scoring-feature columns in the selected window** must be available before later feature filling.

The second and third checks are averages over the three arm points and the critical frames. They are not independent demands that every point be observed in 80% of frames, nor a requirement that all 17 body points be visible.

The longest overlapping missing run is recorded for diagnostics, but its full length outside the critical action neighbourhood is not a veto. A wrist disappearing later in follow-through can be acceptable when the hitting action and enough context remain observed.

### 14.3 Why some occlusion is allowed

A backhand naturally crosses the racket arm in front of the body. Camera angle, the racket and the other arm can hide a point for several frames. Requiring direct visibility everywhere would reject many practical recordings.

The system therefore permits bounded short interpolation and evaluates coverage around the selected action. Missing facial points and a missing non-racket arm do not by themselves make a clear racket-arm action unusable.

Consider an imaginary knee visible at contact and hidden later. The contact observation can support an angle comparison at that visible time. The later absence should not automatically count as bad knee technique. Conversely, it does not prove the knee remained in the same posture through the entire unseen interval.

### 14.4 Pose interpolation and feature filling are different

The early pose stage fills only short bounded coordinate gaps. The later feature resampling stage uses `fill_nan`, which can interpolate a feature across longer gaps and hold the nearest value at an edge. An entirely missing feature column remains unavailable.

For an imaginary knee feature:

```text
Available feature: 145, 150, missing, missing, missing, 170
Filled curve:      145, 150,   155,     160,     165,   170
```

This is a constructed numerical curve. The system has not recovered hidden image observations proving that the knee actually followed that path.

The distinction matters because the filled feature curve can influence DTW, scores, charts and the maximum deviation chosen for advice. The early observation masks do not currently become a complete feature-specific evidence mask through every later alignment and feedback decision.

The current implementation retains this modelling approximation. It does not introduce a new blanket rejection rule for every occluded frame or automatically lower a technique score because a point is missing. It also should not be described as completely evidence-aware scoring of every individual phase.

Feature filling occurs after hit selection. It does not feed a fabricated long wrist trajectory back into the movement detector, and it does not draw those long hidden coordinates into the skeleton overlay.

### 14.5 Three different meanings of confidence

There are three distinct concepts:

| Concept | Meaning |
|---|---|
| Model keypoint confidence | The pose model's score associated with an individual body-point prediction |
| Measurement coverage | How much of the needed pose/feature data is available in a selected interval |
| Correctness of technique judgement | Agreement with an independent expert assessment |

Only the first two contribute to our operational checks and display. The third has not been established by converting a model confidence or coverage value into a percentage.

A confidently misplaced wrist can remain an accepted prediction. A high coverage percentage also does not establish that the selected hit time is correct.

### 14.6 How the displayed pose confidence is calculated

The final result uses the smaller of two coverage quantities:

```text
A = fraction of available values in the selected scoring-feature matrix
    before the later feature-filling/resampling step

B = fraction of selected-window frames in which shoulder, elbow and wrist
    on the racket side were all directly observed together

displayed confidence = min(A, B), rounded for presentation
```

A includes feature values derived from permitted short pose interpolation. B requires accepted observed predictions for all three arm points in the frame. The code stores B rounded to two decimal places, then rounds the resulting confidence to two decimal places; the browser presents a percentage.

For an imaginary window with 85% feature availability but all three arm points directly observed together in only 70% of frames, the displayed confidence is about 70%. It is not the mean of every YOLO keypoint score, and it is not multiplied into the technique score.

This is why a clip can have a technique similarity of 81 with pose confidence of 53%. One number describes similarity of the constructed comparison; the other signals limited direct coverage. They answer different questions.

When the reported all-arm observed fraction is below 80%, the result carries the arm-tracking caution. A warning is different from a failed eligibility gate: the system can return an approximate score while making partial tracking visible.

### 14.7 Failure codes and what they mean

| Code | Interpretation |
|---|---|
| `clip_too_long` | The clip exceeds the supported 20-second limit |
| `no_person` | No usable player coordinates were detected |
| `no_swing` | No supported movement episode was found |
| `unclear_swing` | A main episode/anchor could not be chosen unambiguously |
| `low_pose_quality` | The selected action lacks sufficient usable racket-arm or feature evidence |

These are analysis outcomes, not low technique grades. A failed clip should not be assigned zero and averaged as if its player's stroke had been measured and found poor.

## 15 Calculating the similarity scores

### 15.1 Which data reach the scorer

The scorer receives the selected movement's feature matrix and the anchor's local index within it. It uses the selected stroke type's stored reference.

The default scoring columns are elbow angle, arm/shoulder angle, both knee angles, shoulder-line direction, hip-line direction, their separation, torso lean and hand height. There are nine possible feature subscores.

It records feature availability before the later filling step, resamples to 60 positions, selects columns that remain fully usable after resampling, and aligns the available scored features to the reference. An entirely missing feature is not silently assigned a perfect similarity or a zero technique grade.

The optional separate timing term is disabled. The current default overall score is therefore formed from the available body-feature similarities, not an additional timing grade or ball-outcome measurement.

### 15.2 Standardize the difference with a z value

At one aligned position for one feature:

```text
z = (aligned_player_value − reference_mean) / reference_spread
```

A z value describes the difference in units of the stored spread. A value of +1 means one stored spread above the mean. A value of −1 means one below. It is not a percentage and does not directly represent a probability of incorrect technique.

Here the spread is a standard deviation, usually written sigma (σ), rather than the variance σ². The mean is the centre; standard deviation describes the amount of spread around it. We measure distance from that mean, not distance from the variance. The initial quantity is z, not z squared. Squaring later gives `z² = (player − mean)² / variance`, which removes the sign.

The spread depends on the feature and normalized position. A 20-degree difference can be large for a narrow reference and modest for a broad one.

### 15.3 Convert each standardized difference to similarity

The implemented function is:

```text
similarity = exp(−0.5 × (z / 1.75)²)
```

Mathematically, this has the form of a Gaussian-shaped, or squared-exponential/RBF, similarity function. The standard form is `exp(−distance² / (2 × width²))`; here distance is the absolute z value and width is the softness. See the [RBF formula in the scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.RBF.html). We implement the expression using NumPy; we do not fit a scikit-learn model to produce this score.

The shape is also obtained by taking a Gaussian bell curve, dividing its height by its peak height so that a zero difference gives 1, and choosing its width. The [normal-density formula](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html) provides that mathematical connection. The peak-normalized value is not the probability that a stroke is correct, a percentile or an area under the bell curve. Using this shape does not establish that the underlying professional features follow a normal distribution.

Choosing this conversion and its softness is an engineering decision about score sensitivity. It is not a uniquely required conversion of z values or a separately validated padel grading law. The softness trials are described in Section 15.10.

Its output is between zero and one. The parameter **1.75 is the current softness**. Larger softness tolerates a given standardized difference more; smaller softness lowers its similarity more strongly.

The curve is symmetric: an equally large positive or negative z gives the same similarity. The sign is retained for explaining whether the measurement is higher or lower, not for making one direction automatically more acceptable.

| Absolute z at one position | Similarity with softness 1.75 |
|---:|---:|
| 0 | 100.00/100 |
| 1 | 84.94/100 |
| 2 | 52.05/100 |
| 3 | 23.01/100 |
| 4 | 7.34/100 |

The formula does not impose a hidden lower floor of 70 or 80. Low values are mathematically possible. Whether a real clip produces them depends on the differences, reference spreads and how much of the movement is affected.

### 15.4 A real reference lookup with an imaginary user value

The forehand reference at normalized position 40 stores an elbow mean of about 104.765° and spread of about 45.959°. Suppose an **aligned** player value there were 150°; this player value is invented for teaching.

```text
Difference = 150 − 104.765 = 45.235°
z          = 45.235 / 45.959 ≈ 0.984
Similarity = exp(−0.5 × (0.984 / 1.75)²) ≈ 0.854
```

That gives about 85.4/100 for this one feature at this one position. It is not the whole elbow subscore, and it is not the overall clip score.

The example shows why a visually noticeable difference can still receive a fairly high similarity: the stored professional spread is broad. That spread includes varying movements and measurement conditions; it is not an exact biomechanical acceptance interval.

### 15.5 Form a feature subscore over the movement

The code calculates similarity at each of the 60 aligned positions, then takes a weighted average for each feature:

```text
feature_similarity = sum(weight[t] × similarity[t]) / sum(weight[t])
```

Positions 30–50 inclusive have weight 2; other positions have weight 1. With 60 positions, that is 21 doubled positions and 39 ordinary ones, giving total weight 81.

This emphasizes the reference timeline's approximate action region. It does not restrict scoring to a single hit frame or exclude all preparation/follow-through. Because DTW can move source samples, these weights refer to the aligned comparison positions, not verified physical impact instants in the original video.

An isolated bad point has limited influence on a whole-curve average. A low subscore usually requires a substantial or sustained difference in weighted positions, not one ordinary brief discrepancy.

### 15.6 Could a feature score realistically reach the twenties or thirties

Yes, but it should not be forced merely because a recording was intended to be bad. If a feature stays about three stored spreads away over most of its compared movement, its similarity can be around 23. A smaller difference affecting only a few positions will not have the same effect.

For an imaginary knee comparison with mean 140°, spread 25° and player value 180°:

```text
z = (180 − 140) / 25 = 1.6
single-position similarity ≈ 66/100
```

Even a clearly straighter projected knee need not produce a score of 20. The reference spread, softness and duration of the difference all matter. Different features also have different feasible ranges and reference variability.

This is why the question of low subscores is different from the question of a low overall score. It is also why the team should not change parameters simply to make a desired demo recording receive a particularly low number.

### 15.7 Combine the feature subscores

The overall similarity combines two averages:

```text
M = mean of all available scored feature similarities
W = mean of the two lowest available feature similarities

overall_score = 100 × (0.5 × M + 0.5 × W)
```

The mean term represents the movement broadly. The weakest-two term gives substantial differences extra influence so eight strong measurements do not entirely conceal one weak one.

For an imaginary example with eight feature scores of 90 and one of 50:

```text
Mean of all nine   = (8 × 90 + 50) / 9 ≈ 85.56
Mean of weakest 2  = (50 + 90) / 2 = 70
Overall            = 0.5 × 85.56 + 0.5 × 70 ≈ 77.78
```

This is an explanation of the aggregation, not a reconstruction of one saved result. The actual calculation uses unrounded similarities. If fewer features are available, it combines those available terms; the quality gates separately prevent an excessively unsupported movement from reaching scoring.

### 15.8 Why the four aspect cards do not average to the overall score

The interface groups detailed scores for readability:

| Aspect | Features grouped |
|---|---|
| Arm position | Elbow angle and arm/shoulder angle |
| Knee bend | Racket-side and other knee angles |
| Body posture | Shoulder direction, hip direction, separation and torso lean |
| Wrist height | Hand-height feature |

An aspect is the ordinary mean of its constituent reported feature scores. If a required component is unavailable, that aspect is left ungraded rather than silently averaging only the convenient part.

The overall score uses the different mean-plus-weakest-two formula above. It is not an equal mean of the four cards. For example, Body posture can look high even when one of its four constituents is weaker, and that weaker feature can still influence the overall weakest-two term.

### 15.9 Precision and rounding

Internally, feature similarities are numerical values between zero and one. The result reports them rounded to two decimals, so a stored `0.75` is displayed as 75/100. The overall result is reported to one decimal and the large browser number is rounded to an integer.

The aspect calculations use the reported feature values, while the overall calculation uses the scorer's more precise values. Consequently, reconstructing the final score from rounded displayed cards can differ slightly from the actual result.

The advice filter also uses the unrounded feature similarity before those display values are produced. A value just under 0.90 can therefore be shown rounded as 90 and still receive advice.

### 15.10 What changed in calibration and what did not

The current softness is 1.75. Earlier trials compared it with the more forgiving 2.0 and the stricter 1.5. The selected setting was a conservative adjustment after checking sampled clips; it was not established as an optimal coach-calibrated threshold.

The current default keeps the 50/50 aggregation, weakest-two count, feature definitions, temporal weights and saved references. The more recent timing changes can still change scores by changing which movement is compared. A higher or lower result after correcting an anchor does not necessarily mean a change in scoring harshness.

## 16 Selecting advice and assigning its phase

### 16.1 A finding and a coaching cue are different

A **finding** describes a numerical difference: which feature differs, in which direction, by how much, and in which approximate part of the source movement. A **coaching cue** turns that finding into an observation, suggestion and practice drill.

For an imaginary lower elbow angle, the finding means the projected elbow is more bent than the matched reference. The coaching cue might suggest leaving comfortable space for the racket arm. The cue is a practical interpretation of the measurement, not another neural-network prediction of the player's intent.

The scorer defines the numerical finding. [`padel/advice.py`](../padel/advice.py) supplies rule-based templates adapted from the coaching sources recorded in [`advice-sources.md`](advice-sources.md). There is no ChatGPT/OpenAI API call generating a new judgement for each upload.

### 16.2 Why the number of advice cards varies

The application requests all available ranked feature differences from the scorer. It then keeps a feature's candidate when its **unrounded feature similarity is below 0.90**, ordered from the weakest score upward.

There is no fixed quota of three and no rule saying an overall score of 96 must receive one card while 70 must receive five. The number follows the individual feature comparisons. It can be zero, one, more than three, or up to the available nine scored measurements.

A very high overall result can still have one feature below the advice cutoff. A lower overall result can have several. Both knees can produce cards with similar wording because they are separate measurements; the current implementation does not merge them into one combined knee recommendation.

The standalone scoring function retains a default limit of three differences for compatibility with older tools. The app explicitly requests all candidates, then applies the variable-count filter. Reading only that standalone default would give the wrong description of the website.

The 0.90 cutoff is a presentation setting for useful differences, not an expert-validated boundary between correct and incorrect technique.

### 16.3 How one feature's finding is chosen

For each candidate feature, the scorer locates the aligned position with the largest absolute standardized difference. It uses the signed difference there to choose higher/lower wording and reports its size in the feature's own units.

The feature subscore is a weighted average over the curve, while the finding highlights one maximum. They summarize the same feature in different ways. A local maximum can therefore look notable even when the full feature score remains relatively high.

This maximum can also depend on later feature filling. A finite maximum is not automatically proof of a directly observed source posture, and the current advice logic does not fully solve that feature-specific evidence problem.

### 16.4 Why DTW once caused misleading phase wording

DTW matches a source movement position to a position on the professional timeline. Those positions need not have the same broad phase label.

For an imaginary example, a high hand observed during preparation might be matched to reference position 31 because it gives a good numerical correspondence. Position 31 belongs to the comparison's nominal action region. Labelling the advice solely from that destination would incorrectly say around contact even though the source sample was earlier.

The numeric comparison can be unchanged while the explanation of where it came from is misleading. This is why phase wording needed its own correction rather than a change to score weights.

### 16.5 The current source-based phase handling

`resample_positions` preserves which fractional source-frame positions each normalized sample represents. `align_to(..., return_path=True)` exposes the same DTW path used for the numerical alignment.

For each aligned position, the scorer maps the matched source samples back to their original fractional positions. If several samples contribute, their mean source position represents that finding's location. The normal 30–50 boundaries are also mapped onto the unwarped source timeline.

The advice phase is then classified from that source position. The displayed wording becomes:

| Internal phase | Player-facing wording |
|---|---|
| `before` | During preparation |
| `at` | Around contact |
| `after` | During the follow-through |

This preserves the provenance of the numerical comparison. It does not change the DTW path, similarity formula or score values merely to rename a phase.

### 16.6 What these phase labels actually mean

They are coarse regions relative to the estimated action anchor, not the output of an independent preparation/contact/follow-through recognition model. Around contact spans a region, not one exact collision frame.

Many preparation findings can be reasonable if the largest differences occur early, such as a straighter knee held throughout preparation. The number of cards saying preparation does not alone establish a phase-detection bug.

However, a wrong anchor can still shift these regions relative to the physical shot. Source tracing fixes a DTW destination-label problem; it does not independently establish that the detector selected the true impact. A many-to-one DTW match also has a representative mean source position, not a guarantee that every contributing source sample belongs to one exact phase.

### 16.7 Sources and interpretation of practical advice

The template sources include groundstroke guidance from the LTA, The Padel School and KNLTB, documented with links in [`advice-sources.md`](advice-sources.md). Our implementation connects a feature/direction/phase to a cue; those organizations did not validate our score thresholds or automatically approve each individual result.

Shot context matters. A high preparation can be appropriate for a volley-style action. A pooled forehand/backhand comparison and a generic groundstroke cue cannot fully interpret every incoming ball or tactical situation. Advice should therefore be treated as a comparison prompt for review, not a command to force every professional movement toward one identical posture.

## 17 Reading the result screen and comparison charts

### 17.1 The two headline numbers answer different questions

The overall score describes similarity under the feature/alignment calculation. Pose confidence describes coverage under the implemented calculation in Section 14. They should be read together.

High similarity with reduced coverage can mean the constructed comparison looks close but some body-point evidence was missing. High coverage can mean many accepted points were available while some were misplaced. Neither combination certifies the correctness of every coaching claim.

The result is a snapshot of the code and input used when the job ran. Keeping an old tab open while changing the application does not automatically recalculate that result.

### 17.2 What the chart lines and shaded area represent

For a selected feature, the browser chart shows:

- The player's feature after resampling and the same alignment used by the scorer.
- The stored professional mean curve.
- A shaded band equal to the professional mean plus/minus its stored standard deviation.

That band is not the minimum-to-maximum envelope containing all professional examples, a confidence interval for a coach's ideal technique, or a universal correctness boundary. Its width also reflects the chosen source examples and measurement pipeline.

The plot's horizontal axis is normalized swing progress, not source video seconds. Its contact marker is at the reference layout's index 40. DTW can move source samples, so pointing at that vertical line is not equivalent to locating a verified physical impact frame in the original video.

The player's line can include estimates produced by the later feature filler. A continuous plotted curve therefore does not establish continuous direct visibility.

### 17.3 Why a high score can coexist with visible differences

A wide stored spread makes a given difference less extreme in z units. Softness moderates the similarity penalty. A short local difference is averaged with the rest of the curve. DTW can accommodate local timing differences. Finally, the overall and grouped calculations combine several features.

These mechanisms explain the number; they should not be hidden by treating the displayed percentage as a universal sports grade. Inspecting the detailed scores, curves, footage and tracking notices is more informative than reading only the large overall number.

## 18 Producing the analysed video and PDF

### 18.1 YOLO supplies points and OpenCV draws their appearance

A pose estimate is numerical data. It does not inherently contain a coloured skeleton video. In this project, [padel/overlay.py](../padel/overlay.py) takes the prepared keypoints and explicitly draws them on decoded frames.

The drawing function keeps a list of pairs of joint indices called `EDGES`. For example, `(5, 7)` connects the left shoulder to the left elbow and `(7, 9)` connects that elbow to the left wrist. OpenCV's `line` draws a connection when both endpoints are usable. OpenCV's `circle` draws each usable joint. `putText` writes the stroke label and score. Colours distinguish sides of the body, and line/circle sizes scale with image height.

The roles are therefore:

```text
YOLO + PyTorch: estimate where the body points are
Our processing: choose a player, prepare points, select and analyse a stroke
OpenCV: draw the requested points, lines and text into video frames
FFmpeg: encode the resulting frames into the normal browser-friendly output
```

Ultralytics also provides plotting utilities, but the application's analysed video uses our OpenCV drawing code. Saying “YOLO draws our skeleton video” would skip the separate visualization stage.

### 18.2 What is drawn and what is highlighted

Normally, the skeleton is drawn over a copy of each original image. Selecting the skeleton-only option uses a black image of the same size instead. It changes the background, not the pose estimation or similarity calculation.

The stroke label appears within the selected analysis window. Extra circles highlight usable wrists within two frames on either side of the estimated contact frame. These circles visualize the selected estimate; they are not additional evidence of ball–racket contact. The overlay draws both usable wrists during that highlight, rather than treating its circle as a separately detected racket.

There is also a distinction between the prepared keypoints returned by the clip extractor and the additional left/right correction inside the numerical analysis. The renderer receives the extractor's prepared points. It does not receive every subsequent correction made to the local analysis array. Consequently, the video is useful for inspection, but it is not a frame-by-frame drawing of every intermediate array used by the scorer.

### 18.3 Encoding the output video

OpenCV first writes frames to an intermediate file such as `overlay.raw.mp4`, using the `mp4v` codec. If FFmpeg is available on the system's executable search path, the application converts that file to H.264 using `libx264`, with `yuv420p` pixel format and `+faststart`. These settings improve playback compatibility in browsers and on phones. The raw intermediate is deleted after a successful conversion.

The analysed video is constructed from decoded images; the pipeline does not restore the original audio track. This is separate from the technique calculation.

If FFmpeg is absent, the application keeps the OpenCV-generated MP4 as the output. That is a fallback, and some phones may not play it. Having an `.mp4` extension alone does not guarantee compatibility: MP4 is a container, while `mp4v` and H.264 describe different ways of compressing its video.

### 18.4 The PDF is another presentation of the same analysis

[padel/report.py](../padel/report.py) uses ReportLab to create a PDF from the completed result dictionary. The report contains the existing scores, advice and comparisons. Downloading it does not run YOLO again, select a different stroke, or calculate a new score.

The PDF is created when requested, then reused for later requests for that job. A temporary file is completed before replacing the final `report.pdf`, so a download does not intentionally publish a half-written report.

The browser charts are drawn using browser SVG, while the PDF charts are ReportLab vector drawings. Matplotlib is useful in development and evaluation scripts; it is not what draws the ordinary interactive result chart. These are different renderers presenting the same underlying comparison.

## 19 The website, server and temporary storage

### 19.1 What happens after pressing Analyse

The browser displays HTML and CSS and runs JavaScript. When the user chooses a video, racket hand and stroke type, JavaScript submits them to the laptop's server. FastAPI defines how that request is handled, and Uvicorn runs the server that receives it.

The server creates a job with a 12-character hexadecimal identifier and saves an uploaded copy inside `data/jobs/<job_id>/`. It puts the job in a queue and immediately returns the identifier. One background analysis worker processes queued jobs in order. Another background task handles periodic cleanup.

The browser checks the job status until the analysis finishes. A job can be `queued`, `running`, `done` or `error`. During processing, progress stages include pose extraction, numerical analysis and overlay creation. A completed analysis can also contain a readable analysis failure, such as insufficient racket-arm evidence; that differs from an unexpected processing exception.

The important separation is that uploading a video is one request, the expensive analysis happens in the worker, and viewing or downloading its result uses later requests. The browser does not need to hold one upload request open for the entire computation.

### 19.2 The main routes

A route is a URL pattern associated with a server function. `{job}` below is replaced by the actual job identifier.

| Request | Purpose |
|---|---|
| `GET /` | Serve the web interface. |
| `POST /analyze` | Accept a video and settings; create and queue a job. |
| `GET /status/{job}` | Return the processing state and stage. |
| `GET /result/{job}` | Return the completed analysis as JSON. |
| `GET /video/{job}` | Serve the analysed video for playback. |
| `GET /download/video/{job}` | Serve that video as a named download. |
| `GET /report/{job}` | Create or reuse the PDF and serve it as a download. |

JSON is a structured text format for values such as names, numbers, lists and dictionaries. It is how the server sends numerical results to the browser; it is not a neural-network format.

### 19.3 Which computer performs the work

When a phone opens the laptop's address, the phone supplies the interface and uploads its file. The laptop runs Python, the pose network and the scoring pipeline. Opening the page on a phone does not move PyTorch onto that phone.

`localhost` means “this device.” On the laptop, `http://localhost:8000` refers to the laptop. On a phone, that same text refers to the phone. To reach the laptop from the phone, use the laptop's network address printed by the launcher, with both devices connected to a network that permits communication between them.

The application does not call an OpenAI API or ask a language model to grade the stroke. Once dependencies and pose weights are available locally, its pose inference, references, scoring and advice generation run locally.

### 19.4 What exists in memory and what exists on disk

The server's job lookup and result dictionaries are held in the running Python process's memory. Uploaded copies, generated videos, PDF files and cleanup markers occupy disk storage in job folders.

Stopping the server discards its in-memory lookup. Old generated files can still exist on disk, but the current server does not reload them into a persistent results database when restarted. An old result tab may therefore stop working after restart even before its files have expired. Re-uploading the source clip creates a fresh result.

This is why storage and memory must be distinguished. Accumulating generated videos consumes storage. Loading a model and processing frames also uses working memory, but deleting an old MP4 addresses the former issue.

### 19.5 The implemented cleanup procedure

In normal operation, the uploaded copy is deleted after processing finishes, including a failed processing attempt. The source file selected by the user remains on their computer or phone; deleting the server's upload copy does not delete that original.

Generated result folders expire after **24 hours without use**. Cleanup runs at startup, before queuing a new analysis, and every ten minutes while the server runs. Access to a status, result, video or download refreshes the last-used marker. Completion also refreshes it, giving a completed job its viewing period after processing.

Queued and running jobs are protected. A video or PDF being sent to a viewer has explicit protection until the response finishes or fails. Closing the terminal does not immediately delete all recent results; expired leftovers can be collected the next time the server starts.

The cleaner deliberately recognizes only generated job folders immediately inside the configured jobs directory. It skips symlinks, nested folders, unknown filenames and folders containing user-added files. This protects unrelated content rather than treating every folder under `data/` as disposable.

Downloads saved on the user's device are independent copies. Cleanup does not delete them. The original `Videos/` directory, reference files and shared `testing-set/` are not targets of this job cleanup.

An explicit developer setting, `keep_uploads=True`, retains uploaded copies and disables automatic result expiry. It is for debugging rather than the normal setup. The implementation and retention tests are described in [result-retention.md](result-retention.md).

### 19.6 What is still intentionally simple

The app is a local prototype with one processing worker, not a multi-user service with a permanent account/results database. It does not provide a full production upload-management system. Unknown or expired job links and some browser polling exceptions do not have a redesigned recovery flow. Those interface exception cases were deferred; they should not be described as already solved by the storage-cleanup work.

None of these choices changes the similarity formula. They affect how an analysis is submitted, retained and accessed.

## 20 Installing and running the project

### 20.1 What a teammate needs

A teammate needs the repository, a suitable Python installation, a local virtual environment containing the project's packages, the YOLO11m pose checkpoint, and FFmpeg for the normal video output. The two built professional references are already in `reference/`. The four selected test clips are in `testing-set/`.

They do **not** need the full professional match archive merely to run the existing app. That archive and its annotations are needed for rebuilding the professional preparation pipeline, not for comparing a new upload against the already-built `.npz` files.

The environment should be created on each computer. Copying another person's `.venv` is unreliable because it contains platform-specific executables and paths. The repository contains our code; installation supplies the external packages that code imports.

### 20.2 Creating the Python environment

Open a terminal in the project directory. On macOS, with a suitable Python 3.12 installation available:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install numpy scipy opencv-python ultralytics torch torchvision fastapi uvicorn python-multipart reportlab
```

For the tests and optional development plots:

```sh
.venv/bin/python -m pip install pytest httpx matplotlib
```

On Windows, the equivalent form is:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy scipy opencv-python ultralytics torch torchvision fastapi uvicorn python-multipart reportlab
.\.venv\Scripts\python.exe -m pip install pytest httpx matplotlib
```

These commands use the environment's Python directly. Activating the environment is a convenience, not a prerequisite for those commands. If it is activated, plain `python` normally resolves to the environment's interpreter.

Installing FastAPI also installs supporting dependencies such as Starlette and Pydantic. Installing a top-level package can therefore install several other packages. Their presence is not evidence that we separately wrote or configured every one.

For PyTorch, the appropriate installation can depend on the operating system and available accelerator. The commands above describe a straightforward installation, not a guarantee that every machine will use a GPU. The current application does not explicitly force Apple's MPS backend in its normal entry point.

### 20.3 The version snapshot used on this Mac

These were the installed versions inspected for this guide on 9 December 2026. This table records the existing environment; it is not a claim that a teammate must upgrade all packages to these versions or that unpinned installations reproduce it exactly.

| Component | Inspected version |
|---|---:|
| Python | 3.12.16 |
| Ultralytics | 8.4.228 |
| PyTorch (`torch`) | 2.15.0 |
| TorchVision | 0.29.2 |
| OpenCV (`opencv-python`) | 5.1.0.95 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| FastAPI | 0.165.2 |
| Uvicorn | 0.55.0 |
| python-multipart | 0.0.34 |
| ReportLab | 5.1.3 |
| pytest | 9.2.0 |
| HTTPX | 0.29.0 |
| Starlette | 1.10.0 |
| Pydantic | 2.14.4 |
| Matplotlib | 3.11.2 |
| FFmpeg, an external executable | 9.1 |

MediaPipe is not installed in this inspected environment and is not the application's active pose estimator. Earlier installation notes included it while alternatives were being considered.

There is no checked-in dependency lockfile or requirements file in this snapshot. These setup commands and the version table therefore describe the current setup without pretending that dependency locking has already been implemented. A future environment export would be a separate maintenance change.

### 20.4 Installing FFmpeg and placing the weights

On this Mac, FFmpeg is installed through Homebrew and is available at `/opt/homebrew/bin/ffmpeg`. A typical Homebrew installation command is:

```sh
brew install ffmpeg
ffmpeg -version
```

FFmpeg is not installed into `.venv` by those commands. It is an external program found through the system's `PATH`. On another operating system, install a suitable FFmpeg build and ensure that `ffmpeg` can be found from the terminal that starts the app. The [FFmpeg download page](https://ffmpeg.org/download.html) lists platform-specific routes.

By default, the server expects `yolo11m-pose.pt` in a `models/` folder **beside the repository**, not inside `reference/`:

```text
parent-folder/
  models/
    yolo11m-pose.pt
  Project/
    padel/
    reference/
    .venv/
```

The folder named `Project` in this illustration can have a different checkout name. The relationship between it and the sibling `models` folder is what matters.

Alternatively, set `PADEL_WEIGHTS` to the checkpoint's actual path before starting the server. In a macOS shell:

```sh
export PADEL_WEIGHTS="/absolute/path/to/yolo11m-pose.pt"
.venv/bin/python -m padel.server
```

In Windows PowerShell:

```powershell
$env:PADEL_WEIGHTS = "C:\path\to\yolo11m-pose.pt"
.\.venv\Scripts\python.exe -m padel.server
```

These are illustrative paths, not paths a teammate should paste unchanged. The file is the pretrained pose checkpoint discussed in Section 5; the two `.npz` references serve a different purpose.

### 20.5 Starting using and stopping the app

On the current Mac, double-click `Start Padel.command` inside the project. It finds the local `.venv`, starts the server and opens the browser when the app responds. If the same app is already running, it opens it rather than starting a second copy. If port 8000 belongs to another program, it reports that conflict instead of killing that program.

The cross-platform terminal entry point is:

```sh
# macOS, from the project directory
.venv/bin/python -m padel.server
```

```powershell
# Windows, from the project directory
.\.venv\Scripts\python.exe -m padel.server
```

Open `http://localhost:8000` on the laptop, or the printed laptop address on a phone on the same Wi-Fi. Select the correct stroke and racket hand, choose a short clip, and submit it. Keep the server's terminal open while using the app. Press **Control+C** in that terminal to stop it normally.

The launcher is a macOS shell script; Windows teammates should use their Python command rather than expecting `.command` to function as a Windows application.

### 20.6 Running the software checks

From the project directory:

```sh
.venv/bin/python -m pytest -q
```

On Windows, replace the interpreter with `.\.venv\Scripts\python.exe`. `python -m pytest` ensures that the tests run under the intended interpreter instead of accidentally finding a different globally installed `pytest`.

Many tests use small constructed arrays or fake analyzers. This makes mathematical and server checks repeatable without requiring a new model inference for every test. Passing these checks is valuable, but it is different from validating pose locations or technique grades against independent expert labels.

### 20.7 Common setup confusions

| Symptom or question | Explanation and first check |
|---|---|
| `ModuleNotFoundError` although a package was installed | Check that installation and startup use the same `.venv` Python. |
| The weights file cannot be found | Check the sibling `models/` location or `PADEL_WEIGHTS`. A professional `.npz` reference cannot replace a pose `.pt` file. |
| Analysis works but the video will not play on a phone | Check that the server can find FFmpeg; the fallback codec is less compatible. |
| The phone cannot open `localhost:8000` | Use the laptop's printed network address; `localhost` on the phone means the phone itself. |
| A previously open result disappears after restart | Results are not restored from a database. Re-upload the original clip. |
| A running page still shows an earlier score | Old results are snapshots; refresh/re-upload to create an analysis with the current code. |
| A clip returns a tracking failure | Check the actual footage and selected hand/type; a failure is not necessarily an installation problem. |
| Double-clicking the launcher does not start another server | It may have detected the existing app or a busy port. Read its terminal message. |

## 21 Testing the implementation and interpreting the evidence

### 21.1 Different tests answer different questions

“Does the system work?” can mean several things. Separating them prevents one successful check from being used to support a larger claim.

| Question | Suitable evidence |
|---|---|
| Is the angle or DTW calculation implemented as intended? | Constructed numerical examples and automated tests. |
| Can a user upload a file and receive a playable video and PDF? | An end-to-end application check. |
| Did an edit preserve the previous forehand behaviour? | Replaying the same cases and comparing outputs before/after. |
| Is the chosen contact frame physically close to impact? | Reviewing the actual frames, ideally against independent annotations. |
| Does a score correspond to a coach's technique assessment? | Independent coach-labelled evaluation across suitable examples. |
| Does it generalize to other people, cameras and shot situations? | A sufficiently varied evaluation set with those factors controlled or reported. |

Automated software tests, successful browser results, correct-looking anchors and validated coaching usefulness are related, but they are not interchangeable evidence.

### 21.2 Checks recorded for the current changes

The backhand-fix verification recorded **294 passing automated tests**. It also compared eleven cached forehand cases and found their outputs unchanged, replayed six older backhand cases, and checked seven fresh uploads through the running app: three forehands and four backhands. These are records of the verification performed for the changes, not newly invented test counts for this document.

Two previously problematic backhands illustrate why the fix must be assessed through timing rather than through a desired direction of score change:

| Source clip suffix | Previous selected frame | Revised selected frame | Previous score | Revised score |
|---|---:|---:|---:|---:|
| `seg03.MOV`, starting at source time `00.00.23.386` | 45 | 33 | 80.7 | 77.7 |
| `seg11.MOV`, starting at source time `00.02.08.872` | 61 | 43 | 83.4 | 84.3 |

The score went down in one case and up in the other. That is expected when changing which movement samples are compared while keeping the scoring formula unchanged. A contact-selection correction is not a rule for always lowering team scores or raising professional scores.

The unchanged forehand cases support a regression claim: the backhand-specific cue did not change those recorded forehand outputs. They do not establish that every possible forehand is correctly analysed.

### 21.3 The shared four-clip set

[testing-set/README.md](../testing-set/README.md) explains how teammates can repeat the four selected examples. Use **Right** as the racket hand for all four and select the matching stroke type.

| Shared original clip | Stroke | Recorded similarity | Rounded screen score | Pose confidence |
|---|---|---:|---:|---:|
| [Professional forehand](../testing-set/forehand/professional.MP4) | Forehand | 91.5 | 92 | 97% |
| [Team intended-error forehand](../testing-set/forehand/team-intended-error.MOV) | Forehand | 81.1 | 81 | 53% |
| [Professional backhand](../testing-set/backhand/professional.MP4) | Backhand | 89.3 | 89 | 86% |
| [Team intended-error backhand](../testing-set/backhand/team-intended-error.MOV) | Backhand | 78.2 | 78 | 91% |

These are observed results from the local application on 9 December 2026. They are not required scores that future implementations must force every run to reproduce. Differences in model packages, numerical execution or the analysis logic can require a new result record.

The files are byte-identical copies of the selected originals, with no skeleton or score burned into them. Their combined size is 28,586,566 bytes, approximately 27.26 MiB. The [manifest](../testing-set/manifest.json) records original filenames, project-relative source paths, sizes and SHA-256 checksums. A checksum is a fingerprint of file content; matching it verifies the copy rather than verifying a player's technique.

The original broad `Videos/` collection remains excluded from Git. The deliberately shared `testing-set/` has an ignore-rule exception and belongs to the repository. It is not a generated-results folder and is not subject to result expiry.

These demonstration clips and the professional strokes that were used to build `reference/` are different collections. A “professional test clip” uploaded through the website is an input being evaluated, not automatically one of the records used to build the stored reference.

### 21.4 The known remaining timing approximation in the team backhand

Later visual review of the shared team backhand, originally ending in `seg12.MOV`, found that the selected frame was **59**, about **1.97 seconds** into the clip. Visual inspection placed physical contact around frames **50–51**, about **1.67–1.70 seconds**. The colour-based ball detector supplied no accepted hint in this case, so the existing arm-motion fallback remained in control.

The difference is about 0.27–0.30 seconds. It is a known approximation, rather than evidence that physical contact was correctly detected just because the clip returned a plausible result. The current prototype retained that behaviour after review.

A diagnostic experiment kept the same cached pose and similarity formula but supplied earlier timing hints. Frame 50 produced about **82.0**, and frame 51 about **82.1**, compared with the retained result of **78.2**. Those hints were investigative overrides, not a deployed manual-contact feature or a new detector. They show that timing can affect both the comparison and score; they do not establish a coach-verified score of 82.

This case also explains why a high pose-confidence value does not certify the anchor. The displayed 91% describes coverage of accepted measurements. A largely available but misplaced wrist can still produce the wrong movement peak.

### 21.5 What the professional-versus-team ordering tells us

The selected professional example scores above the selected team example for both stroke types. Their detailed curves and feedback can be used to explain what the implemented measurements are detecting. For example, the selected team forehand shows a straighter knee curve relative to its professional reference.

That ordering is useful demonstration evidence. Four selected inputs, however, do not establish the accuracy of the whole scoring system. A near-net professional shot can differ from the pooled reference because of shot context, and a team stroke can match several measured features despite an intended mistake.

The team forehand also carries reduced pose confidence and an arm-tracking caution. That context should remain attached to its interpretation, rather than treating 81 as an equally certain judgement to every other displayed score.

### 21.6 Why recording intention is not a technique label

The team recorded several attempts for each situation because non-professionals cannot reliably produce the intended movement on command. An attempt recorded as “bad” can contain a good action, and an attempt recorded as “normal” can contain an unintended technical problem. The user's observation that some intended bad shots actually looked good is consistent with this distinction.

The filenames therefore describe **recording intention**, not independently established technique quality. Averaging all clips within those folders and treating the difference as scoring accuracy would mix the intended condition with what actually happened.

For demonstration selection, it is reasonable to visually review the attempts and choose one or two that clearly show the movement being discussed, keeping the originals and their provenance. Those are selected examples, not an unbiased benchmark. If a later evaluation needs good/bad labels, the actual strokes need separate assessment with defined criteria, preferably by an appropriate coach. Choosing a clip because it visibly demonstrates a point is different from adjusting the scorer until it gives a desired number.

## 22 What the current system can and cannot establish

### 22.1 Camera geometry still affects the measurements

Normalizing distances by torso length reduces dependence on how large the person appears. Joint angles also avoid direct dependence on absolute pixel scale. Neither operation reconstructs depth or removes perspective.

Imagine an elbow bent identically in two recordings. Viewed from the side, the bend may be clear; viewed along the forearm, its projected points can look almost straight. The real three-dimensional action is the same, but the measured two-dimensional angle changes. A camera moving during the clip introduces additional problems that a fixed-view reference comparison does not remove.

The projected shoulder line, hip line and torso lean must therefore be explained as image-derived proxies. The app does not measure true three-dimensional axial rotation, racket-face orientation, ball speed or shot outcome.

### 22.2 Pose estimates can be missing or wrong

Occlusion is normal in sport, particularly when the racket arm crosses the body during a backhand. The design allows some missing evidence through short pose interpolation, selected-arm quality checks and feature-level filling. It does not demand perfect visibility of all seventeen points throughout the clip.

The trade-off is that a numerically complete comparison can contain estimated values, and a confident pose model can still put a wrist on the wrong visible structure. Current coverage indicators reveal some missingness but do not solve incorrect accepted coordinates. The longer feature filler also does not provide a guarantee that every phase-specific advice point was directly observed.

This is the retained missing-data compromise described in Section 14. It should be explained as a design limitation rather than described either as flawless evidence handling or as an automatic reason to reject every partially hidden stroke.

### 22.3 Event timing remains an estimate

Arm speed is a useful cue for the main action, but maximum arm speed need not occur at ball contact. A returning or incorrectly located wrist can create another peak. The reacquisition guard handles a defined subset of those cases; the backhand ball cue can help when its trajectory is sufficiently observable.

The cue's absence does not prove that no ball was present. It means no candidate satisfied its current conditions. The fallback can then retain a late peak, as the shared team-backhand case demonstrates.

An anchor affects window selection, resampling and phase wording. DTW can accommodate some temporal mismatch but cannot verify the original impact or guarantee that an incorrect window becomes correct. The source-based phase fix removes the separate mistake of assigning a phase solely from a warped reference location; it does not turn an approximate contact estimate into ground truth.

### 22.4 The reference is useful but narrow

The final references pool selected strokes from two professional matches involving eight players. They do not provide a universal distribution for every player, level, camera angle or shot situation. Individual strokes contribute to the pooled statistics; athletes are not reweighted to contribute equally.

The source labels distinguish forehand and backhand without providing a separate active groundstroke-versus-volley reference in this app. Different legitimate shot situations can therefore broaden the distribution or produce feedback that needs context. The hand-height advice refers to standard groundstrokes; it should not be interpreted as a universal instruction for a high volley.

A wide professional standard deviation can reduce a standardized difference and yield a high feature score even when the plotted curves look visibly different. Reference filtering and the standard-deviation floor are part of the result's meaning, not invisible proof that a high score must be correct.

### 22.5 The score is engineered rather than coach calibrated

Softness, temporal weighting and the mixture of average and weaker-feature similarities are explicit design settings. They make the output explainable and responsive to several features. They have not been calibrated into a general coach's 0–100 scale with independent technique labels.

The absence of such calibration is why the result screen describes similarity. It is also why a professional does not have to score 100, a team player can score highly, and a moderately low subscore should be read alongside the relevant curve and footage.

The current software is usable for the intended local prototype and selected demonstrations. That statement concerns its implemented workflow and documented examples; it should not be enlarged into a claim of universally correct coaching or reliable scoring for every camera setup.

## 23 One complete imaginary example

This example combines the earlier ideas without requiring the reader to inspect code. Its frame numbers and measurements are imaginary; it is not an extra measured test result.

### 23.1 Upload and pose extraction

Suppose a right-handed player uploads a three-second forehand recorded at 30 frames per second. The decoder returns 90 images, indexed 0 through 89. The player selects **Forehand** and **Right**.

YOLO estimates boxes and seventeen body points in each image. The application initially follows the largest detected person and then uses box overlap to maintain that selection. After choosing one person per image, its raw pose array has shape `(90, 17, 3)`.

A wrist is unavailable for two frames between usable observations. At 30 FPS, the short-gap allowance is approximately three frames, so this bounded gap can be interpolated. The observation mask keeps those two frames distinct from directly accepted detections. A longer unbounded gap at the end would not receive the same pose-level fill.

The accepted runs are smoothed, and left/right consistency is handled as described earlier. The resulting numerical points are estimates ready for movement analysis, not technique scores.

### 23.2 Movement selection and quality

Assume the arm-motion calculation identifies one dominant episode from frames 30 to 65, with no competing episode strong enough to make the result ambiguous. Sustained wrist/elbow activity selects frame 45 as its anchor. This is a forehand, so the optional backhand ball cue is not used.

At 30 FPS, the context margin is about three frames and the anchor cap is about twenty-one frames on each side. The current window rules give:

```text
start = max(0, episode_start - 3, anchor - 21)
      = max(0, 27, 24) = 27

end   = min(89, episode_end + 3, anchor + 21)
      = min(89, 68, 66) = 66
```

The selected interval contains forty source frames, 27 through 66 inclusive. Its anchor is local index `45 - 27 = 18`. Physical contact has not been independently verified merely by doing this arithmetic.

Suppose the racket arm passes the whole-window and critical-interval evidence checks, and enough of the nine default features are finite. The analysis proceeds. Had those checks failed, the app would have returned a readable failure instead of continuing to a forced score.

### 23.3 Feature extraction and time normalization

The application calculates the ten geometric/speed features for the prepared sequence, then uses the selected window. For example, each knee angle comes from hip–knee–ankle coordinates; wrist height comes from the wrist's vertical position relative to the shoulder centre, divided by torso length.

The window has forty source frames. Resampling creates sixty samples, placing local source frame 18 at normalized index 40. The samples before and after the anchor are interpolated separately. This gives a common initial layout without claiming that the uploaded clip originally contained sixty frames.

The forehand reference is loaded from `reference/forehand.npz`. The nine default features are scaled for DTW, and one joint-feature path aligns the player's movement to the reference. Wrist speed is not added as a tenth technique score. Source positions are retained for later phase wording.

### 23.4 Numerical comparison and feedback

At an imaginary comparison step, suppose the reference knee mean is 140 degrees, its standard deviation is 25 degrees, and the player's aligned value is 180 degrees. The standardized difference is `(180 - 140) / 25 = 1.6`. With softness 1.75, that step's similarity is approximately 65.8%.

That is one step, not yet the knee's final subscore. The application calculates similarities across all sixty samples and applies the temporal weights. It repeats this for the other available features, then mixes their overall average with the average of the two lowest feature similarities.

Suppose the knee's complete subscore is below the advice cutoff and it is among the ranked findings. The system finds its largest standardized local difference, traces that difference back to the source timeline through the DTW path, and selects the corresponding knee cue. If the source location belongs to the preparation portion, it says “during preparation,” even if alignment moved those measurements toward the reference contact region.

The advice is generated from a rule template. It is not a new neural-network conclusion about the ball or a free-form language-model judgement.

### 23.5 Display downloads and cleanup

Assume that 70% of frames in the selected window have all three racket-arm points directly observed, and pre-filler feature coverage is 95%. The confidence calculation takes the smaller value and displays approximately 70%. The score is not multiplied by 0.70. The arm-tracking caution appears because observed arm coverage is below 80%.

OpenCV draws the prepared skeleton and score label into frames. FFmpeg encodes the output. The browser displays the saved result and draws comparison curves. If requested, ReportLab generates a PDF from that same result.

The uploaded server copy is removed after processing. The generated result remains available during the running server's job lifetime and retention period. Opening it refreshes its last-used marker; saving a download produces an independent copy. Expired generated folders are later cleaned up, while the original recording and shared testing clips remain untouched.

## 24 Questions the team should be able to answer

These answers are for discussion practice. The earlier chapters supply the explanations and qualifications behind them.

### 24.1 Did we train YOLO to recognize good and bad padel technique

No. We use a pretrained YOLO11m pose network to estimate people and COCO-style body points. We built the movement-processing and reference-comparison system around those estimates. The system has no trained good/bad technique classifier and does not automatically classify the selected stroke as forehand or backhand; the user supplies that choice.

### 24.2 What is our contribution if the pose network already exists

Our contribution includes adapting and inspecting professional annotations, tracking and assigning hitters, preparing stroke data, rerunning pose inference on targeted professional crops, defining pose-derived features, handling handedness and tracking issues, constructing DTW-aligned statistical references, selecting a single movement in a user clip, calculating similarity, assigning advice phases, and building the upload/results/video/PDF workflow.

We also tested regressions and documented limitations. Reusing a pretrained perception component does not mean that the component already contains the rest of that system. Equally, those contributions do not mean we invented YOLO, PyTorch, DTW or the joint-angle formula.

### 24.3 Why YOLO11m instead of the biggest model

YOLO11 is the chosen architecture generation, and `m` is the medium size within that generation. Size trades inference cost against benchmark pose performance. We selected a practical balance for the project, informed by model comparison and our environment. The official benchmark is supporting evidence, not proof that `m` is the best possible padel model or that its benchmark accuracy equals our technique-score accuracy.

### 24.4 Is PyTorch something we use or only something YOLO uses

Both descriptions need context. We primarily call the Ultralytics API rather than implementing the neural network ourselves. Its model execution uses PyTorch, and our environment installs PyTorch/TorchVision to support that workflow. We therefore use PyTorch as an underlying framework without having written a new training loop for this project.

### 24.5 What does the pose checkpoint contain and what does it output

The `.pt` checkpoint supplies the pretrained model and learned parameters used to perform inference. It is not a list of detected locations for our videos. Running the model on an image produces estimated boxes and keypoints. The application then extracts the chosen person's coordinates and confidence values and builds a temporal sequence.

### 24.6 Which lecture paradigm and output representation apply

At the pose-network level, YOLO11-pose is a one-stage detection-and-pose approach. The output consumed by our application is direct two-dimensional keypoint coordinates with keypoint confidence values. We do not consume a joint heatmap, Part Affinity Field, SimCC distribution or three-dimensional skeleton. Tracking the chosen detections across frames is an additional application operation, not a change that makes the network itself a separate crop-then-pose model.

### 24.7 Does the model understand the whole video at once

The active pose inference processes images frame by frame. Our code gives those estimates temporal meaning by following a player, smoothing accepted runs, selecting an episode and comparing feature sequences. The pose network is not an end-to-end video technique-grading model.

### 24.8 Are the references the original match videos or one file per player

Neither description is the runtime representation. The source videos and supplied annotations were used during preparation. Intermediate records represent individual strokes by selected tracked hitters. The final runtime files pool those prepared strokes by type: one forehand reference and one backhand reference, each holding mean and spread curves and metadata. They are not separate runtime templates for named players 1, 2, 3 and 4.

### 24.9 Why estimate poses again on professional footage

The supplied annotations give useful player locations and shot information. We use them to construct a targeted crop around the selected hitter for a stroke, then run our chosen pose estimator on each cropped frame and map its coordinates back. This gives a focused representation using our chosen model. It is not a guarantee of higher accuracy, an average of the old/new predictions, or a new training step.

### 24.10 What is the difference between 1.5, 40, 60 and 1.75

They belong to different stages. `1.5` scales the elbow-speed contribution when selecting motion, so activity is the maximum of wrist speed and 1.5 times elbow speed. `60` is the normalized sequence length. `40` is its zero-based anchor index before DTW. `1.75` is the similarity softness. None is a frame rate, a model-generation number or a rule that forces a hit to occur at original frame 40.

### 24.11 Why use DTW if we already have sixty samples

Equal length gives a common layout but does not guarantee equal local timing. One player can spend more of that layout in preparation and accelerate more abruptly. DTW finds a constrained correspondence between their feature sequences. It accommodates some timing variation; it does not identify physical impact or establish correct technique.

### 24.12 Why can a high-scoring player receive advice

The overall score combines several features. One feature can differ enough to merit a cue while the rest remain close. Advice filtering uses each feature's unrounded similarity, not a fixed number of cards based on the overall score. Conversely, the application need not invent three cues for a player whose available feature similarities all exceed the cutoff.

### 24.13 Why not penalize every hidden elbow frame

Missing visibility is not automatically poor technique. The app applies evidence checks and displays coverage separately. It permits some occlusion and fills some numerical gaps rather than subtracting a technique penalty for each hidden frame. The remaining limitation is that a filled feature segment is an estimate, not proof that the unseen elbow followed the predicted motion.

### 24.14 Why can pose confidence be high when timing is wrong

The display measures availability of accepted data. It does not test each coordinate against a manually labelled joint or contact event. A wrist can remain available and still be misplaced, so a motion peak can be wrong despite high coverage. The shared team-backhand example is a concrete instance.

### 24.15 Does 92 versus 81 prove the professional is eleven percent better

No. Those are similarity scores under this reference, features and settings. The difference is not a percentage difference in playing ability, a probability of winning or a validated coach's skill scale. It shows how the selected examples compare under the implemented measurements, with the associated tracking and timing limitations.

### 24.16 What are FastAPI, Uvicorn and the frontend each responsible for

HTML/CSS/JavaScript provide the page and its interactions. FastAPI defines the server routes connecting upload requests to our analysis and results. Uvicorn runs that application and handles its web-server execution. The numerical pipeline is Python code called by the server worker, not a score calculated by HTML or by Uvicorn itself.

### 24.17 Why use a virtual environment, and is Docker required

A virtual environment gives the project its own Python interpreter location and installed package set. It helps separate dependencies from unrelated Python projects. It does not include the operating system, automatically include FFmpeg, or make every computer identical. Docker can package a broader execution environment, but it is not part of our current implementation and is not required to run this project.

## 25 Finding the implementation in the repository

### 25.1 A practical reading order

A teammate does not need to start by reading every script. After understanding the examples in this guide, follow one uploaded clip through `analyze.py`, then inspect the functions it calls. Read the professional preparation scripts separately, because rebuilding the reference and analysing a new upload are different workflows.

The main runtime relationship is:

```text
Browser: padel/server/static/index.html
    ↓ upload and job requests
Server: padel/server/app.py
    ↓ background worker
Orchestrator: padel/analyze.py
    ├─ padel/pose.py: decode, infer, follow and prepare keypoints
    ├─ padel/contact.py: optional backhand trajectory hint
    ├─ padel/single_stroke.py: episode, anchor, window and evidence checks
    ├─ padel/features.py: handedness and geometric feature curves
    ├─ padel/scoring.py + padel/reference.py: alignment and similarity
    ├─ padel/advice.py: relevant findings and coaching templates
    └─ padel/presentation.py: grouped scores and comparison data
    ↓
Video: padel/overlay.py
PDF on request: padel/report.py
Retention: padel/server/cleanup.py
```

### 25.2 The runtime files

| File | Main responsibility |
|---|---|
| [padel/pose.py](../padel/pose.py) | Load the pose detector, decode frames, follow one detected person, reject/clean points, fill short bounded gaps, smooth runs and retain evidence masks. |
| [padel/features.py](../padel/features.py) | Define feature names, normalize racket hand, correct side labels and calculate ten measurements. |
| [padel/swings.py](../padel/swings.py) | Provide body-relative wrist-speed and speed-smoothing helpers; also contains earlier peak-based utilities. |
| [padel/single_stroke.py](../padel/single_stroke.py) | Select a dominant movement episode, choose/refine its anchor and window, and check racket-arm evidence. This is the active single-stroke selector. |
| [padel/contact.py](../padel/contact.py) | Detect colour candidates and fit short ball trajectories for the optional backhand hint. |
| [padel/reference.py](../padel/reference.py) | Fill feature gaps, resample, compute DTW, select a medoid, align curves and build statistical references. Some functions are used during both preparation and runtime. |
| [padel/scoring.py](../padel/scoring.py) | Load references, calculate feature/overall similarity and create source-phase findings. Optional timing helpers exist, but the app does not enable that extra score. |
| [padel/analyze.py](../padel/analyze.py) | Coordinate clip analysis, checks, result construction and readable failures. |
| [padel/advice.py](../padel/advice.py) | Filter relevant findings and provide practical text/drill templates. |
| [padel/presentation.py](../padel/presentation.py) | Construct aspect cards and aligned chart data from the analysis. |
| [padel/overlay.py](../padel/overlay.py) | Draw keypoints/edges/labels and encode the analysed video. |
| [padel/report.py](../padel/report.py) | Build the downloadable PDF from a completed result. |
| [padel/server/app.py](../padel/server/app.py) | Define upload/status/result/download routes, the processing queue and result access. |
| [padel/server/cleanup.py](../padel/server/cleanup.py) | Recognize generated output folders, record access and remove expired eligible results. |
| [padel/server/__main__.py](../padel/server/__main__.py) | Print the local/network address and start Uvicorn. |
| [padel/server/static/index.html](../padel/server/static/index.html) | The HTML/CSS/JavaScript interface and browser chart rendering. |

### 25.3 Professional preparation and evaluation files

| File or group | Responsibility |
|---|---|
| [padel/data.py](../padel/data.py) | Read supplied professional pose, shot and ball annotations; handle the source keypoint-label issue. |
| [padel/tracking.py](../padel/tracking.py) | Associate supplied professional detections across frames using positional continuity. |
| [padel/strokes.py](../padel/strokes.py) | Group shot events, assign professional hitters and estimate source windows/anchors. |
| [padel/court.py](../padel/court.py) | Map image locations through court homographies and support the near-side selection. |
| [scripts/build_strokes_index.py](../scripts/build_strokes_index.py) | Make the initial table of candidate professional stroke windows. |
| [scripts/infer_hitters.py](../scripts/infer_hitters.py) | Infer hitter assignments using the supplied ball and tracked poses. |
| [scripts/handedness.py](../scripts/handedness.py), [scripts/apply_hand_labels.py](../scripts/apply_hand_labels.py), visual-check scripts | Help inspect/record racket hand and review candidate strokes. Human inspection is part of this preparation. |
| [scripts/finalize_index.py](../scripts/finalize_index.py) | Combine the selection/correction information into the final index. |
| [scripts/build_stroke_features.py](../scripts/build_stroke_features.py) | Write per-stroke keypoint and feature files from selected source annotations. |
| [scripts/repose_strokes.py](../scripts/repose_strokes.py) | Run targeted YOLO inference on original-video crops for selected professional strokes. Requires source video pixels. |
| [scripts/refeature.py](../scripts/refeature.py) | Recalculate stored features from prepared pose files when feature processing changes. |
| [scripts/build_reference.py](../scripts/build_reference.py) | Build separate forehand/backhand `.npz` references from prepared strokes. |
| [scripts/eval_holdout.py](../scripts/eval_holdout.py), [scripts/eval_flawed.py](../scripts/eval_flawed.py) | Historical hold-out/reference and synthetic-fault experiments. Their results answer the experiments they implement, not an independent coach-label study. |
| [scripts/eval_own_clips.py](../scripts/eval_own_clips.py) | Analyse own-clip cases and compare feedback against the evaluation setup. Recording intentions still need the interpretation in Section 21. |
| [scripts/bench_pose.py](../scripts/bench_pose.py), [scripts/bench_sizes.py](../scripts/bench_sizes.py) | Development measurements of model stages/sizes, dependent on hardware and settings. |
| [tests/](../tests/) | Repeatable software checks for calculations, selection, presentation, routes, cleanup and regressions. |

`padel/faults.py` supplies constructed feature faults for experiments. It is not a model that detects real faults in every uploaded clip. Older helper functions and evaluation scripts can remain useful without being on the app's active runtime path. Their existence is not evidence that the website simultaneously uses every historical method.

The source annotations and intermediate data paths documented in Section 8 are not all present in this checkout. The scripts show how they were prepared, while the shipped references provide what runtime currently needs. Do not run a partial rebuild and assume it reproduces the same references without the source selection, hand labels, exclusions and preparation settings.

### 25.4 Settings that are easy to confuse

| Setting | Current value or rule | Stage |
|---|---|---|
| Pose checkpoint | `yolo11m-pose.pt` | Person/pose inference |
| Keypoints per person | 17, each with x/y/confidence | Pose representation |
| Point confidence threshold | 0.30 in preparation | Pose cleaning |
| Short bounded pose gap | About 0.10 seconds, converted to frames | Pose preparation |
| Keypoint smoothing | Savitzky–Golay, window 7, order 2 on eligible finite runs | Pose preparation |
| Arm activity | `max(wrist_speed, 1.5 × elbow_speed)` after speed smoothing | Movement selection |
| Comparable separated episodes | Runner-up support at least 75% of best means unclear | Movement selection |
| Window context/cap | About 0.10 s around episode; no more than 0.70 s each side of anchor | Window selection |
| Critical evidence interval | About ±0.15 s around anchor | Quality checks |
| Critical usable/observed points | At least 80% usable and 60% directly observed | Quality checks |
| Whole-window complete usable arm | At least 50% of frames | Quality checks |
| Default feature availability | At least 60% finite before later filling | Quality checks |
| Normalized length / anchor | 60 samples / index 40 | Resampling |
| DTW band | 12 normalized indices | Alignment |
| Reference spread floor | 0.25 × global feature scale | Reference construction |
| Default scored features | 9; excludes stored wrist speed | Scoring |
| Similarity softness | 1.75 | Scoring |
| Temporal emphasis | Weight 2 at indices 30–50; otherwise 1 | Scoring |
| Overall mixture | 50% mean + 50% mean of lowest two | Scoring |
| Advice cutoff | Unrounded feature similarity below 0.90 | Presentation |
| Backhand colour cue | Optional timing refinement; no forehand activation | Contact support |
| Maximum clip duration | 20 seconds | Input/decoded-clip checks |
| Upload retention | Uploaded copy deleted after processing normally | Storage |
| Generated result expiry | 24 hours without use; periodic check every 10 minutes | Storage |

This is a reading aid, not an instruction to tune these values independently until one example looks desirable. Several settings act on different representations and use different units. The source functions explain their precise rounding and boundary behaviour.

## 26 Glossary built around this project

| Term | Meaning here |
|---|---|
| Algorithm | A defined sequence of operations, such as DTW or joint-angle calculation. It need not be a learned model. |
| Annotation | Data attached to source media, such as a joint location, ball location or shot label. An annotation can be manual or machine-assisted and can contain errors. |
| API | A defined way to call software functionality. Ultralytics has a Python API; our server has HTTP endpoints. These are different uses of the same general term. |
| Array | A structured collection of numerical values with dimensions, such as frames × joints × values. |
| ASGI | The Python web-application interface used between the web server and application stack. Uvicorn serves the FastAPI app through it. |
| Backbone | The early/middle neural-network layers that extract image representations for later prediction. |
| Bounding box | A rectangle enclosing a detected person; it helps choose/follow a person but does not describe all joints. |
| Checkpoint / weights | A saved learned model used for inference, here the pose `.pt` file. |
| Codec / container | A codec compresses video; a container packages streams. H.264 and MP4 have these different roles. |
| COCO-17 | The seventeen-point human keypoint convention used by this pose checkpoint. It includes face/body landmarks but no racket or ball point. |
| Confidence | A term requiring context: model point confidence, observation coverage or a statistical interval are different concepts. Our displayed pose confidence is the defined coverage calculation. |
| Crop | A selected image region. Professional preparation uses a fixed region for a stroke, evaluated one frame at a time. |
| Decode / encode | Turn compressed video into images / turn output images into a compressed video. |
| Dependency | Software that our code or another installed package needs. |
| Detector | A component proposing objects/locations in an image, such as people and their pose points. |
| DTW | Dynamic Time Warping: constrained matching between positions in sequences with different local timing. |
| Environment | The interpreter, packages and surrounding execution setup. `.venv` is its project-specific Python part. |
| Epoch | One pass over a training dataset during training. We do not run padel-training epochs for this pretrained pose use. |
| Feature | In our comparison, a geometric measurement such as knee angle. In neural networks, the word can instead mean internal learned image representations. |
| FPS | Frames per second. It converts frame displacement/counts into approximate temporal quantities. |
| Framework | Software providing a structure and tools for building another program, such as PyTorch or FastAPI in their respective roles. |
| Ground truth | An independently established target used for evaluation, with its own reliability/annotation process. An intended-error filename is not automatically technique ground truth. |
| Handedness | Which hand holds the racket. We transform left-handed pose geometry into a common representation. |
| Heatmap | A spatial array assigning scores to possible joint locations. It is a lecture alternative, not our consumed YOLO pose output. |
| Homography | A mapping between image and court-plane coordinates under the planar assumption; it is not a 3D body reconstruction. |
| Inference | Applying a learned model to new input without retraining its parameters. |
| Interpolation | Estimating values between available samples. Pose-level and feature-level interpolation have different limits in this code. |
| IoU | Intersection over Union: overlap area of two boxes divided by their combined area. Used by the uploaded-player follower and crop matching. |
| Joint / keypoint | A named estimated body landmark. Some COCO landmarks, such as the nose, are not joints in the anatomical sense. |
| JSON / CSV | Structured text formats used for results/annotations and tables, respectively. Neither is a video format. |
| Library / package | Reusable software installed/imported into the project. The names are related; a distribution's installation name can differ from its import name. |
| Mask | A parallel array marking which points were observed or interpolated. A mask records evidence status rather than changing pose coordinates by itself. |
| Mean / standard deviation | A central average / measure of spread. The reference stores them separately at every normalized step and feature. |
| Median | The middle value in an ordered set; used in robustness-related calculations, distinct from the mean. |
| Medoid | An actual member of a collection with the smallest total distance to the others; selected as a central sequence before reference averaging. |
| NaN / finite | “Not a Number” represents unavailable numerical values; finite values exclude NaN and infinity. Finite does not necessarily mean directly observed or correct. |
| Neural-network head | The final prediction component producing task-specific outputs from image features. |
| Normalization | Converting values to a common scale or arrangement, such as torso-length units, handedness or a sixty-sample timeline. These are separate operations. |
| NPZ | A compressed archive of NumPy arrays; the final references and per-stroke files use it for numerical data. |
| Observed | Accepted directly estimated point evidence under the preparation rules, not proof that the anatomical location is exact. |
| One-stage pose | Joint person detection and keypoint prediction through the chosen network, rather than separate detector then per-person pose-network calls. |
| PATH | The system's list of directories used to find programs such as FFmpeg. It is different from a single file's path. |
| Pose estimation | Estimating body landmark locations from an image. It does not inherently grade a sports movement. |
| Pretrained | Learned before our application uses the checkpoint. It does not imply trained specifically on our padel videos. |
| Reference | The selected professional statistical comparison data, not a perfect universal pose or a new pose-estimation network. |
| Regression test | A check that changes preserve a previously intended behaviour. Unchanged behaviour is not automatically physically correct behaviour. |
| Resampling | Evaluating an existing sequence at a new set of positions; it does not add new camera observations. |
| Route / endpoint | A web address pattern associated with a function, such as `/result/{job}`. |
| Scale / spread | Global feature scale balances DTW units; local reference spread standardizes a comparison at a particular time. They are not the same array. |
| Similarity | Numerical closeness under our feature/reference/alignment formula, rather than a validated general technique grade. |
| Skeleton | A drawing or structured set of body landmarks and their selected connections; it need not contain 3D bones. |
| Softness | The multiplier controlling how quickly similarity falls with standardized difference, currently 1.75. |
| Tensor | A numerical multi-dimensional array used by frameworks such as PyTorch. Our later NumPy arrays play a related numerical-data role. |
| Tracker | A procedure associating detections over time. The professional positional tracker and uploaded-box follower solve different association tasks. |
| Training | Adjusting learned parameters using training data and an objective. Building our statistical reference is not fine-tuning YOLO. |
| Vector | A set of numerical components, such as x/y displacement, used in geometric operations. |
| Z value | A difference divided by the stored reference spread. Its sign gives direction; its magnitude measures standardized difference. |

## 27 Sources and how to use the older documents

### 27.1 Project implementation is the authority for current behaviour

The code and built references at commit `590c5c0` are the primary evidence for what the application does. This guide reconciles that snapshot with the earlier explanatory notes. It does not assume that a proposed feature in an old plan was eventually implemented.

For narrower implementation records, see:

- [single-stroke-analysis.md](single-stroke-analysis.md): active movement selection, occlusion checks and the reacquisition guard.
- [advice-phase-provenance.md](advice-phase-provenance.md): source-position tracing through DTW.
- [adaptive-advice.md](adaptive-advice.md): variable-count advice and removal of the routine multiple-person notice.
- [scoring-calibration.md](scoring-calibration.md): softness trials and their recorded examples.
- [result-retention.md](result-retention.md): generated-file cleanup rules.
- [advice-sources.md](advice-sources.md): coaching material used to inform templates.
- [testing-set/README.md](../testing-set/README.md) and its [manifest](../testing-set/manifest.json): the four shared original clips and observed results.

Files such as `project-plan.md`, `design.md`, `measurements.md`, `pipeline.md` and `results.md` include valuable planning and experiment history, including earlier counts, hardware timings and settings. Their dates and experimental context matter. A statement there that the app had not yet been tried on real clips, an old three-advice presentation, or an older contact-selection rule should not replace the current workflow explained here.

The professor's supplied lecture transcript and slides informed the conceptual mapping in Section 5. That section connects the lecture's paradigms, prediction targets and architecture vocabulary to the actual checkpoint and application; it does not imply that every architecture described in the lecture is used in this project.

### 27.2 Professional source data

- [PadelTracker100 version 2 on Zenodo](https://zenodo.org/records/17020011): dataset description and supplied annotation release.
- [PadelTracker100 original version on Zenodo](https://zenodo.org/records/14653706): earlier full archive including source video material.
- [Dataset paper, DOI 10.1016/j.dib.2026.112546](https://doi.org/10.1016/j.dib.2026.112546): the researchers' acquisition and annotation methodology.
- Original match links supplied with the dataset: [match video A](https://www.youtube.com/watch?v=Mdq42o4jdg0) and [match video B](https://www.youtube.com/watch?v=tCuZ6i-aVbY). These are source-footage links, not generated skeleton videos.

The release description and files should be consulted together when rebuilding preparation. Different dataset versions need not contain identical media, and the current runtime checkout does not itself contain the full raw-match archive.

### 27.3 Model and software documentation

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) and [YOLO11 model card](https://huggingface.co/Ultralytics/YOLO11/blob/main/README.md): architecture family, size variants and published benchmark context.
- [Ultralytics pose task](https://docs.ultralytics.com/tasks/pose/): pose results and keypoint representation. Newer examples on that page can use newer model generations; our checkpoint remains YOLO11m-pose.
- [Python virtual environments](https://docs.python.org/3.12/library/venv.html): what `venv` creates.
- [PyTorch saving/loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html): learned parameters and model-file concepts.
- [NumPy documentation](https://numpy.org/doc/), [SciPy documentation](https://docs.scipy.org/doc/scipy/) and [OpenCV documentation](https://docs.opencv.org/): the numerical and image-processing libraries.
- [FastAPI documentation](https://fastapi.tiangolo.com/) and [Uvicorn documentation](https://www.uvicorn.org/): web application and server roles.
- [ReportLab documentation](https://docs.reportlab.com/) and [FFmpeg documentation](https://ffmpeg.org/documentation.html): document and video output.
- [pytest documentation](https://docs.pytest.org/) and [HTTPX documentation](https://www.python-httpx.org/): test execution and HTTP-related testing tools.

These links explain the general tools. Our file map, equations and checked examples explain which portions of those tools this project actually uses.
