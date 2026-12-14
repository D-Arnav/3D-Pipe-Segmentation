# 3D Pipe Segmentation

Fit 3D cylinders to pipes in a scanned scene by combining a 2D segmentation mask with camera geometry and point-cloud fitting.

![Input point cloud showing an industrial pump and pipes](captures/ScreenCapture_2026-03-31-17-02-10.png)

*Input: a rendered view of the public Pump point cloud included in this repository. No API key is needed to inspect this sample.*

## How it works

1. Render the point cloud from a calibrated virtual camera.
2. Use Roboflow to segment the pipe in the rendered image.
3. Project the 3D points into that image and keep the points inside the mask.
4. Fit a cylinder to the selected points and overlay it on the original cloud for inspection.

The fit depends on the quality of the mask and on how much of the pipe is visible in the scan.

## Run locally

The repository includes a PLY conversion of the [Pump E57 sample](http://www.libe57.org/data.html). The recorded environment uses Python 3.9.25 and the dependencies in `requirements.txt`.

```bash
pip install -r requirements.txt
python main.py
```

Before running, configure a Roboflow API key in the local configuration in `main.py`. Do not commit your key. A key is required for the segmentation step, not for browsing the included captures.
