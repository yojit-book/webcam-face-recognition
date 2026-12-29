# Webcam face recognition

**Python · OpenCV · Local webcam**

Can a model trained on a few examples still recognise the same face when the lighting changes? I built this project to understand the difference between finding a face in a frame and matching it to a known example.

This small, self-contained demo recreates my project's main steps. It keeps samples and the trained model in memory. It includes no face images, names or trained weights.

## Try it on your own webcam

Use Python 3.10–3.12 on a desktop with a webcam. From the repository folder, create a fresh environment. The OpenCV packages share the same module name, so install only the version in the requirements file.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python webcam.py
```

| Key | Action |
| --- | --- |
| **1** | Collect one example for label 1. Take at least five, changing your angle slightly. |
| **2–5** | Optional additional labels. Use only with permission from each participant. |
| **T** | Train on the examples collected so far and start matching. |
| **R** | Clear the current session and start again. |
| **Q** or **Esc** | Close the window and release the webcam. |

The demo skips frames with zero or multiple detected faces. Adding a sample pauses matching until you press **T** again. If your webcam is on a different device index, try `python webcam.py --camera 1`.

## What the score means

![A simplified local binary pattern. Compare a pixel with eight neighbours and read the resulting bits clockwise.](pattern.svg)

The diagram illustrates the idea with a small grid. OpenCV handles the actual sampling and bit order.

1. A Haar cascade locates a face. The program crops it, converts it to a standard size and equalises the grayscale histogram.
2. Local Binary Patterns Histograms (LBPH) describe the texture in different parts of the crop.
3. The nearest label appears with its distance. A smaller distance means a closer match. Above the cutoff the program shows **Unknown**.

Try keeping the same pose and moving a desk lamp. Watch how the distance changes. The default cutoff of 60 is an experiment setting. The distance is neither a probability nor a validated security measure. Adjust it with `--cutoff`.

Use the demo for learning only. A photograph can fool a webcam recogniser, and an unfamiliar person may match an enrolled label. Do not use it for access control or attendance.

## Test without a camera

```bash
python -m unittest -v
```

[The tests](test_webcam.py) use generated textures to check preprocessing, matching, rejection and retraining. They do not measure recognition accuracy on people.

[Read the implementation](webcam.py) · [My ESP32 project](https://github.com/yojit-book/esp32-wifi-csi) · [Profile](https://github.com/yojit-book)
