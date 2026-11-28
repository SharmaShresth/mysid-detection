\# Mysid Detection in Underwater Images



A classical computer-vision pipeline that detects and counts \*\*mysids\*\* (small shrimp-like crustaceans) in a grayscale underwater image. The image is corrected, enhanced, split into tiles, and processed with adaptive thresholding and ridge filtering. Each detection is then filtered by shape and size and exported with its location to a CSV file.



A second notebook explores a \*\*deep-learning (U-Net++) + human-in-the-loop\*\* approach for future accuracy improvements.



> Minor project, KIIT.



\---



\## Result



On the sample image (`S168\_15FPS\_-08022023000955-0.tiff`), the pipeline detected \*\*154 mysids\*\* across 61 of 72 tiles (mean 2.1 per tile, max 8 per tile). The count falls inside the expected range of 130–160.



| Full annotated result | Per-tile count heatmap |

|---|---|

| !\[Final annotated](output21/7\_final/full\_annotated.png) | !\[Heatmap](output21/7\_final/count\_heatmap.png) |



\---



\## Pipeline



| Step | What it does | Example output |

|---|---|---|

| 1. Load raw image | Reads the grayscale image and audits brightness at the corners and centre | `01\_raw.png`, `01\_original.png` |

| 2. Vignette correction | Estimates the lighting falloff with a large Gaussian blur and divides it out | `output21/2\_vignette\_corrected/` |

| 3. CLAHE | Contrast-limited adaptive histogram equalisation (clip = 3.0, grid 8×8) | `02\_clahe.png`, `output21/3\_clahe/` |

| 4. Background subtraction | Morphological opening (61 px elliptical kernel) removes the background; the result is normalised | `output21/4\_background\_subtracted/` |

| 5. Tiling | Splits the image into 256×256 px tiles (8 rows × 9 columns = 72 tiles) | `output21/5\_tiles/` |

| 6. Detection | Adaptive threshold, with an optional Meijering ridge filter, on each tile | `03\_meijering\_response.png`, `04\_binary\_morphology.png` |

| 7. Filtering | Keeps blobs with aspect ratio 2.5–12 and area 25–3000 px². A watershed step splits touching mysids | `06\_axis\_filter\_scatter.png`, `09\_bg\_accepted\_rejected.png` |

| 8. Annotation | Draws a bounding box and centroid on each tile and on the full image | `output21/6\_annotated\_tiles/`, `12\_final\_annotated.png` |

| 9. Export | Writes the CSV of all detections, a count heatmap, and a pipeline comparison | `output21/mysid\_detections.csv` |



\### Detection modes



Set `MODE` in the configuration cell of `mysid21.ipynb`:



| Mode | Description |

|---|---|

| `classical` | Adaptive threshold only (fast) |

| `meijering` | Ridge filter only (good for thin, curved bodies) |

| `ensemble` | Classical + Meijering, merged with NMS (IoU threshold 0.3). This is the default |

| `dl` | U-Net++ segmentation (needs a trained checkpoint, not included) |



\### Key parameters



```python

TILE\_SIZE        = 256

CLAHE\_CLIP       = 3.0

BG\_KERNEL\_SIZE   = 61

ADAPTIVE\_BLOCK   = 13

ADAPTIVE\_C       = -4

MIN\_ASPECT, MAX\_ASPECT = 2.5, 12.0

MIN\_AREA\_PX, MAX\_AREA\_PX = 25, 3000

MEIJERING\_THR    = 0.015

NMS\_IOU\_THR      = 0.3

```



\---



\## Repository Structure



```

.

├── mysid21.ipynb                 # Main detection pipeline (classical / ensemble)

├── mysid6\_with\_hitl.ipynb        # U-Net++ + human-in-the-loop experiments

├── 01\_original.png               # Pipeline figures (stage-by-stage)

├── 01\_raw.png

├── 02\_clahe.png

├── 02\_histogram\_regions.png

├── 03\_meijering\_response.png

├── 04\_binary\_morphology.png

├── 06\_axis\_filter\_scatter.png

├── 09\_bg\_accepted\_rejected.png

├── 10\_final\_detections.png

├── 10\_meijering\_detections.png

├── 11\_merge\_comparison.png

├── 12\_final\_annotated.png

├── 15\_pipeline\_summary.png

└── output21/

&#x20;   ├── mysid\_detections.csv      # One row per detected mysid

&#x20;   ├── 1\_raw/

&#x20;   ├── 2\_vignette\_corrected/

&#x20;   ├── 3\_clahe/

&#x20;   ├── 4\_background\_subtracted/

&#x20;   ├── 5\_tiles/                  # Raw tiles + mosaic

&#x20;   ├── 6\_annotated\_tiles/        # Tiles with detections drawn

&#x20;   └── 7\_final/                  # Full annotated image, heatmap, comparison

```



\---



\## Output CSV



`output21/mysid\_detections.csv` has one row per detection:



| Column | Meaning |

|---|---|

| `mysid\_id` | Running ID (1…N) |

| `tile\_id`, `tile\_row`, `tile\_col` | Tile the detection belongs to |

| `global\_cy`, `global\_cx` | Centroid in full-image pixel coordinates |

| `local\_cy`, `local\_cx` | Centroid inside the tile |

| `bbox\_y0`, `bbox\_x0`, `bbox\_y1`, `bbox\_x1` | Bounding box in full-image coordinates |

| `area` | Blob area (px²) |

| `aspect` | Elongation (major / minor axis ratio) |

| `ecc` | Eccentricity |

| `source` | Which detector found it (`classical`, `meijering`, `dl`) |



Summary statistics for the sample run: median area ≈ 75 px², median aspect ratio ≈ 2.8.



\---



\## Getting Started



\### 1. Clone



```bash

git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git

cd YOUR-REPO-NAME

```



\### 2. Install dependencies



```bash

pip install numpy pandas matplotlib opencv-python scipy scikit-image pillow jupyter

```



For the deep-learning notebook and `dl` mode, also install:



```bash

pip install torch segmentation-models-pytorch albumentations tqdm

```



\### 3. Run



1\. Open `mysid21.ipynb`.

2\. In the configuration cell, change the hard-coded Windows paths to your own:

&#x20;  ```python

&#x20;  INPUT\_IMAGE\_PATH = r"path/to/your/image.tiff"

&#x20;  OUTPUT\_FOLDER    = r"path/to/output21"

&#x20;  ```

3\. Choose a `MODE` and run all cells. Results are written to `OUTPUT\_FOLDER`.



\---



\## Notebooks



\### `mysid21.ipynb`: main pipeline

The complete, working workflow described above. It produces the CSV, annotated tiles, count heatmap, and the final annotated image.



\### `mysid6\_with\_hitl.ipynb`: deep learning + human-in-the-loop (experimental)

\- Preprocessing: non-local-means denoising, homomorphic filtering, CLAHE, and a bilateral filter

\- Model: U-Net++ with a ResNet-34 encoder (`segmentation-models-pytorch`)

\- Loss: BCE + Focal + Dice

\- Tiled inference with Gaussian-weighted blending, then watershed instance splitting

\- An interactive reviewer where you mark each detection as \*\*Yes / No / Skip\*\*

\- Active-learning fine-tuning on the confirmed and rejected crops



No trained weights are included. Without a checkpoint, the notebook falls back to the classical method.



\---



\## Limitations



\- Thresholds are tuned for this image and lighting. Other footage may need different `ADAPTIVE\_C`, area, and aspect settings.

\- No ground-truth annotations are included, so precision and recall are not reported. The count is checked against an expected range only.

\- Touching or overlapping mysids can be merged or split incorrectly.

\- In the saved run, all 154 detections came from the classical branch.



\## Future Work



\- Hand-label a validation set and report precision, recall, and F1

\- Train the U-Net++ model using the human-verified labels

\- Process video frames and track mysids over time

\- Test-time augmentation and a stronger encoder (e.g. EfficientNet-B4)



\---



\## Tech Stack



Python · OpenCV · scikit-image · SciPy · NumPy · pandas · Matplotlib · PyTorch · segmentation-models-pytorch · Albumentations



\## Author



\*\*Shresth Sharma\*\*: KIIT University

