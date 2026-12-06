# Computer-Vision-Experiments

[简体中文](README.zh-CN.md)

Four small computer vision experiments covering document scanning, face matching, scene classification, and handwritten digit recognition.

## Document Scanning with OpenCV

| Original photograph | Scan output |
| --- | --- |
| <img src="assets/document_input.png" width="340" alt="An oblique camera frame of a printed A4 datasheet"> | <img src="assets/document_scanned.png" width="240" alt="The datasheet after perspective correction to A4 portrait"> |

The input is frame 1 of `background00/datasheet001.avi` from the [SmartDoc 2015 Challenge 1 sample dataset](https://zenodo.org/records/1230218). The footage is credited to Burie et al., [ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)](https://doi.org/10.1109/ICDAR.2015.7333943). The frame was saved as PNG after trimming the surrounding background. The scanner maps the page corners to an A4 portrait rectangle. Both images are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Quick start

Run from the repository root with Python 3. A virtual environment is recommended.

```sh
python -m pip install -r requirements-scan.txt
python document_scanning/scan_document.py -i assets/document_input.png -o outputs/document_scanned.png --paper a4
```

Use `-i` to specify the input and `-o` to save the result. These two options are enough to run the four-point perspective transform with estimated output dimensions. Omit `-o` to view the steps in interactive windows.

For this A4 sample, `--paper a4` only sets the target aspect ratio. Use `--paper letter` for US Letter. With either paper size, the default is portrait and `--orientation landscape` selects landscape.

Use a flat sheet with all four corners visible. Estimated dimensions may differ from the actual paper proportions.

## Experiments

Run the scripts from the repository root. Relative data and photo paths are resolved from the current working directory.

| Experiment | Script | Inputs and dependencies |
| --- | --- | --- |
| Document Scanning with OpenCV | [scan_document.py](document_scanning/scan_document.py) | A photo of a document with four visible corners. The quick start uses the bundled photograph. |
| Face Matching | [match_faces.py](face_matching/match_faces.py) | Install `face_recognition`, `opencv-python`, and `numpy`. Place at least one reference photo with one face in `known_faces/` and query photos in `unknown_faces/`. Reference filenames without their extensions supply the labels. |
| Scene Classification with ResNet-18 | [fine_tune_resnet18.py](scene_classification/fine_tune_resnet18.py) | Install `torch`, `torchvision`, `numpy`, `scikit-learn`, and `matplotlib`. Supply the 15-Scene dataset as `15-Scene/<class>/<image>`. The script uses pretrained ResNet-18 weights and applies the training augmentations to the validation subset as well. |
| MNIST Digit Classification | [compare_models.py](mnist_classification/compare_models.py) | Install `torch` and `torchvision`. The script downloads MNIST to `data/` and compares an MLP and a CNN. |

Keep private photos, original datasets, and model weights local.
