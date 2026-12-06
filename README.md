# Computer-Vision-Experiments

[简体中文](README.zh-CN.md)

Four small computer vision experiments covering document scanning, face matching, scene classification, and handwritten digit recognition.

## Document Scanning with OpenCV

| Original photograph | Scan output |
| --- | --- |
| <img src="assets/document_input.png" width="240" alt="An oblique photograph of a handwritten sheet on a wooden table"> | <img src="assets/document_scanned.png" width="360" alt="The same handwritten sheet after perspective correction"> |

[Original photograph](https://commons.wikimedia.org/wiki/File:Photograph_of_a_sheet_of_paper_from_an_oblique_angle_for_the_demonstration_of_image_processing_techniques.jpg) by Alan McCleary, via Wikimedia Commons. The input was resized and converted to PNG. The scan was cropped and perspective-corrected by the script. Both images are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

### Quick start

Run from the repository root with Python 3. A virtual environment is recommended.

```sh
python -m pip install -r requirements-scan.txt
python document_scanning/scan_document.py -i assets/document_input.png -o outputs/document_scanned.png
```

The scanner creates the output directory if needed and saves the corrected image without opening windows. Omit `-o` to view the edges, outline, and corrected image in interactive windows.

## Experiments

Run the scripts from the repository root. Relative data and photo paths are resolved from the current working directory.

| Experiment | Script | Inputs and dependencies |
| --- | --- | --- |
| Document Scanning with OpenCV | [scan_document.py](document_scanning/scan_document.py) | A photo of a document with four visible corners. The quick start uses the bundled photograph. |
| Face Matching | [match_faces.py](face_matching/match_faces.py) | Install `face_recognition`, `opencv-python`, and `numpy`. Place at least one reference photo with one face in `known_faces/` and query photos in `unknown_faces/`. Reference filenames without their extensions supply the labels. |
| Scene Classification with ResNet-18 | [fine_tune_resnet18.py](scene_classification/fine_tune_resnet18.py) | Install `torch`, `torchvision`, `numpy`, `scikit-learn`, and `matplotlib`. Supply the 15-Scene dataset as `15-Scene/<class>/<image>`. The script uses pretrained ResNet-18 weights and applies the training augmentations to the validation subset as well. |
| MNIST Digit Classification | [compare_models.py](mnist_classification/compare_models.py) | Install `torch` and `torchvision`. The script downloads MNIST to `data/` and compares an MLP and a CNN. |

Keep private photos, original datasets, and model weights local.
