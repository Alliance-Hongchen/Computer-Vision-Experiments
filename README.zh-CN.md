# Computer-Vision-Experiments

[English](README.md)

这里收录了四个计算机视觉小实验，涵盖文档扫描、人脸匹配、场景分类和手写数字识别。

## 使用 OpenCV 扫描文档

| 实拍输入 | 扫描输出 |
| --- | --- |
| <img src="assets/document_input.png" width="340" alt="斜拍的 A4 印刷规格表"> | <img src="assets/document_scanned.png" width="240" alt="将同一张规格表校正为 A4 竖版后的结果"> |

输入图取自 [SmartDoc 2015 Challenge 1 示例数据集](https://zenodo.org/records/1230218) 的 `background00/datasheet001.avi` 第 1 帧。拍摄数据署名为 Burie 等人，见论文 [ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)](https://doi.org/10.1109/ICDAR.2015.7333943)。原始画面裁去部分周围背景后保存为 PNG。扫描脚本将纸张四角投影到 A4 竖版矩形。两张图片均采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。

### 快速开始

请使用 Python 3 从仓库根目录运行以下命令。建议使用虚拟环境。

```sh
python -m pip install -r requirements-scan.txt
python document_scanning/scan_document.py -i assets/document_input.png -o outputs/document_scanned.png --paper a4
```

用 `-i` 指定输入，用 `-o` 保存结果。仅用这两个选项即可运行四点透视变换，输出宽高由脚本估算。省略 `-o` 可在交互式窗口中查看各步骤。

本示例的纸张为 A4，`--paper a4` 仅用于指定目标宽高比。美式 Letter 纸张可用 `--paper letter`。指定纸型后默认竖向，横向可用 `--orientation landscape`。

请使用平整且四角均可见的纸张。估算尺寸可能与实际纸张比例不同。

## 实验索引

请从仓库根目录运行脚本。数据和照片的相对路径以当前工作目录为基准。

| 实验 | 脚本 | 输入与依赖 |
| --- | --- | --- |
| 使用 OpenCV 扫描文档 | [scan_document.py](document_scanning/scan_document.py) | 输入一张四个角都可见的文档照片。快速开始使用仓库附带的实拍图。 |
| 人脸匹配 | [match_faces.py](face_matching/match_faces.py) | 安装 `face_recognition`、`opencv-python` 和 `numpy`。在 `known_faces/` 中放入至少一张单人参考照片，在 `unknown_faces/` 中放入待匹配照片。脚本以去掉扩展名后的参考照片文件名作为标签。 |
| 使用 ResNet-18 进行场景分类 | [fine_tune_resnet18.py](scene_classification/fine_tune_resnet18.py) | 安装 `torch`、`torchvision`、`numpy`、`scikit-learn` 和 `matplotlib`。自行准备 15-Scene 数据集，按 `15-Scene/<类别>/<图片>` 组织。脚本使用 ResNet-18 预训练权重，验证子集也使用训练时的随机增强。 |
| MNIST 手写数字分类 | [compare_models.py](mnist_classification/compare_models.py) | 安装 `torch` 和 `torchvision`。脚本会将 MNIST 下载到 `data/`，并比较多层感知机（MLP）和卷积神经网络（CNN）。 |

私人照片、原始数据集和模型权重请留在本地。
