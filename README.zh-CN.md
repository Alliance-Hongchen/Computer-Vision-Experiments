# Computer-Vision-Experiments

[English](README.md)

这里收录了四个计算机视觉小实验，涵盖文档扫描、人脸匹配、场景分类和手写数字识别。

## 使用 OpenCV 扫描文档

| 实拍输入 | 扫描输出 |
| --- | --- |
| <img src="assets/document_input.png" width="240" alt="木桌上斜拍的手写纸张"> | <img src="assets/document_scanned.png" width="360" alt="对同一张手写纸张进行透视校正后的结果"> |

[照片原图](https://commons.wikimedia.org/wiki/File:Photograph_of_a_sheet_of_paper_from_an_oblique_angle_for_the_demonstration_of_image_processing_techniques.jpg) 由 Alan McCleary 拍摄，来自 Wikimedia Commons。输入图缩小后转存为 PNG，扫描结果由脚本裁切并校正透视。两张图片均采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可。

### 快速开始

请使用 Python 3 从仓库根目录运行以下命令。建议使用虚拟环境。

```sh
python -m pip install -r requirements-scan.txt
python document_scanning/scan_document.py -i assets/document_input.png -o outputs/document_scanned.png
```

脚本会在需要时创建输出目录，保存校正图，全程无需打开窗口。省略 `-o` 可在交互式窗口中查看边缘、纸张轮廓和校正结果。

## 实验索引

请从仓库根目录运行脚本。数据和照片的相对路径以当前工作目录为基准。

| 实验 | 脚本 | 输入与依赖 |
| --- | --- | --- |
| 使用 OpenCV 扫描文档 | [scan_document.py](document_scanning/scan_document.py) | 输入一张四个角都可见的文档照片。快速开始使用仓库附带的实拍图。 |
| 人脸匹配 | [match_faces.py](face_matching/match_faces.py) | 安装 `face_recognition`、`opencv-python` 和 `numpy`。在 `known_faces/` 中放入至少一张单人参考照片，在 `unknown_faces/` 中放入待匹配照片。脚本以去掉扩展名后的参考照片文件名作为标签。 |
| 使用 ResNet-18 进行场景分类 | [fine_tune_resnet18.py](scene_classification/fine_tune_resnet18.py) | 安装 `torch`、`torchvision`、`numpy`、`scikit-learn` 和 `matplotlib`。自行准备 15-Scene 数据集，按 `15-Scene/<类别>/<图片>` 组织。脚本使用 ResNet-18 预训练权重，验证子集也使用训练时的随机增强。 |
| MNIST 手写数字分类 | [compare_models.py](mnist_classification/compare_models.py) | 安装 `torch` 和 `torchvision`。脚本会将 MNIST 下载到 `data/`，并比较多层感知机（MLP）和卷积神经网络（CNN）。 |

私人照片、原始数据集和模型权重请留在本地。
