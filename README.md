# W-EICMFusion
Created by Xiaocong Wu, Chongqing Key Laboratory of Green Design and Manufacturing of Intelligent Equipment, Chongqing University of Technology and Business, Chongqing, China. 
Contact: 2023311001@ctbu.edu.cn.
## Run
### Weight Preparation
To prepare the model weights, you can download them from the official website:[BaiduYun](https://pan.baidu.com/s/1EYoejxEwtCYJt8XyaVyz-Q) extraction code:9ryn 
### Environment
To set up the Python environment for this project, you can use the following command:

```bash
pip install -r requirements.txt
```
### Weight and Data Correspondence
To ensure proper detection, it's crucial to use the appropriate model weights that correspond to your data. 
### Train
You can use the following command to run when direct training is required:
```bash
python main.py --train
```
### Evolve
You can use the following command to run when direct evolving is required:
```bash
python main.py --evlove
```
When the program executes the evolution command, it will take a considerable amount of time, which requires your patience.

### Test
You can use the following command to run when direct testing is required:
```bash
python main.py --test
```
### Dataset
traindata:
        --ir
        --vi
testdata:
        --ir
        --vi
        --labels.txt
Labels contain the filenames in the test set.

## Citation
If you use this code in your research, please cite the following paper:

```bash
@article{WU2026112531,
title = {W-EICMFusion: A fusion network for infrared and visible images utilising WOA hyperparameter optimisation},
journal = {Pattern Recognition},
volume = {172},
pages = {112531},
year = {2026},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2025.112531},
url = {https://www.sciencedirect.com/science/article/pii/S003132032501194X},
author = {Xiaocong Wu and Xin Feng and Xuanlong Lu and Yi Yuan and Meina Huang and Yu Shen and Jiacheng Li},
keywords = {Infrared and visible image fusion, Whale optimisation algorithm, Hyperparameter adaptive optimisation, CMamba network, Edge extraction invertible neural networks},
abstract = {Currently, most innovations in image fusion methods focus on designing network architectures for source image feature extraction and formulating loss functions for fusion networks, while often neglecting the necessary adjustments and optimisations of hyperparameters within these loss functions. However, the selection of hyperparameters for the loss function of the fusion network is crucial because it determines the iterative direction of the network and significantly influences the final results. This study proposes an image fusion network with hyperparameter adaptive optimisation adjustment, termed whale optimisation algorithm-edge invertible CMamba fusion (W-EICMFusion). First, we introduce a CMamba module that effectively extracts common information features within the local and broad receptive fields. We designed an edge-extraction invertible neural network (EE-INN) module that captures edge detail information from two modalities, and a fusion layer known as a residual dense efficient channel attention network (RDENet) to enhance the extraction of complementary information. Unlike other fusion networks that depend on manual parameter tuning, this study employs the whale optimisation algorithm (WOA) to determine the optimal hyperparameters adaptively. Our experiments compared our designed fusion network with 11 recently developed advanced methods related to it. The proposed method demonstrates the best overall performance and achieves the highest comprehensive score in comparative experiments conducted on the MSRS, LLVIP, Road-Scene, and M3FD datasets. Furthermore, it attained the highest detection accuracy in subsequent tasks, such as object detection. In the final design of the optimisation algorithm generalisation experiments, the proposed approach to hyperparameter adaptive optimisation produced superior classification outcomes. The code can be found at https://github.com/ljcuestc/W-EICMFusion.git.}
}
```