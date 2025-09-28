<p align="center">
  <h1 align="center">DS-Stereo: Deep-Shallow Information Interaction for Stereo Matching
</h1>
  <p align="center">
    Jie Lin, Juan Du, Huake Wang
<p align="center">
  <img src="DS-Stereo/DS-Stereo.png" alt="DS-Stereo" width="800">
</p>

# How to use
## Download Pretrained Weights
Pretrained models can be downloaded from:[Google Drive](https://drive.google.com/drive/folders/1w2hcD8DSnBldDKBz_1SuT4cAJfAGc6Qj?usp=drive_link).

Then download the pretrained weights and locate under the `./pretrained_models` directory.
```
|----/pretrained_models
     |----sceneflow.pth
     |----middlebury.pth
     |----kitti.pth
```

## Data Preparation
You will need to download the required datasets
* [SceneFlow](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html)
* [KITTI](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)
* [ETH3D](https://www.eth3d.net/datasets)
* [Middlebury](https://vision.middlebury.edu/stereo/submit3/)
* [TartanAir](https://github.com/castacks/tartanair_tools)
* [CREStereo Dataset](https://github.com/megvii-research/CREStereo)
* [FallingThings](https://research.nvidia.com/publication/2018-06_falling-things-synthetic-dataset-3d-object-detection-and-pose-estimation)
* [InStereo2K](https://github.com/YuhuaXu/StereoDataset)
* [Sintel Stereo](http://sintel.is.tue.mpg.de/stereo)
* [HR-VS](https://drive.google.com/file/d/1SgEIrH_IQTKJOToUwR1rx4-237sThUqX/view)
  
By default `core/stereo_datasets.py` will search for the datasets in these locations:
```
|----/data
     |----sceneflow
          |----frames_finalpass
               |----TRAIN
                    |----A
                    |----...
                    |----15mm_focallength
                    |---- ...
                    |----funnyworld_augmented0_x2
                    |----...
               |----TEST
          |----disparity
     |----vkitti2
          |----vkitti_2.0.3_depth
          |----vkitti_2.0.3_rgb
     |----kitti
          |----2012
               |----training
               |----testing
          |----2015
               |----training
               |----testing
     |----tartanair
     |----fallingthings
     |----carla
     |----crestereo
     |----InStereo2K
     |----middlebury
          |----2005
          |----2006
          |----2014
          |----2021
          |----MiddEval3
```
