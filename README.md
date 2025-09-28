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
Pretrained models can be downloaded from: [Google Drive](https://drive.google.com/drive/folders/1w2hcD8DSnBldDKBz_1SuT4cAJfAGc6Qj?usp=drive_link).

Then download the pretrained weights and locate under the `./pretrained_models` directory.
```
|----/pretrained_models
     |----sceneflow.pth
     |----middlebury.pth
     |----kitti.pth
```

## Environment
```
NVIDIA RTX 3090
Python 3.8
```

### Create a virtual environment and activate it.
```
conda create -n dsstereo python=3.8
conda activate dsstereo
```

### Dependencies
```
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install tqdm
pip install scipy
pip install opencv-python
pip install scikit-image
pip install tensorboard
pip install matplotlib 
pip install timm==0.5.4
pip install fvcore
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
You should replace the default path with your own.

Before Training and Evaluation, you need to select the number of GPUs to be used. This selection is made in the second line of the two Python scripts,
`train_stereo.py` and `evaluate_stereo.py`, which reads `os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1, 2, 3'`. It is particularly important to note that during training, 
the GPU indices and quantities specified in `train_stereo.py` and `evaluate_stereo.py` must be consistent. During evaluation, only one GPU can be selected in `evaluate_stereo.py`.

## Training
To train on Scene Flow, run
```
python train_stereo.py --logdir ./checkpoints/sceneflow
```

To finetune on KITTI, run
```
python train_stereo.py --logdir ./checkpoints/vkitti2 --restore_ckpt ./pretrained_models/sceneflow.pth --train_datasets vkitti2 --num_steps 60000
python train_stereo.py --logdir ./checkpoints/kitti --restore_ckpt ./checkpoints/vkitti2.pth --train_datasets kitti --num_steps 60000
```

To finetune on Middlebury, run
```
python train_stereo.py --logdir ./checkpoints/middlebury_train --restore_ckpt ./pretrained_models/sceneflow.pth --train_datasets middlebury_train --image_size 384 512 --num_steps 200000
python train_stereo.py --logdir ./checkpoints/middlebury_finetune --restore_ckpt  ./checkpoints/middlebury_train/middlebury_train.pth --train_datasets middlebury_finetune --image_size 384 768 --num_steps 100000
```

## Evaluation
To evaluate DS-Stereo on SceneFlow, run
```
python evaluate_stereo.py --restore_ckpt ./pretrained_models/sceneflow.pth --dataset sceneflow
```


To evaluate DS-Stereo on KITTI2012, run
```
python save_disp_kitti12.py --restore_ckpt ./pretrained_models/kitti.pth
```
Then submit the output results to the [KITTI2012 dataset leaderboard](https://www.cvlibs.net/datasets/kitti/user_login.php) for evaluation.


To evaluate DS-Stereo on KITTI2015, run
```
python save_disp_kitti15.py  --restore_ckpt ./pretrained_models/kitti.pth
```
Then submit the output results to the [KITTI2015 dataset leaderboard](https://www.cvlibs.net/datasets/kitti/user_login.php) for evaluation.


To evaluate DS-Stereo on Middlebury, run
```
python save_disp_middlebury.py --restore_ckpt ./pretrained_models/middlebury.pth --max_disp 864
```
Then submit the output results to the [MIDDLEBURY dataset leaderboard](https://vision.middlebury.edu/stereo/eval3/) for evaluation.
