import sys
sys.path.append('core')

import argparse
import glob
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from core.ds_stereo import DSStereo
from core.utils.utils import InputPadder
from core.utils.frame_utils import writePFM
from PIL import Image
from matplotlib import pyplot as plt
import os
import skimage.io
import cv2
import time

print(torch.cuda.is_available())
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

def demo(args):
    model = torch.nn.DataParallel(DSStereo(args))
    model.load_state_dict(torch.load(args.restore_ckpt))

    model = model.module
    model.to(DEVICE)
    model.eval()

    output_directory = Path(args.output_directory)
    output_directory.mkdir(exist_ok=True)

    with torch.no_grad():
        left_images = sorted(glob.glob(args.left_imgs, recursive=True))
        right_images = sorted(glob.glob(args.right_imgs, recursive=True))
        print(f"Found {len(left_images)} images. Saving files to {output_directory}/")

        for (imfile1, imfile2) in tqdm(list(zip(left_images, right_images))):
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)
            padder = InputPadder(image1.shape, divis_by=32)
            image1, image2 = padder.pad(image1, image2)
            start = time.time()
            disp = model(image1, image2, iters=args.valid_iters, test_mode=True)
            end = time.time()
            onetime = end - start
            disp = padder.unpad(disp)
            file = os.path.join(output_directory, imfile1.split('/')[-2])
            file_path = Path(file)
            file_path.mkdir(exist_ok=True)
            
            disp_file_stem = os.path.join(file, 'disp0DS-Stereo.pfm')
            time_file_stem = os.path.join(file, 'timeDS-Stereo.txt')
            
            disp = disp.cpu().numpy().squeeze()
            #plt.imsave(file_stem, disp, cmap='jet')
            #plt.imsave(file_stem, disp, cmap='magma')
                
            if args.save_type == 'pfm':
                writePFM(disp_file_stem, disp)
                f = open(time_file_stem, 'a')
                f.write("%.2f" % onetime)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore_ckpt', help="restore checkpoint", default="./pretrained_models/middlebury.pth")
    parser.add_argument('--save_type', default='pfm', choices=['png', 'npy', 'pfm'], help='save output as ...')
    parser.add_argument('--precision_dtype', default='float16', choices=['float16', 'bfloat16', 'float32'], help='Choose precision type: float16 or bfloat16 or float32')
    
    #middlebury
    parser.add_argument('--left_imgs', help="path to all first (left) frames", default="/data/middlebury/MiddEval3/testF/*/im0.png")
    parser.add_argument('--right_imgs', help="path to all second (right) frames", default="/data/middlebury/MiddEval3/testF/*/im1.png")
    parser.add_argument('--output_directory', help="directory to save output", default="./output/testF")
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--valid_iters', type=int, default=12, help='number of flow-field updates during forward pass')

    # Architecture choices
    parser.add_argument('--corr_levels', type=int, default=2, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3, help="hidden state and context dimensions")
    parser.add_argument('--max_disp', type=int, default=864, help="max disp of geometry encoding volume")
    
    args = parser.parse_args()

    demo(args)
