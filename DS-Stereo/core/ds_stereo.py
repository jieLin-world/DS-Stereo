import torch
import torch.nn as nn
import torch.nn.functional as F
from core.update import SelectiveInceptionUpdateBlock
from core.extractor import Feature, MultiBasicEncoder
from core.geometry import Combined_Geo_Encoding_Volume
from core.submodule import *
import time

autocast = torch.cuda.amp.autocast

class hourglass_hca(nn.Module):
    def __init__(self, in_channels):
        super(hourglass_hca, self).__init__()

        self.conv1_down04 = nn.Sequential(BasicConv(in_channels, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))
        self.conv1_down08 = nn.Sequential(BasicConv(in_channels, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))
        self.conv1_down16 = nn.Sequential(BasicConv(in_channels, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))
        self.conv2_down04 = nn.Sequential(BasicConv(in_channels*2, in_channels*4, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))                             
        self.conv2_down08 = nn.Sequential(BasicConv(in_channels*2, in_channels*4, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1))                             
        self.conv3_down04 = nn.Sequential(BasicConv(in_channels*4, in_channels*8, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=2, dilation=1),
                                   BasicConv(in_channels*8, in_channels*8, is_3d=True, relu=True, kernel_size=3,
                                             padding=1, stride=1, dilation=1)) 

        self.conv3_up04 = BasicConv(in_channels*8, in_channels*4, deconv=True, is_3d=True,
                                  relu=True, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        self.conv2_up04 = BasicConv(in_channels*4, in_channels*2, deconv=True, is_3d=True,
                                  relu=True, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        self.conv2_up08 = BasicConv(in_channels*4, in_channels*2, deconv=True, is_3d=True,
                                  relu=True, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        self.conv1_up04 = BasicConv(in_channels*2, in_channels, deconv=True, is_3d=True,
                                  relu=False, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        self.conv1_up08 = BasicConv(in_channels*2, in_channels, deconv=True, is_3d=True,
                                  relu=False, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        self.conv1_up16 = BasicConv(in_channels*2, in_channels, deconv=True, is_3d=True,
                                  relu=False, kernel_size=(4, 4, 4), padding=(1, 1, 1), stride=(2, 2, 2))
        
        self.agg_004 = nn.Sequential(BasicConv(in_channels*8, in_channels*4, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_104 = nn.Sequential(BasicConv(in_channels*4, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_204 = nn.Sequential(BasicConv(in_channels*2, in_channels*1, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*1, in_channels*1, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_108 = nn.Sequential(BasicConv(in_channels*4, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_208 = nn.Sequential(BasicConv(in_channels*2, in_channels*1, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*1, in_channels*1, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_216 = nn.Sequential(BasicConv(in_channels*2, in_channels*1, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*1, in_channels*1, is_3d=True, kernel_size=3, padding=1, stride=1),)
        
        
        self.agg_a04 = nn.Sequential(BasicConv(in_channels*15, in_channels*8, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*8, in_channels*8, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_b04 = nn.Sequential(BasicConv(in_channels*7, in_channels*4, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_b08 = nn.Sequential(BasicConv(in_channels*7, in_channels*4, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*4, in_channels*4, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_c04 = nn.Sequential(BasicConv(in_channels*3, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_c08 = nn.Sequential(BasicConv(in_channels*3, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),)
        self.agg_c16 = nn.Sequential(BasicConv(in_channels*3, in_channels*2, is_3d=True, kernel_size=1, padding=0, stride=1),
                                   BasicConv(in_channels*2, in_channels*2, is_3d=True, kernel_size=3, padding=1, stride=1),)

        self.feature_att_32_32 = FeatureAtt(in_channels, 160) 
        
        self.feature_att_16_16 = FeatureAtt(in_channels, 192)
        self.feature_att_32_16 = FeatureAtt(in_channels*2, 160)
        self.feature_att_up_16_16 = FeatureAtt(in_channels, 192)
        
        self.feature_att_08_08 = FeatureAtt(in_channels, 64)
        self.feature_att_16_08 = FeatureAtt(in_channels*2, 192)
        self.feature_att_32_08 = FeatureAtt(in_channels*4, 160)
        self.feature_att_up_16_08 = FeatureAtt(in_channels*2, 192)
        self.feature_att_up_08_08 = FeatureAtt(in_channels, 64)
        
        self.feature_att_4_04 = FeatureAtt(in_channels, 96)
        self.feature_att_8_04 = FeatureAtt(in_channels*2, 64)
        self.feature_att_16_04 = FeatureAtt(in_channels*4, 192)
        self.feature_att_32_04 = FeatureAtt(in_channels*8, 160)
        self.feature_att_up_16_04 = FeatureAtt(in_channels*4, 192)
        self.feature_att_up_8_04 = FeatureAtt(in_channels*2, 64)
        self.feature_att_up_4_04 = FeatureAtt(in_channels, 96)
        
        self.final_conv1_04 =  BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1)
        self.final_conv2_04 =  BasicConv(8, 8, is_3d=True, relu=False, kernel_size=3, stride=1, padding=1)
        self.final_conv1_08 =  BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1)
        self.final_conv2_08 =  BasicConv(8, 8, is_3d=True, relu=False, kernel_size=3, stride=1, padding=1)
        self.final_conv1_16 =  BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1)
        self.final_conv2_16 =  BasicConv(8, 8, is_3d=True, relu=False, kernel_size=3, stride=1, padding=1)
        self.final_conv1_32 =  BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1)
        self.final_conv2_32 =  BasicConv(8, 8, is_3d=True, relu=False, kernel_size=3, stride=1, padding=1)
        
    def forward(self, x, features):
        conv0_32 = x[3]#[8,6,8,24]
        conv0_32 = self.feature_att_32_32(conv0_32, features[3])
        conv32 = self.final_conv1_32(conv0_32)
        conv0_32 = self.final_conv2_32(conv32) + conv32
        
        conv0_16 = x[2]#[8,12,16,48]
        conv0_16 = self.feature_att_16_16(conv0_16, features[2])
        conv1_16 = self.conv1_down16(conv0_16)#[16,6,8,24]
        conv1_16 = self.agg_c16(torch.cat((conv1_16, conv0_32), dim=1))#[16, 6,,8,,24]<<<=========================
        conv1_16 = self.feature_att_32_16(conv1_16, features[3])
        conv1_up_16 = self.conv1_up16(conv1_16)#[8,12,16,48]
        conv0_16 = self.agg_216(torch.cat((conv0_16, conv1_up_16), dim=1))#[8,12,16,48]
        conv0_16 = self.feature_att_up_16_16(conv0_16, features[2])
        conv16 = self.final_conv1_16(conv0_16)
        conv0_16 = self.final_conv2_16(conv16) + conv16
        
        conv0_08 = x[1]#[8,24,32,96]
        conv0_08 = self.feature_att_08_08(conv0_08, features[1])
        conv1_08 = self.conv1_down08(conv0_08)#[16,12,16,48]
        conv1_08 = self.agg_c08(torch.cat((conv1_08, conv0_16), dim=1))#[16, 12, 16, 48]<<<=========================
        conv1_08 = self.feature_att_16_08(conv1_08, features[2])
        conv2_08 = self.conv2_down08(conv1_08)#[32,6,8,24]
        conv2_08 = self.agg_b08(torch.cat((conv2_08, conv1_16, conv0_32), dim=1))#[32,6,8,24]<<<=========================
        conv2_08 = self.feature_att_32_08(conv2_08, features[3])
        conv2_up_08 = self.conv2_up08(conv2_08)#[16,12,16,48]
        conv1_08 = self.agg_108(torch.cat((conv1_08, conv2_up_08), dim=1))#[16,12,16,48]
        conv1_08 = self.feature_att_up_16_08(conv1_08, features[2])
        conv1_up_08 = self.conv1_up08(conv1_08)#[8,24,32,96]
        conv0_08 = self.agg_208(torch.cat((conv0_08, conv1_up_08), dim=1))#[8,24,32,96]
        conv0_08 = self.feature_att_up_08_08(conv0_08, features[1])
        conv08 = self.final_conv1_08(conv0_08)
        conv0_08 = self.final_conv2_08(conv08) + conv08
        
        conv0_04 = x[0]#[8,48,64,192]
        conv0_04 = self.feature_att_4_04(conv0_04, features[0])#[8,48,64,192]
        conv1_04 = self.conv1_down04(conv0_04)#[16,24,32,96]
        conv1_04 = self.agg_c04(torch.cat((conv1_04, conv0_08), dim=1))#[16,24,32,96]<<<=========================
        conv1_04 = self.feature_att_8_04(conv1_04, features[1])#[16,24,32,96]
        conv2_04 = self.conv2_down04(conv1_04)#[32,12,16,48]
        conv2_04 = self.agg_b04(torch.cat((conv2_04, conv1_08, conv0_16), dim=1))#[32,12,16,48]<<<=========================
        conv2_04 = self.feature_att_16_04(conv2_04, features[2])#[32,12,16,48]
        conv3_04 = self.conv3_down04(conv2_04)#[64,6,8,24]
        conv3_04 = self.agg_a04(torch.cat((conv3_04, conv2_08, conv1_16, conv0_32), dim=1))#[64,6,8,24]<<<=========================
        conv3_04 = self.feature_att_32_04(conv3_04, features[3])#[64,6,8,24]
        conv3_up_04 = self.conv3_up04(conv3_04)#[32,12,16,48]
        conv2_04 = self.agg_004(torch.cat((conv2_04, conv3_up_04), dim=1))#[32,12,16,48]
        conv2_04 = self.feature_att_up_16_04(conv2_04, features[2])#[32,12,16,48]
        conv2_up_04 = self.conv2_up04(conv2_04)#[16,24,32,96]
        conv1_04 = self.agg_104(torch.cat((conv1_04, conv2_up_04), dim=1))#[16,24,32,96]
        conv1_04 = self.feature_att_up_8_04(conv1_04, features[1])#[16,24,32,96]
        conv1_up_04 = self.conv1_up04(conv1_04)
        conv0_04 = self.agg_204(torch.cat((conv0_04, conv1_up_04), dim=1))
        conv0_04 = self.feature_att_up_4_04(conv0_04, features[0])
        conv04 = self.final_conv1_04(conv0_04)
        conv = self.final_conv2_04(conv04) + conv04
        return conv
    
class Build_Volume(nn.Module):
    def __init__(self, args):
        super(Build_Volume, self).__init__()
        channel = [96, 64, 192, 160]
        self.maxdisp = [args.max_disp//4, args.max_disp//8, args.max_disp//16, args.max_disp//32]
        self.num_groups = 8
        
        output_list = []
        for dim in channel:
            conv = nn.Sequential(
                BasicConv_IN(dim, 96, kernel_size=3, padding=1, stride=1),
                nn.Conv2d(96, 96, kernel_size=1, padding=0, stride=1)
                )
            output_list.append(conv)
        self.channel_96 = nn.ModuleList(output_list)
        
        out_volume1 = []
        for i in range(4):
            conv_out1 = nn.Sequential(
                BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1), 
                BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1), )
            out_volume1.append(conv_out1)
        self.out1 = nn.ModuleList(out_volume1)
        
        out_volume2 = []
        for i in range(4):
            conv_out2 = nn.Sequential(
                BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1), 
                BasicConv(8, 8, is_3d=True, kernel_size=3, stride=1, padding=1), )
            out_volume2.append(conv_out2)
        self.out2 = nn.ModuleList(out_volume2)
    
    def forward(self, features_left, features_right):
        
        match_left = [f(x) for f, x in zip(self.channel_96, features_left)]
        match_right = [f(x) for f, x in zip(self.channel_96, features_right)]
        
        volume = []
        for i in range(4):
            gwc = build_gwc_volume(match_left[i], match_right[i], self.maxdisp[i], self.num_groups)
            volume.append(gwc)
            
        out_volume = [conv2(conv1(x))+conv1(x) for conv1,conv2, x in zip(self.out1, self.out2, volume)]
        
        return out_volume, match_left[0], match_right[0]
    
class DSStereo(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args 
        self.feature = Feature()
        self.stem_2 = nn.Sequential(
            BasicConv_IN(3, 32, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU()
            )
        self.stem_4 = nn.Sequential(
            BasicConv_IN(32, 48, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(48, 48, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(48), nn.ReLU()
            )
        self.volume = Build_Volume(args)
        self.cost_agg = hourglass_hca(8)
        self.classifier = nn.Conv3d(8, 1, 3, 1, 1, bias=False)
        context_dims = args.hidden_dims
        self.cnet = MultiBasicEncoder(output_dim=[args.hidden_dims, context_dims], norm_fn="batch", downsample=args.n_downsample)
        self.init_conv = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.sam = SpatialAttentionExtractor()
        self.cam = ChannelAttentionEnhancement(128)
        self.update_block = SelectiveInceptionUpdateBlock(self.args, self.args.hidden_dims[0], volume_dim=8)
        
        self.spx_4 = nn.Sequential(
            BasicConv_IN(96, 24, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(24, 24, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(24), nn.ReLU()
            )
        self.spx_2 = Conv2x_IN(24, 32, True)
        self.spx = nn.Sequential(nn.ConvTranspose2d(2*32, 9, kernel_size=4, stride=2, padding=1),)
        
        self.spx_2_gru = Conv2x(32, 32, True)
        self.spx_gru = nn.Sequential(nn.ConvTranspose2d(2*32, 9, kernel_size=4, stride=2, padding=1),)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def upsample_disp(self, disp, mask_feat_4, stem_2x):

        with autocast(enabled=self.args.mixed_precision, dtype=getattr(torch, self.args.precision_dtype, torch.float16)):
            xspx = self.spx_2_gru(mask_feat_4, stem_2x)
            spx_pred = self.spx_gru(xspx)
            spx_pred = F.softmax(spx_pred, 1)
            up_disp = context_upsample(disp*4., spx_pred).unsqueeze(1)

        return up_disp


    def forward(self, image1, image2, iters=12, flow_init=None, test_mode=False):
        """ Estimate disparity between pair of frames """

        image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
        image2 = (2 * (image2 / 255.0) - 1.0).contiguous()
        with autocast(enabled=self.args.mixed_precision, dtype=getattr(torch, self.args.precision_dtype, torch.float16)):
            features_left = self.feature(image1) #[[B, 48, H/4, W/4], [B, 64, H/8, W/8], [B, 192, H/16, W/16], [B, 160, H/32, W/32]]
            features_right = self.feature(image2)
                          
            stem_2x = self.stem_2(image1)#[B, 32, H/4, W/4]
            stem_4x = self.stem_4(stem_2x)#[B, 48, H/4, W/4]
            stem_2y = self.stem_2(image2)
            stem_4y = self.stem_4(stem_2y)
            features_left[0] = torch.cat((features_left[0], stem_4x), 1)#[B, 96, H/4, W/4]
            features_right[0] = torch.cat((features_right[0], stem_4y), 1)

            volume, match_left, match_right = self.volume(features_left, features_right)
            geo_encoding_volume = self.cost_agg(volume, features_left)#[B, 8, 48, H/4, W/4]

            # Init disp from geometry encoding volume
            prob = F.softmax(self.classifier(geo_encoding_volume).squeeze(1), dim=1)#[B, 48, H/4, W/4]
            init_disp = disparity_regression(prob, self.args.max_disp//4)#[B, 1, H/4, W/4]
            
            del prob, volume

            cnet_list = self.cnet(image1, num_layers=self.args.n_gru_layers)
            net_list = [torch.tanh(x[0]) for x in cnet_list]
            inp_list = [torch.relu(x[1]) for x in cnet_list]
            inp_list = [self.cam(x) * x for x in inp_list]
            att = [self.sam(x) for x in inp_list]

        geo_block = Combined_Geo_Encoding_Volume
        geo_fn = geo_block(match_left.float(), match_right.float(), geo_encoding_volume.float(), radius=self.args.corr_radius, num_levels=self.args.corr_levels)
        b, c, h, w = match_left.shape
        coords = torch.arange(w).float().to(match_left.device).reshape(1,1,w,1).repeat(b, h, 1, 1)#[B, H/4, W/4, 1]
        disp = init_disp
        disp_preds = []

        # SIIUs iterations to update disparity
        for itr in range(iters):
            disp = disp.detach()
            geo_feat = geo_fn(disp, coords)#[B, 162, H/4, W/4]
            with autocast(enabled=self.args.mixed_precision, dtype=getattr(torch, self.args.precision_dtype, torch.float16)):
                net_list, mask_feat_4, delta_disp = self.update_block(net_list, inp_list, geo_feat, disp, att)
            disp = disp + delta_disp
            if test_mode and itr < iters-1:
                continue

            # upsample predictions
            disp_up = self.upsample_disp(disp, mask_feat_4, stem_2x)
            disp_preds.append(disp_up)

        if test_mode:
            return disp_up
        
        with autocast(enabled=self.args.mixed_precision, dtype=getattr(torch, self.args.precision_dtype, torch.float16)):
            xspx = self.spx_4(features_left[0])
            xspx = self.spx_2(xspx, stem_2x)
            spx_pred = self.spx(xspx)
            spx_pred = F.softmax(spx_pred, 1)
        init_disp = context_upsample(init_disp*4., spx_pred.float()).unsqueeze(1)
        return init_disp, disp_preds
