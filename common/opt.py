import argparse
import os
import math
import time
import torch

class opts():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def init(self):
        self.parser.add_argument('--layers', default=3, type=int)
        self.parser.add_argument('--channel', default=256, type=int)
        self.parser.add_argument('--d_hid', default=1024, type=int)
        self.parser.add_argument('--dataset', type=str, default='h36m')
        self.parser.add_argument('-k', '--keypoints', default='cpn_ft_h36m_dbb', type=str) # detectron_ft_h36m
        self.parser.add_argument('--data_augmentation', type=bool, default=True)
        self.parser.add_argument('--reverse_augmentation', type=bool, default=False)
        self.parser.add_argument('--test_augmentation', type=bool, default=True)
        self.parser.add_argument('--crop_uv', type=int, default=0)
        self.parser.add_argument('--root_path', type=str, default='dataset/')
        self.parser.add_argument('-a', '--actions', default='*', type=str)
        self.parser.add_argument('--downsample', default=1, type=int)
        self.parser.add_argument('--subset', default=1, type=float)
        self.parser.add_argument('-s', '--stride', default=1, type=int)
        self.parser.add_argument('--gpu', default='0', type=str, help='')
        self.parser.add_argument('--train', default=1)
        self.parser.add_argument('--test', action='store_true')
        self.parser.add_argument('--nepoch', type=int, default=1000)
        self.parser.add_argument('--batch_size', type=int, default=512, help='can be changed depending on your machine')
        self.parser.add_argument('--lr', type=float, default=0.0005)
        self.parser.add_argument('--lr_decay_large', type=float, default=0.5)
        self.parser.add_argument('--large_decay_epoch', type=int, default=5)
        self.parser.add_argument('--workers', type=int, default=8)
        self.parser.add_argument('-lrd', '--lr_decay', default=0.95, type=float)
        self.parser.add_argument('--frames', type=int, default=1)
        self.parser.add_argument('--pad', type=int, default=0) 
        self.parser.add_argument('--checkpoint', type=str, default='')
        self.parser.add_argument('--previous_dir', type=str, default='')
        self.parser.add_argument('--n_joints', type=int, default=17)
        self.parser.add_argument('--out_joints', type=int, default=17)
        self.parser.add_argument('--out_all', type=int, default=1)
        self.parser.add_argument('--in_channels', type=int, default=2)
        self.parser.add_argument('--out_channels', type=int, default=3)
        self.parser.add_argument('-previous_best_threshold', type=float, default= math.inf)
        self.parser.add_argument('-previous_name', type=str, default='')
        self.parser.add_argument('-scale', default=1.0, type=float, help='the scale of SNR')
        self.parser.add_argument('--timestep', type=int, default=1000)#1000
        self.parser.add_argument('--samplimg_timestep', '--sampling_timesteps', type=int, default=1)
        self.parser.add_argument('--ddim_eta', type=float, default=1.0,
                                 help='DDIM stochasticity; 0 is deterministic conditional on initial noise')
        self.parser.add_argument('--no_flip', action='store_true',
                                 help='disable denoiser flip TTA (changes accuracy)')
        self.parser.add_argument('--diffusion_final_only', action='store_true',
                                 help='retain final denoising step only (changes evaluation protocol)')
        self.parser.add_argument('--diffusion_amp', action='store_true',
                                 help='use BF16 autocast for diffusion denoiser on supported CUDA GPUs')
        self.parser.add_argument('--profile_diffusion', action='store_true',
                                 help='synchronize and report model inference versus metric time')
        self.parser.add_argument('--num_proposals', type=int, default=1)
        self.parser.add_argument('-n', '--exp_name', type=str, default='model')
        self.parser.add_argument('--init_model', type=str, default='dcgct')
        
        self.parser.set_defaults(bone_length_term=True)
        self.parser.set_defaults(data_augmentation=True)
        self.parser.set_defaults(test_time_augmentation=True)

    def parse(self):
        self.init()
        
        self.opt = self.parser.parse_args()

        if self.opt.test:
            self.opt.train = 0
        self.opt.test_time_augmentation = not self.opt.no_flip
        if self.opt.no_flip:
            self.opt.test_augmentation = False
        if not 1 <= self.opt.samplimg_timestep <= self.opt.timestep:
            self.parser.error('--sampling_timesteps must be in [1, --timestep]')
        if self.opt.num_proposals < 1:
            self.parser.error('--num_proposals must be positive')
        if not 0 <= self.opt.ddim_eta <= 1:
            self.parser.error('--ddim_eta must be in [0, 1]')
            
        self.opt.pad = (self.opt.frames-1) // 2

        self.opt.subjects_train = 'S1,S5,S6,S7,S8'
        self.opt.subjects_test = 'S9,S11'

        if self.opt.train:
            logtime = time.strftime('%m%d_%H%M_%S_')
            # logname = self.opt.exp_name
            self.opt.checkpoint = 'checkpoint/'+ self.opt.keypoints+'_'+ logtime + '%d'%(self.opt.frames)
            if not os.path.exists(self.opt.checkpoint):
                os.makedirs(self.opt.checkpoint)

            args = dict((name, getattr(self.opt, name)) for name in dir(self.opt)
                    if not name.startswith('_'))
            file_name = os.path.join(self.opt.checkpoint, 'opt.txt')
            with open(file_name, 'wt') as opt_file:
                opt_file.write('==> Args:\n')
                for k, v in sorted(args.items()):
                    opt_file.write('  %s: %s\n' % (str(k), str(v)))
                opt_file.write('==> Args:\n')
        else:
            self.opt.checkpoint = 'output/'+self.opt.init_model+'_'+self.opt.keypoints+'_'+'H'+str(self.opt.num_proposals)+'_'+'K'+str(self.opt.samplimg_timestep)
            if not os.path.exists(self.opt.checkpoint):
                os.makedirs(self.opt.checkpoint)
       
        return self.opt 





        

