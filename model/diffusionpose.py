# ========================================
# Modified by Shoufa Chen
# ========================================
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import math
import random
from typing import List
from collections import namedtuple
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from model.GraFormer import *

__all__ = ["DRPose"]

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def extract(a, t, x_shape):
    """extract the appropriate  t  index for a batch of indices"""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class DRPose(nn.Module):
    """
    Implement DRPose
    """

    def __init__(self, args,init_model, joints_left, joints_right, is_train=True, num_proposals=1, sampling_timesteps=1):
        super().__init__()

        self.frames = args.frames
        self.num_proposals = num_proposals
        self.flip = args.test_time_augmentation
        self.joints_left = joints_left
        self.joints_right = joints_right
        self.is_train = is_train

        # build diffusion
        timesteps = args.timestep
        #timesteps_eval = args.timestep_eval
        sampling_timesteps = sampling_timesteps
        self.objective = 'pred_x0'
        betas = cosine_beta_schedule(timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        #self.num_timesteps_eval = int(timesteps_eval)

        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        if not 1 <= self.sampling_timesteps <= timesteps:
            raise ValueError("sampling_timesteps must be between 1 and timestep")
        if num_proposals < 1:
            raise ValueError("num_proposals must be positive")
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = getattr(args, "ddim_eta", 1.0)
        if not 0 <= self.ddim_sampling_eta <= 1:
            raise ValueError("ddim_eta must be between 0 and 1")
        self.final_only = getattr(args, "diffusion_final_only", False)
        self.diffusion_amp = getattr(args, "diffusion_amp", False)
        self.self_condition = False
        self.scale = args.scale
        self.box_renewal = True
        self.use_ensemble = True

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        self.register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        self.register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))
        
        
        self.encoder_feat = init_model
        
        for p in self.encoder_feat.parameters():
            p.requires_grad = False
        
        self.pose_estimator = GraFormer(hid_dim=96,num_layers=5,dropout=0.1,n_pts=17,is_train=is_train)
        
        
        
        
        
    def predict_noise_from_start(self, x_t, t, x0):
        # Schedule buffers are float64, but pose tensors are normally float32.
        # Form the scalar coefficients in float64, then cast *before* the
        # pose-sized arithmetic to avoid promoting all B*H*F*J values to FP64.
        recip = extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        recipm1 = extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return (recip / recipm1).to(x_t.dtype) * x_t - recipm1.reciprocal().to(x_t.dtype) * x0

    def _autocast(self, device):
        # Keep DDIM state and posterior arithmetic outside mixed precision.
        if self.diffusion_amp:
            if device.type != "cuda" or not torch.cuda.is_bf16_supported():
                raise RuntimeError("--diffusion_amp requires a CUDA GPU with BF16 support")
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def model_predictions(self, x, inputs_2d, x_pred, t, cam=None, cond_embed=None, predict_noise=True):
        x_t = torch.clamp(x, min=-1.1 * self.scale, max=1.1 * self.scale) / self.scale
        with self._autocast(x.device):
            pred_pose = self.pose_estimator(inputs_2d, x_t, x_pred, t, cam, cond_embed=cond_embed)
        x_start = torch.clamp(pred_pose.to(x.dtype) * self.scale,
                              min=-1.1 * self.scale, max=1.1 * self.scale)
        pred_noise = self.predict_noise_from_start(x, t, x_start) if predict_noise else None
        return ModelPrediction(pred_noise, x_start)

    def model_predictions_fliping(self, x, inputs_2d, inputs_2d_flip, x_pred,
                                  x_pred_flip, t, cam=None, cond_embed=None, cond_embed_flip=None, predict_noise=True):
        x_t = torch.clamp(x, min=-1.1 * self.scale, max=1.1 * self.scale) / self.scale
        x_t_flip = x_t.clone()
        x_t_flip[..., 0] *= -1
        x_t_flip[:, :, :, self.joints_left + self.joints_right] = x_t_flip[:, :, :,
                                                                      self.joints_right + self.joints_left]

        with self._autocast(x.device):
            pred_pose = self.pose_estimator(inputs_2d, x_t, x_pred, t, cam, cond_embed=cond_embed)
            pred_pose_flip = self.pose_estimator(inputs_2d_flip, x_t_flip, x_pred_flip, t, cam,
                                                  cond_embed=cond_embed_flip)
        pred_pose_flip[..., 0] *= -1
        pred_pose_flip[:, :, :, self.joints_left + self.joints_right] = pred_pose_flip[:, :, :,
                                                                       self.joints_right + self.joints_left]
        pred_pose = (pred_pose.to(x.dtype) + pred_pose_flip.to(x.dtype)) / 2
        x_start = torch.clamp(pred_pose * self.scale, min=-1.1 * self.scale, max=1.1 * self.scale)
        pred_noise = self.predict_noise_from_start(x, t, x_start) if predict_noise else None
        return ModelPrediction(pred_noise, x_start)

    @torch.no_grad()
    def _ddim_sample(self, inputs_2d, input_2d_flip=None, cam=None):
        batch = inputs_2d.shape[0]
        device = inputs_2d.device
        shape = (batch, self.num_proposals, self.frames, 17, 3)
        eta = self.ddim_sampling_eta

        # Preserve the original uniform integer timestep schedule.
        times = list(reversed(torch.linspace(-1, self.num_timesteps - 1,
                                             steps=self.sampling_timesteps + 1).int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        schedule = torch.tensor(times[:-1], device=device, dtype=torch.long)
        # All transition coefficients are independent of poses and hypotheses.
        # Exclude the terminal t_next=-1 transition from coefficient computation.
        alphas = self.alphas_cumprod[schedule[:-1]]
        next_alphas = self.alphas_cumprod[schedule[1:]]
        sigmas = eta * ((1 - alphas / next_alphas) * (1 - next_alphas) / (1 - alphas)).sqrt()
        cs = (1 - next_alphas - sigmas ** 2).clamp_min(0).sqrt()
        sqrt_next_alphas = next_alphas.sqrt()

        img = torch.randn(shape, device=device, dtype=inputs_2d.dtype)
        x_pred = self.encoder_feat(inputs_2d)
        x_pred_flip = self.encoder_feat(input_2d_flip) if input_2d_flip is not None else None
        with self._autocast(device):
            cond_embed = self.pose_estimator.prepare_condition(inputs_2d)
            cond_embed_flip = (self.pose_estimator.prepare_condition(input_2d_flip)
                               if input_2d_flip is not None else None)

        preds_all = []
        for i, (_, time_next) in enumerate(time_pairs):
            time_cond = schedule[i].expand(batch)
            if input_2d_flip is None:
                preds = self.model_predictions(img, inputs_2d, x_pred, time_cond, cam,
                                               cond_embed=cond_embed, predict_noise=time_next >= 0)
            else:
                preds = self.model_predictions_fliping(
                    img, inputs_2d, input_2d_flip, x_pred, x_pred_flip, time_cond, cam,
                    cond_embed=cond_embed, cond_embed_flip=cond_embed_flip, predict_noise=time_next >= 0)

            x_start = preds.pred_x_start
            if not self.final_only:
                preds_all.append(x_start)
            if time_next < 0:
                break

            img = x_start * sqrt_next_alphas[i] + cs[i] * preds.pred_noise
            if eta != 0:
                img = img + sigmas[i] * torch.randn_like(img)

        # Always return (B, K, H, F, J, 3), including the non-flip path.
        # Final-only mode deliberately returns K=1 to avoid storing trajectories.
        return x_start.unsqueeze(1) if self.final_only else torch.stack(preds_all, dim=1)

    @torch.no_grad()
    def ddim_sample(self, inputs_2d, inputs_3d, clip_denoised=True, do_postprocess=True, cam=None):
        return self._ddim_sample(inputs_2d, cam=cam)

    @torch.no_grad()
    def ddim_sample_flip(self, inputs_2d, inputs_3d, clip_denoised=True, do_postprocess=True,
                         input_2d_flip=None, cam=None, mode='mean'):
        if input_2d_flip is None:
            raise ValueError("Flip augmentation requires input_2d_flip")
        return self._ddim_sample(inputs_2d, input_2d_flip=input_2d_flip, cam=cam)


    # forward diffusion
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def forward(self, input_2d, input_3d, input_2d_flip=None,cam=None):
        
        # Prepare Proposals.
        if not self.is_train:
            if self.flip:
                results = self.ddim_sample_flip(input_2d, input_3d, input_2d_flip=input_2d_flip,cam=cam,mode='mean')
            else:
                results = self.ddim_sample(input_2d, input_3d, cam=cam)
            return results

        if self.is_train:

            x_poses, noises, t = self.prepare_targets(input_3d)
            x_poses = x_poses.float()
            t = t.squeeze(-1)
            x_pred = self.encoder_feat(input_2d)

            pred_pose_3d = self.pose_estimator(input_2d, x_poses,x_pred, t, cam)

            return pred_pose_3d


    def prepare_diffusion_concat(self, pose_3d):

        t = torch.randint(0, self.num_timesteps, (1,), device='cuda').long()
        noise = torch.randn(self.frames, 17, 3, device='cuda')

        x_start = pose_3d

        x_start = x_start * self.scale

        # noise sample
        x = self.q_sample(x_start=x_start, t=t, noise=noise)

        x = torch.clamp(x, min= -1.1 * self.scale, max= 1.1*self.scale)
        x = x / self.scale


        return x, noise, t

    def prepare_targets(self, targets):
        diffused_poses = []
        noises = []
        ts = []
        for i in range(0,targets.shape[0]):
            targets_per_sample = targets[i]

            d_poses, d_noise, d_t = self.prepare_diffusion_concat(targets_per_sample)
            diffused_poses.append(d_poses)
            noises.append(d_noise)
            ts.append(d_t)

        return torch.stack(diffused_poses), torch.stack(noises), torch.stack(ts)



