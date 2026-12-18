"""Synthetic regression tests; require PyTorch, NumPy and SciPy, not checkpoints."""
import os
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from model.GraFormer import GraFormer, GraphNet
from model.diffusionpose import DRPose, extract


def repeated_condition_reference(model, x_2d, x_3d, x_pred, t):
    """Original GraFormer inference layout, including H repeated conditions."""
    b, h, f, j, _ = x_3d.shape
    x_pred_h = (x_pred[:, None].repeat(1, h, 1, 1, 1)
                if x_pred.shape != x_3d.shape else x_pred)
    states = torch.cat((x_pred_h, x_3d), dim=-1).reshape(-1, j, 6)
    states = model.gconv_input(states, model.adj)
    time_embed = model.time_mlp(t)[:, None, None, None, :].repeat(1, h, f, j, 1)
    cond_inputs = x_2d[:, None].repeat(1, h, 1, 1, 1).reshape(-1, j, 2)
    cond = model.gconv_cond(cond_inputs, model.adj).reshape(b, h, f, j, -1)
    c = (time_embed + cond).reshape(b * h * f, j, -1)
    mask = torch.ones(1, 1, j, dtype=torch.bool, device=x_2d.device)
    for i in range(model.n_layers):
        states = model.atten_layers[i](states, mask, c)
        states = model.gconv_layers[i](states)
    states = model.gconv_output(states, model.adj)
    return model.fusion(states.reshape(b * h, f, j, -1),
                        x_pred_h.reshape(b * h, f, j, -1)).reshape(b, h, f, j, -1)


class Encoder(nn.Module):
    def forward(self, x):
        return torch.cat((x, torch.zeros_like(x[..., :1])), dim=-1)


class DiffusionInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = torch.device(os.getenv("DRPOSE_TEST_DEVICE", "cpu"))

    def setUp(self):
        torch.manual_seed(7)

    def check(self, a, b):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)

    @torch.no_grad()
    def test_condition_cache_preserves_repeated_layout(self):
        model = GraFormer(hid_dim=32, num_layers=2, is_train=False).to(self.device).eval()
        x_2d = torch.randn(2, 1, 17, 2, device=self.device)
        x_3d = torch.randn(2, 3, 1, 17, 3, device=self.device)
        x_pred = torch.randn(2, 1, 17, 3, device=self.device)
        t = torch.tensor([9, 7], device=self.device)
        expected = repeated_condition_reference(model, x_2d, x_3d, x_pred, t)
        self.check(model(x_2d, x_3d, x_pred, t), expected)
        condition = model.prepare_condition(x_2d)
        self.check(model(x_2d, x_3d, x_pred, t, cond_embed=condition), expected)
        # Cached tensors must not add required checkpoint keys.
        self.assertNotIn("adj", model.state_dict())
        self.assertNotIn("cheb_polynomial", model.state_dict())

    @torch.no_grad()
    def test_graph_normalization_preserves_repeated_matmul(self):
        net = GraphNet(in_features=8, out_features=8, n_pts=17).to(self.device).eval()
        x = torch.randn(6, 17, 8, device=self.device)
        repeated = net.A_hat[None].repeat(x.shape[0], 1, 1)
        l1 = net.gconv1.laplacian_batch(repeated)
        y = net.gconv1.activation(net.gconv1.fc(torch.bmm(l1, x)))
        l2 = net.gconv2.laplacian_batch(repeated)
        expected = net.gconv2.fc(torch.bmm(l2, y))
        self.check(net(x), expected)

    def make_model(self, flip, steps, eta=1.0):
        args = SimpleNamespace(frames=1, timestep=20, test_time_augmentation=flip,
                               scale=1.0, ddim_eta=eta)
        return DRPose(args, Encoder(), [4, 5, 6, 11, 12, 13],
                      [1, 2, 3, 14, 15, 16], is_train=False,
                      num_proposals=3, sampling_timesteps=steps).to(self.device).eval()

    @torch.no_grad()
    def legacy_flip_sample(self, model, x_2d, x_flip):
        b = x_2d.shape[0]
        times = list(reversed(torch.linspace(-1, model.num_timesteps - 1,
                                             steps=model.sampling_timesteps + 1).int().tolist()))
        img = torch.randn(b, model.num_proposals, 1, 17, 3, device=self.device)
        x_pred = model.encoder_feat(x_2d)
        x_pred_flip = model.encoder_feat(x_flip)
        out = []
        left, right = model.joints_left, model.joints_right
        for t, t_next in zip(times[:-1], times[1:]):
            t_cond = torch.full((b,), t, dtype=torch.long, device=self.device)
            x_t = img.clamp(-1.1 * model.scale, 1.1 * model.scale) / model.scale
            flipped = x_t.clone()
            flipped[..., 0] *= -1
            flipped[..., left + right, :] = flipped[..., right + left, :]
            a = repeated_condition_reference(model.pose_estimator, x_2d, x_t, x_pred, t_cond)
            f = repeated_condition_reference(model.pose_estimator, x_flip, flipped, x_pred_flip, t_cond)
            f[..., 0] *= -1
            f[..., left + right, :] = f[..., right + left, :]
            x_start = ((a + f) / 2 * model.scale).clamp(-1.1 * model.scale, 1.1 * model.scale)
            out.append(x_start)
            if t_next < 0:
                break
            pred_noise = ((extract(model.sqrt_recip_alphas_cumprod, t_cond, img.shape) * img - x_start)
                          / extract(model.sqrt_recipm1_alphas_cumprod, t_cond, img.shape)).float()
            alpha, alpha_next = model.alphas_cumprod[t], model.alphas_cumprod[t_next]
            sigma = model.ddim_sampling_eta * ((1 - alpha / alpha_next) * (1 - alpha_next) /
                                                (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * torch.randn_like(img)
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def test_flip_sampler_matches_original_steps(self):
        model = self.make_model(True, 3)
        x_2d = torch.randn(2, 1, 17, 2, device=self.device)
        x_flip = torch.randn_like(x_2d)
        torch.manual_seed(192)
        expected = self.legacy_flip_sample(model, x_2d, x_flip)
        torch.manual_seed(192)
        self.check(model(x_2d, None, x_flip), expected)

    @torch.no_grad()
    def test_final_only_and_nonflip(self):
        for steps in (1, 3):
            with self.subTest(steps=steps):
                model = self.make_model(False, steps)
                x = torch.randn(2, 1, 17, 2, device=self.device)
                torch.manual_seed(9)
                all_steps = model(x, None)
                self.assertEqual(all_steps.shape, (2, steps, 3, 1, 17, 3))
                self.assertTrue(torch.isfinite(all_steps).all())
                model.final_only = True
                torch.manual_seed(9)
                final = model(x, None)
                self.check(final, all_steps[:, -1:])

    @torch.no_grad()
    def test_condition_encoded_once_per_view(self):
        model = self.make_model(True, 3)
        x = torch.randn(2, 1, 17, 2, device=self.device)
        calls = []
        handle = model.pose_estimator.gconv_cond.register_forward_hook(
            lambda _m, args, _out: calls.append(args[0].shape[0]))
        try:
            result = model(x, None, x)
        finally:
            handle.remove()
        self.assertEqual(calls, [2, 2])
        self.assertEqual(result.shape, (2, 3, 3, 1, 17, 3))


if __name__ == "__main__":
    unittest.main()
