"""Inference port of zhojyu/nedo nn/network.py (Apache 2.0).
Single graph, no autograd. NumPy uses a polynomial approximation to erf.
"""
from pathlib import Path
import numpy as np


class Network:
    def __init__(self, cuda=False, accelerate=False):
        self.accepted = 0
        self.multiply = None
        self.calls = 0
        self.kernels = 0
        self.hardware = ''
        self.reason = ''
        self.device = 'CPU'
        self.t = None
        if cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    self.hardware = torch.cuda.get_device_name(0)
                    # Verify actual device execution before reporting CUDA.
                    a = torch.ones((8, 8), device='cuda')
                    if (a @ a)[0, 0].item() != 8:
                        raise RuntimeError('CUDA matrix check failed')
                    self.t = torch
                    self.device = 'CUDA'
                else:
                    self.reason = 'CUDA unavailable in this PyTorch runtime'
            except (ImportError, OSError, RuntimeError) as exc:
                self.reason = str(exc).splitlines()[0]
        if accelerate and not self.t:
            from .dense import system_sgemm
            self.multiply = system_sgemm()
            if self.multiply:
                self.device = 'CPU / BLAS'
        with np.load(Path(__file__).parents[1] / 'model.npz') as data:
            self.w = {k:self.array(np.ascontiguousarray(data[k])) for k in data.files}

    def array(self, x):
        return self.t.as_tensor(x, device='cuda') if self.t else x

    def linear(self, x, key):
        w, bias = self.w[key+'.weight'], self.w[key+'.bias']
        if x.ndim == 1:
            return x @ w.T + bias
        if self.t:
            return x @ w.T + bias
        if self.multiply:
            return self.multiply(x, w) + bias
        return np.einsum('ik,jk->ij', x, w) + bias

    def norm(self, x, key):
        y = x - x.mean(-1, keepdims=True)
        return y / ((y*y).mean(-1, keepdims=True)+1e-5)**.5 * self.w[key+'.weight'] + self.w[key+'.bias']

    def head(self, x, key):
        y = self.linear(x, key+'.0')
        y = self.t.nn.functional.silu(y) if self.t else y/(1+np.exp(-y.clip(-60,60)))
        return self.linear(y, key+'.2')

    def predict(self, g, edges, pinned, history):
        self.calls += 1
        prev, step, log = history
        g[pinned] = 0
        rms = max(1e-25, (np.sum(g*g)/max(1,3*(~pinned).sum()))**.5)
        f = np.hstack((g/rms,prev/rms,step/np.exp(log)))
        x = self.head(self.array((10*np.tanh(f/10)).astype('f')), 'input_encoder')
        z = self.norm(x,'blocks.0.norm1')
        i,j = np.vstack((edges,edges[:,::-1])).T
        if self.t:
            agg = self.t.zeros_like(z).index_add_(0,self.array(i),z[self.array(j)])
        else:
            agg = np.zeros_like(z)
            np.add.at(agg,i,z[j])
        agg /= self.array(np.maximum(1,np.bincount(i,minlength=len(g)))[:,None].astype('f'))
        x += self.linear(agg,'blocks.0.projection')
        y = self.linear(self.norm(x,'blocks.0.norm2'),'blocks.0.mlp.0')
        if self.t:
            y = self.t.nn.functional.gelu(y)
        else:
            # Abramowitz and Stegun 7.1.26
            z = np.abs(y)*.7071067811865476
            t = 1/(1+.3275911*z)
            poly = ((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t
            y = .5*y*(1+np.sign(y)*(1-poly*np.exp(-z*z)))
        h = self.norm(x+self.linear(y,'blocks.0.mlp.2'),'output_norm')
        direction = self.head(h,'direction_head')
        scale = self.head(h.mean(0),'scale_head')
        if self.t:
            direction,scale = direction.cpu().numpy(),scale.cpu().numpy()
        log = np.clip(log+2*np.tanh(scale/2)-1,-20,-1)
        return np.tanh(direction)*np.exp(log),log
