import numpy as np
from common import *

def clipped(grad,bound):return grad*np.minimum(1,bound/np.maximum(np.linalg.norm(grad,axis=1,keepdims=True),1e-12))
def train(x,y,sigma):
    r=rng(52);x=np.c_[np.ones(len(x)),x];w=np.zeros(x.shape[1]);bound=1.
    for step in range(100):
        ids=r.choice(len(x),64,replace=False);z=x[ids];g=(sigmoid(z@w)-y[ids])[:,None]*z;g=clipped(g,bound)
        gradient=g.mean(0)+r.normal(0,sigma*bound/len(ids),len(w));w-=.3*gradient
    return w
def run():
    x,y,vx,vy,tx,ty=classification(52);rows=[]
    for sigma in [0,1,4]:rows.append({'noise_multiplier':sigma,**measures(ty,probability(tx,train(x,y,sigma)))})
    g=rng(3).normal(size=(20,8))*10
    return {'operating_points':rows,'clip_norm':1.,'batch_size':64,'steps':100,
            'checks':[check(np.max(np.linalg.norm(clipped(g,1),axis=1))<=1+1e-12,'Per-record gradients obey clipping bound'),check(np.allclose(clipped(np.zeros((2,3)),1),0),'Zero gradient remains zero')],
            'scope':'Actual clipped noisy logistic SGD mechanics on synthetic data. No privacy accountant, epsilon/delta claim or formal differential-privacy guarantee.'}
