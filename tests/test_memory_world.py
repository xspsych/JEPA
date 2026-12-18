"""Readout isolation, history placebo, masks, dimensions, and proper distributions."""
from unittest import TestCase
import torch
import numpy as np
from qinmeng_worldmodel import memory_world as mw


class TestMemoryWorld(TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.manual_seed(23)
        self.z={k:np.ones((3,w),np.float32) for k,w in
                [("prior",128),("current",199),("ema",199),("past",1080)]}
        self.z["past"]*=np.arange(1,4)[:,None]
        self.z.update({k:np.ones((3,25,w),np.float32) for k,w in
                       [("action",48),("static",56),("dynamic",56),("B8",28),("C8",28)]})
        self.z["C8"]*=2

    def test_same_capacity_and_masked_controls(self):
        def get(k):
            return mw.design(self.z,k,np.arange(3),np.array([2,0,1]))
        for k in (*mw.POLICY,*mw.DIAGNOSTIC):
            s,m,r=get(k)
            self.assertEqual(s.shape,(3,1606))
            self.assertEqual(m.shape,(3,25,160))
            self.assertEqual(r.shape,(3,25,28))
            self.assertTrue(np.all(s[:,:128]==1))
            self.assertTrue(np.all(m[:,:,:48]==1))
        for a,b in zip(get("B8_memory")[:2],get("C8_memory")[:2]):
            np.testing.assert_array_equal(a,b)
        self.assertTrue((get("C8_memory")[2]==2).all())
        s,m,r=get("state")
        self.assertFalse(s[:,128:].any() or m[:,:,48:].any() or r.any())
        s,m,r=get("B8_static")
        self.assertFalse(s[:,327:].any() or m[:,:,104:].any())
        a,b=get("B8_history"),get("B8_shuffle")
        np.testing.assert_array_equal(a[0][:,:-1080],b[0][:,:-1080])
        np.testing.assert_array_equal(a[0][[2,0,1],-1080:],b[0][:,-1080:])
        for i in (1,2):
            np.testing.assert_array_equal(a[i],b[i])
        with self.assertRaises(ValueError):
            mw.design(self.z,"B8_shuffle",np.arange(3))

    def test_valid_finite_distributions_and_action_equivariance(self):
        net=mw.Readout(1606).eval()
        s,m,r=torch.randn(3,1606),torch.randn(3,25,160),torch.randn(3,25,28)
        raw=net(s,m,r)
        p=mw.predict(raw)
        self.assertEqual(p.shape,(3,25,25))
        for v in p[:,:,:mw.WIDTH].split(mw.SIZES,dim=-1):
            torch.testing.assert_close(v.sum(-1),torch.ones(3,25))
        self.assertTrue(torch.all((p>=0)&(p<=1)))
        order=torch.cat([torch.tensor([0]),1+torch.randperm(24)])
        torch.testing.assert_close(net(s,m[:,order],r[:,order]),raw[:,order])
        target=torch.zeros_like(raw)
        target[:,:,0]=1
        loss=mw.loss(raw,target)
        loss.backward()
        self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))

    def test_fitted_scale_excludes_other_drives(self):
        a=mw.scale(self.z,[0,1])
        self.z["past"][2]+=100
        b=mw.scale(self.z,[0,1])
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_road_and_traffic_branches(self):
        net=mw.Readout(1606).eval()
        s,m,r=torch.randn(3,1606),torch.randn(3,25,160),torch.randn(3,25,28)
        raw=net(s,m,r)
        moved=net(s,m,r*2)
        torch.testing.assert_close(moved[:,:,:6],raw[:,:,:6])
        torch.testing.assert_close(moved[:,:,14:22],raw[:,:,14:22])
        m[:,:,48:]=0
        torch.testing.assert_close(net(s,m,r)[:,:,6:8],raw[:,:,6:8])
