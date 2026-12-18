import unittest
from types import SimpleNamespace
import numpy as np

from qinmeng_worldmodel import trajectory_value as tv
from tests._value70 import history_features, from_packet, score, contrast, weights, ArrayTrees, distribution


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.p=np.zeros((3,25,8,3))
        self.p[:,:,:,0]=np.arange(1,9)*2.
        self.x=np.zeros((3,25,162))
        self.h=np.zeros((3,25,40))
        self.g=np.zeros((3,25,3))
        self.r=np.zeros((3,25,4))

    def test_ordered_difference_and_signed_targets(self):
        hard=np.ones((3,25,4))
        hard[:,1,2]=.5
        self.g[:,1,:]=-.4
        failure,delta=contrast(hard,self.g,[0,1],[1,0])
        np.testing.assert_array_equal(failure[0],[[0,0,1,0],[0,0,0,0]])
        np.testing.assert_allclose(delta[:,0],-delta[:,1])
        self.x[:,1,0]=.25
        state=tv.descriptors(self.p,self.x,self.h)
        f=tv.pairs(state,self.p,[0,1],[1,0])
        n=state.shape[-1]
        np.testing.assert_array_equal(f[:,0,:n],f[:,1,n:2*n])
        np.testing.assert_allclose(f[:,0,2*n:3*n],-f[:,1,2*n:3*n])

    def test_no_information_crosses_physical_samples(self):
        a=tv.descriptors(self.p,self.x,self.h)
        self.x[1:]=.4
        self.h[1:]=.7
        self.p[1:]*=2
        np.testing.assert_array_equal(a[0],tv.descriptors(self.p,self.x,self.h)[0])
        self.p[0,0,1,1]=np.nan
        with self.assertRaises(ValueError):
            tv.descriptors(self.p,self.x,self.h)

    def test_separate_risk_and_fallback(self):
        self.g[:,2,2]=.25
        self.r[0,2,3]=.06
        self.r[1,2,3]=.01
        pred=tv.ValueEstimate(self.g,self.r)
        p=tv.propose(self.p,pred)
        np.testing.assert_array_equal(p.select(.02),[0,2,2])
        np.testing.assert_array_equal(tv.propose(self.p,pred,"now").action,0)
        np.testing.assert_array_equal(p.select(.25),0)
        self.r[0,0,2]=.3
        with self.assertRaises(ValueError):
            tv.propose(self.p,pred)

    def test_threshold_rejects_equal_harm(self):
        self.g[:,2,2]=[.15,.25,.3]
        prop=tv.propose(self.p,tv.ValueEstimate(self.g,self.r))
        h=np.ones_like(self.r)
        h[0,2,2]=.5
        q=np.ones((3,25))
        q[1,2]=.94
        cut=tv.calibrate(prop,h,q)
        self.assertEqual(cut,.25)
        np.testing.assert_array_equal(prop.select(cut),[0,0,2])

    def test_equal_drive_mass(self):
        w=weights(["a","a","a","b"])
        self.assertAlmostEqual(sum(w[:3]),w[3])
        self.assertAlmostEqual(w.mean(),1.)

    def test_true_zero_distinguished_from_unobserved(self):
        m=np.ones((3,25,8))
        m[:,2,0]=0.
        m[:,3,7]=0.
        np.testing.assert_array_equal(score(m,False)[:,2],0.)
        np.testing.assert_array_equal(score(m,False)[:,3],1.)
        self.assertTrue((score(m,True)[:,3]<1.).all())
        m[0]=np.nan
        self.assertTrue(np.isnan(score(m,False)[0]).all())

    def test_history_matches_packet_and_is_frame_invariant(self):
        poses=np.array([[-6.,0.,0.],[-4.,0.,0.],[-2.,0.,0.],[0.,0.,0.]])
        v=np.tile([4.,0.,0.,0.],(4,1))
        cmd=np.tile([0,1,0,0],(4,1))
        packet=SimpleNamespace(ego_statuses=[SimpleNamespace(ego_pose=p,ego_velocity=d[:2],
            ego_acceleration=d[2:],driving_command=c) for p,d,c in zip(poses,v,cmd)])
        h=from_packet(packet,self.p[0])
        transformed=poses.copy()
        transformed[:,:2]=poses[:,:2]@np.array([[0.,1.],[-1.,0.]])+[77.,54.]
        transformed[:,2]=np.pi/2
        np.testing.assert_allclose(history_features(transformed,v,cmd,self.p[0]),h,atol=1.e-10)
        np.testing.assert_allclose(h[:,28:37],0.,atol=1.e-10)

    def test_bad_risks_and_gain_are_rejected(self):
        self.g[1,2,2]=np.nan
        with self.assertRaises(ValueError):
            tv.propose(self.p,tv.ValueEstimate(self.g,self.r))
        with self.assertRaises(ValueError):
            tv.pairs(self.x,self.p,[0],[25])

    def test_portable_multi_output_forest_threshold(self):
        arrays = {"risk_roots": np.array([0, 3]),
                  "risk_left": np.array([1, -1, -1, -1]),
                  "risk_right": np.array([2, -1, -1, -1]),
                  "risk_feature": np.array([0, -2, -2, -2]),
                  "risk_threshold": np.array([.5, -2., -2., -2.]),
                  "risk_value": np.array([[0., 0.], [0., 1.], [1., 0.], [.2, .4]])}
        model = ArrayTrees(arrays, "risk")
        np.testing.assert_allclose(model.predict([[.5], [.6]]), [[.1, .7], [.6, .2]])
        with self.assertRaises(ValueError):
            model.predict([[np.nan]])

    def test_absent_future_does_not_change_current_label(self):
        x = np.zeros((1, 25, 3))
        x[:, 1, 0] = .7
        x[:, :, 1:] = np.nan
        risk, delta = contrast(np.ones((1, 25, 4)), x, [0], [1])
        self.assertAlmostEqual(delta[0, 0, 0], .7)
        self.assertTrue(np.isnan(delta[0, 0, 1:]).all())
        self.assertFalse(risk.any())

    def test_conditional_weights_do_not_reward_new_harm(self):
        h = np.ones((3, 25, 4))
        h[:, 1, 3] = 0.
        benefit = np.zeros((3, 24))
        benefit[:, :2] = .3
        w = distribution(h,benefit,np.array(["a", "a", "b"]),True)
        np.testing.assert_allclose(w[:,0],0.)
        np.testing.assert_allclose(w[:,1],w[:,2:].sum(axis=1))
        self.assertAlmostEqual(w[:2].sum(),w[2].sum())


if __name__=="__main__":
    unittest.main()
