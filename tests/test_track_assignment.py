"""Causal association and refusal tests. No real labelled evaluation data."""
from unittest import TestCase
import numpy as np
from qinmeng_worldmodel.track_assignment import scan,assign,pair_table


class TrackAssignmentTests(TestCase):
    def setUp(self):
        self.times=np.array([-1.5,-1.,-.5,0.])
        self.packet=np.zeros((4,16,10))
        self.links=np.zeros((4,16,4,16,3))
        self.origin=np.zeros((4,2))
        for j in range(4):
            self.packet[j,0]=[10.+j,2.,.92,3.,1.,.5,.5,.12,.12,1.]
            if j:
                self.links[j-1,0,j,0]=[.85,2.,0.]

    def test_can_decline_all(self):
        a,b=assign([[.5,.1],[.4,.3]])
        self.assertEqual(len(a)+len(b),0)
        a,b=assign(np.empty((0,2)))
        self.assertEqual(len(a),0)
        with self.assertRaises(ValueError):
            assign([[np.nan]])

    def test_weak_partner_cannot_force_switch(self):
        a,b=assign([[.99,.52],[.51,0.]])
        np.testing.assert_array_equal(a,[0])
        np.testing.assert_array_equal(b,[0])
        a,b=assign([[.85,.73],[.76,0.]])
        np.testing.assert_array_equal(a,[0,1])
        np.testing.assert_array_equal(b,[1,0])

    def test_full_and_partial_track(self):
        state,hist=scan(self.packet,self.times,self.links,self.origin)
        self.assertTrue((hist[0]==0).all())
        self.assertEqual(state[0,12],4)
        self.assertAlmostEqual(state[0,10],2.)
        self.packet[2]=0.
        self.links[1,0,3,0]=[.73,2.,0.]
        state,hist=scan(self.packet,self.times,self.links,self.origin)
        np.testing.assert_array_equal(hist[0],[0,0,-1,0])
        self.assertAlmostEqual(state[0,15],1.5)
        self.assertEqual(state[0,12],3)
        self.links[1,0,3,0,0]=.1
        state,hist=scan(self.packet,self.times,self.links,self.origin)
        np.testing.assert_array_equal(hist[0],[-1,-1,-1,0])
        self.assertEqual(state[0,12],1)
        self.assertEqual(state[:,9].sum(),1.)

    def test_no_detections_and_time_gap(self):
        state,hist=scan(self.packet*0,self.times,self.links,self.origin)
        self.assertFalse(state.any())
        self.assertTrue((hist==-1).all())
        state,hist=scan(self.packet,np.array([-2.,-1.5,-1.,0.]),self.links,self.origin)
        self.assertEqual(state[0,12],1)
        with self.assertRaises(ValueError):
            scan(self.packet,np.array([-1.,-1.,-.5,0.]),self.links,self.origin)

    def test_feature_prefix_causality(self):
        p=self.packet[None].copy()
        a=np.full((1,4,16,24),1./24)
        e=np.zeros((1,4,16))
        ego=np.zeros((1,4,7))
        idx,x=pair_table(p,self.times[None],a,e,ego)
        p[:,3,0,0]+=4.
        a[:,3]=.5
        ego[:,3]=1.
        ids,y=pair_table(p,self.times[None],a,e,ego)
        np.testing.assert_array_equal(idx,ids)
        np.testing.assert_array_equal(x[idx[:,3]<3],y[ids[:,3]<3])
        self.assertFalse(np.array_equal(x,y))
