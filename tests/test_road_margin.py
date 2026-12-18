"""Offline edge semantics. No sensor archives or GPU needed."""
from unittest import TestCase

import numpy as np
from qinmeng_worldmodel import road_margin as rm


class RoadMarginTests(TestCase):
    def test_four_corners_intermediate_tick_and_zero_width(self):
        d=np.ones((2,3,41,4))
        d[1,2,7,3]=-.01
        d[0,1,8,1]=.1
        d[0,2,0,2]=0.
        d[1,0,4,0]=.2
        m=rm.assess(d,.2)
        self.assertEqual(int(m.predicted_exit.sum()),1)
        self.assertTrue(m.caution[0,1])
        self.assertTrue(m.caution[0,2])
        self.assertFalse(m.caution[1,0])
        self.assertEqual(int(m.review.sum()),3)
        self.assertEqual(m.first_warning_tick[1,2],7)
        self.assertEqual(m.first_warning_tick[0,2],0)
        self.assertEqual(m.first_warning_tick[0,0],-1)
        self.assertFalse(rm.assess(d[:,:,5::5],.2).review.any())
        self.assertEqual(m.cost[0,2],0)
        self.assertAlmostEqual(m.cost[0,1],.05*.25*(1+1/40)/2)
        z=rm.assess(d,0.)
        np.testing.assert_array_equal(z.review,m.predicted_exit)
        self.assertFalse(z.cost.any())

    def test_disagreement_and_saturation(self):
        d=np.full((4,2,4),.25)
        other=d+np.array([0.,.2,.6,10.])[:,None,None]
        b=rm.adaptive_buffer(d,other)
        np.testing.assert_allclose(b[:,0,0],[.2,.3,.4,.4])
        np.testing.assert_array_equal(rm.assess(d,b).review,[False,True,True,True])
        self.assertTrue((rm.assess(d,b).cost<=.05).all())
        self.assertAlmostEqual(rm.assess(-d,.2).cost.min(),.05)
        self.assertAlmostEqual(rm.assess(d,b).minimum.min(),.25)

    def test_gate_only_eligible_strict_improvement(self):
        u=np.array([[1.,1.25,8.],[1.,1.30,5.],[0.,1.,2.]])
        mask=np.array([[True,True,False],[True,True,False],[True,False,False]])
        zero=np.zeros_like(u)
        np.testing.assert_array_equal(rm.rerank(u,mask,zero,.25),[0,1,0])
        cost=zero.copy()
        cost[0,0]=cost[1,1]=.05
        np.testing.assert_array_equal(rm.rerank(u,mask,cost,.25),[1,0,0])
        np.testing.assert_array_equal(rm.rerank(u,mask,zero+.05,.25),[0,1,0])

    def test_invalid_inputs_rejected(self):
        for value in (np.nan,-.1,np.inf):
            with self.assertRaises(ValueError):
                rm.assess(np.ones((2,4)),value)
        with self.assertRaises(ValueError):
            rm.assess(np.ones((2,3)),.2)
        with self.assertRaises(ValueError):
            rm.adaptive_buffer(np.ones(3),np.ones(4))
        with self.assertRaises(ValueError):
            rm.rerank([[1.,3.]],[[False,True]],[[0.,0.]],.25)
        with self.assertRaises(ValueError):
            rm.rerank([[1.,3.]],[[True,True]],[[0.,-1.]],.25)
        with self.assertRaises(ValueError):
            rm.assess(np.full((2,4),np.nan),.2)
