"""Check the actual host format against canonical per-channel, per-K64 input."""
import unittest
import numpy as np
import torch
from runtime import projection_weights,check_return_schedule


class WeightFrame(unittest.TestCase):
    def test_segment_schedule_requires_direct_scoped_epochs(self):
        for bs in (60,448,512):check_return_schedule(121,64,bs,True,4)
        with self.assertRaisesRegex(ValueError,"overlap"):
            check_return_schedule(121,64,448,True,2)
        for sched,world,bs,direct in ((120,64,448,True),(113,64,448,True),(89,64,448,True),
                                      (121,16,448,True),(121,64,10,True),(121,64,448,False)):
            with self.assertRaisesRegex(ValueError,"Two return segments"):
                check_return_schedule(sched,world,bs,direct,4)

    def test_early_tail_requires_two_segments_and_compiled_wave(self):
        for bs in (448,512):check_return_schedule(249,64,bs,True,4,wave=True)
        for sched,bs,wave in ((249,448,False),(249,60,False),(185,448,True)):
            with self.assertRaisesRegex(ValueError,"two-wave"):
                check_return_schedule(sched,64,bs,True,4,wave=wave)

    def test_fold_wait_quiet_requires_a_segmented_return(self):
        check_return_schedule(505,64,448,True,4,wave=True)
        check_return_schedule(121|256,64,60,True,4)
        with self.assertRaisesRegex(ValueError,"Fold-wait"):
            check_return_schedule(57|256,64,448,True,4,wave=True)

    def test_records_and_fallback(self):
        gen=torch.Generator().manual_seed(628)
        w=torch.randint(256,(2,3,4,256,32),dtype=torch.uint8,generator=gen)
        m=torch.randint(18,(2,3,4,256,2),dtype=torch.uint8,generator=gen)
        (frame,_,_),mode=projection_weights((w,m,None),True,True)
        self.assertEqual(mode,3)
        for i in range(2):
            self.assertTrue(torch.equal(frame[:,:,i,:16384].reshape(2,3,2,256,32),w[:,:,2*i:2*i+2]))
            self.assertTrue(torch.equal(frame[:,:,i,16384:].reshape(2,3,2,256,2),m[:,:,2*i:2*i+2]))
        m[1,2,2,0,0]=18
        self.assertEqual(projection_weights((w,m,None),False,True)[1],0)
        self.assertEqual(projection_weights((w,m,None),True,True)[1],1)

    def test_byte_rotation(self):
        q=np.arange(16)[:,None,None];r=np.arange(16)[None,:,None];b=np.arange(256)[None,None,:]
        for step in range(18):
            p=(q+256*r)*step
            got=((p+(b^128))&255)|(((((p>>8)+(b^128))&255))<<8)
            expect=(((q*step+b)&255)^128)|((((r*step+b)&255)^128)<<8)
            np.testing.assert_array_equal(got,expect)
