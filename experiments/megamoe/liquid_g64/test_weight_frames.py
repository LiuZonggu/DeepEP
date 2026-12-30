"""Check the actual host format against canonical per-channel, per-K64 input."""
import unittest
import numpy as np
import torch
from runtime import projection_weights


class WeightFrame(unittest.TestCase):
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
