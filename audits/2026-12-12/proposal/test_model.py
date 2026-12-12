"""CPU contract tests using random tensors only."""
import unittest
import torch
from model import DiscriminativeModel, region_mean, neighborhood, assignment_margin


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.model=DiscriminativeModel(5, width=12, tracks=4, radius=4).double()
        self.x=torch.randn(17,5,dtype=torch.double)
        self.a=torch.tensor([1,15,6])
        self.n=torch.tensor([2,5,8])
        self.c=torch.tensor([[0,1],[2,9],[9,2]])

    def test_group_action(self):
        for landmark in (None, 4):
            orig=self.model(self.x,self.a,self.n,bsj=landmark,contact_pairs=self.c)
            for k in range(17):
                other=self.model(self.x.roll(k,0),(self.a+k)%17,self.n,
                                 bsj=None if landmark is None else (landmark+k)%17,
                                 contact_pairs=(self.c+k)%17)
                for name in orig:
                    expect=orig[name].roll(k,0) if name=='site' else orig[name]
                    torch.testing.assert_close(other[name],expect,atol=1e-10,rtol=1e-10)

    def test_short_rings(self):
        for n in range(1,9):
            z,keep=neighborhood(torch.arange(n)[:,None],4,True)
            for a,m in zip(z,keep):
                self.assertEqual(a[m].flatten().sort().values.tolist(),list(range(n)))

    def test_open_and_wrap(self):
        got=region_mean(self.x,self.a,self.n)
        torch.testing.assert_close(got[1],self.x[torch.tensor([15,16,0,1,2])].mean(0))
        with self.assertRaises(ValueError):
            region_mean(self.x,self.a,self.n,circular=False)
        _,valid=neighborhood(self.x,4,False)
        self.assertEqual(valid[0].sum().item(),5)
        with self.assertRaises(ValueError):
            self.model(self.x,self.a,self.n,circular=False,bsj=1)

    def test_assignment(self):
        s=torch.randn(3,4,dtype=torch.double)
        value=assignment_margin(s,0,1,0,2)
        t=s+torch.randn(1,4,dtype=s.dtype)+torch.randn(3,1,dtype=s.dtype)
        torch.testing.assert_close(assignment_margin(t,0,1,0,2),value)
        torch.testing.assert_close(assignment_margin(t,1,0,0,2),-value)

    def test_contacts_and_gradients(self):
        out=self.model(self.x,self.a,self.n,bsj=0,contact_pairs=self.c)
        torch.testing.assert_close(out['contact'][1],out['contact'][2])
        self.assertEqual(out['site'].shape,(17,3))
        sum(v.square().mean() for v in out.values()).backward()
        for param in self.model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

if __name__=='__main__':
    unittest.main()
