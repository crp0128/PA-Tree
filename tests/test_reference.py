import unittest
import itertools
import numpy as np
from pa_tree import features, teacher_bins, teacher_grid, train, forward
from pa_tree.train import initialize, gradient
from pa_tree.inference import solve


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(0,32,2)[::-1]
        self.p = np.arange(1,33,dtype=float)
        self.p /= self.p.sum()
        self.y = teacher_bins(self.ids,self.p)[None]
        row = features(self.ids,-np.arange(16),[],[],[],32,.25,1.)
        self.x = [v[None] for v in row[:3]]

    def test_intervals_and_grid(self):
        np.testing.assert_allclose(self.y[0,1::2],self.p[self.ids[::-1]])
        self.assertEqual(self.y[0,0],0)
        grid = teacher_grid(self.y,self.y)
        self.assertTrue((grid>=0).any())
        self.assertLessEqual(grid.max(),1)

    def test_training(self):
        model = initialize()
        weights = np.ones(1)
        first = gradient(model,self.x,self.y,weights)[0]
        model = train([tuple(a[0] for a in self.x)],self.y)
        end,grad = gradient(model,self.x,self.y,weights)
        self.assertLess(end,first)
        self.assertEqual(forward(model,self.x)[0][0,0],0.)
        for key,par in model.items():
            i = np.unravel_index(np.argmax(abs(grad[key])),par.shape)
            old = par[i]
            par[i] = old+1e-5
            plus = gradient(model,self.x,self.y,weights)[0]
            par[i] = old-1e-5
            minus = gradient(model,self.x,self.y,weights)[0]
            par[i] = old
            self.assertAlmostEqual((plus-minus)/2e-5,grad[key][i],places=6)

    def test_tree(self):
        ids = np.tile(np.arange(16),(7,1))
        rng = np.random.default_rng(4)
        for _ in range(10):
            edges = rng.random((3,7,16))
            top = rng.random(7)
            for n in range(1,8):
                paths = solve(ids,top,edges,n,(1,))
                self.assertTrue(all(1 not in p[:-1] for p in paths))
                self.assertEqual(len({p[:i+1] for p in paths for i in range(len(p))}),n)
                self.assertLessEqual(len(paths),3)
            # Compare with every width-two or depth-two solution.
            def value(path):
                r = path[0]
                w = edges[0,0,r]
                prior = top[0]
                if len(path)==2:
                    w *= 1.3*edges[min(r,2),1,path[1]]
                    prior *= top[1]
                return w + (.5*max(0,prior-w) if not any(path) else 0)
            pairs = [((r,),(s,)) for r,s in itertools.combinations(range(16),2)]
            pairs += [((r,),(r,s)) for r,s in itertools.product(range(16),repeat=2)]
            paths = solve(ids,top,edges,2)
            actual = {p[:i+1] for p in paths for i in range(len(p))}
            self.assertAlmostEqual(sum(map(value,actual)),max(sum(map(value,a)) for a in pairs))
