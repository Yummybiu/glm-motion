"""Synthetic signals only."""
import unittest
from PIL import Image
from window_signals import gray_change, rgb_change, query_scores


class SignalTests(unittest.TestCase):
    def test_gray_change(self):
        ims = [Image.new("RGB", (60,33), (n,n,n)) for n in (10,10,210,20)]
        self.assertEqual(gray_change(ims), [0.,0.,200.,190.])
        with self.assertRaises(ValueError):
            gray_change([])

    def test_cosine_change(self):
        x = [[1,0],[3,0],[0,2],[0,-2]]
        self.assertEqual(rgb_change(x), [0.,0.,1.,2.])
        for bad in [[],[[0,0]],[[0,float("inf")]]]:
            with self.assertRaises(ValueError):
                rgb_change(bad)

    def test_verify_four_frames_per_archive_window(self):
        uids = tuple("abcd")
        times = dict.fromkeys(uids, (0,1,2))
        features = dict.fromkeys(uids, [[1,0],[0,1],[-1,0]])
        check = dict.fromkeys(uids, [((0,1,1,2),0.)]*8)
        self.assertEqual(query_scores(uids,times,features,[1,0],check)['a'], [1.,0.,-1.])
        for changed in [dict(check, d=[((0,0,1,2),0.)]*8),
                        dict(check, a=[((0,1,1,-1),0.)]*8),
                        dict(check, a=[((0,1,1,2),float('nan'))]*8),
                        dict(check, a=check['a'][:7])]:
            with self.assertRaises(ValueError):
                query_scores(uids,times,features,[1,0],changed)
        with self.assertRaises(ValueError):
            query_scores(uids,times,{'a':features['a']},[1,0],check)


if __name__ == "__main__":
    unittest.main()
