import itertools
import unittest

from auv_recovery.guided_pickup import (grant_window, page, projected_frame, projection_positions,
                                        read_projection, read_window, request_frame)
from auv_recovery.cumulative_checkpoint import decode


class GuidedFrames(unittest.TestCase):
    def test_complete_projection_including_missing_and_leading_zeros(self):
        for n in range(1, 8):
            for values in itertools.product(range(3), repeat=n):
                body = projected_frame(values)
                self.assertEqual(list(values),read_projection(body,n))
                self.assertIn((body[0]<<2)|3,(3,7))

    def test_small_requests_only_overinclude(self):
        mask = [int(i%3 != 1) for i in range(35)]
        for width in range(1, 7):
            indices = projection_positions(request_frame(mask, 45)[:width], len(mask))
            self.assertTrue(all(i in indices for i,b in enumerate(mask) if b))
            if width == 6:
                self.assertEqual(indices,[i for i,b in enumerate(mask) if b])

    def test_grants_obey_deadline(self):
        for first in range(4,105,5):
            for last in range(first,106):
                decoded,end = read_window(grant_window(first,last))
                self.assertEqual(decoded,first)
                self.assertEqual(end,min(first+20,last-(last-first)%5))

    def test_ordinary_frame_and_projection_have_distinct_tags(self):
        for vals in ((0,)*25, (1,)*24, (0,1,2)*10):
            p = page(35, vals, [0]*len(vals), 12)
            self.assertNotEqual(p[0]&3,3)
            i, vs = decode(35,p)
            self.assertEqual(vs,vals[i:i+len(vs)])
