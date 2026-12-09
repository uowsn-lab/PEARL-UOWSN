from fractions import Fraction
from unittest import TestCase

from auv_recovery.online_contact import Service, attempts, choose, receive


class OnlineContactCheck(TestCase):
    def test_last_short_page_over_wrap_and_missing(self):
        s = Service(7, 1, 36, 35, 16, 0, 0, False, 0, 0)
        data = bytearray(9)
        data[-1] = 2 << 6
        raw, = attempts(s, 10)
        self.assertEqual(raw.slot, 15)
        self.assertIsNone(receive(s, raw, data))
        self.assertIsNone(choose(s, 10, 15, 100, "online"))
        self.assertIsNone(choose(s, 10, 30, 5, "online"))

    def test_query_really_requires_both_pose_transitions(self):
        s = Service(0, 0, 256, 150, 16, 5, 14, True, 0., 0.)
        _, query = attempts(s, 0)
        self.assertEqual((query.request,query.slot,query.end,query.energy4),(6,13,14,32))
        self.assertIsNone(choose(s, 0, 14, 31, "query"))

    def test_decision_matches_exhaustive_failure_schedules(self):
        s = Service(0, 0, 64, 4, 16, 0, 0, True, .25, .5)
        # Exhaust all schedules along consecutive erasures. A delivered reply terminates.
        def scores(t, energy):
            yield Fraction(0), Fraction(9), None
            for a in attempts(s, t):
                if a.end > 9 or a.energy4 > energy:
                    continue
                loss = Fraction(1,4) if a.mode=="raw" else Fraction(1,2)
                for prob, time, _ in scores(a.end, energy-a.energy4):
                    yield 1-loss+loss*prob, (1-loss)*a.end+loss*time, a.mode
        candidates = list(scores(0,8))
        best = max((p,-t) for p,t,_ in candidates)
        optimal_first = {mode for p,t,mode in candidates if (p,-t)==best}
        self.assertIn(choose(s,0,9,8,"online").mode, optimal_first)
