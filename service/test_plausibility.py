"""Server plausibility gate: a measured zero time is evidence, not absence."""
import unittest

from plausibility import evaluate


class ContactTimeTest(unittest.TestCase):
    def test_contact_at_zero_is_not_replaced_by_later_swing_time(self):
        pts = [{'t': 0.0, 'u': 100, 'v': 100},
               {'t': 0.1, 'u': 100, 'v': 100},
               {'t': 0.2, 'u': 100, 'v': 100}]
        ball = {
            'players': {'contact': {'t': 0.0}, 'swingT': 0.2},
            'points': pts,
        }
        # The old `contact.get('t') or b.get('contactT') or swing_t` treated a
        # measured hit at t=0 as missing and fell through to 0.2 s, inventing
        # one pre-contact point and a different verdict.
        out = evaluate(ball, warnings=[])
        self.assertEqual(out['preContactCount'], 0)
        # The later swing time would have produced 1: a different verdict.
        self.assertTrue(out['noPreContactEvidence'])


if __name__ == '__main__':
    unittest.main()
