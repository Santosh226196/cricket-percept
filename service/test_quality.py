import unittest

from quality import attach, summarise


class QualityTest(unittest.TestCase):
    def test_measured_result_names_its_evidence_without_claiming_accuracy(self):
        result = {
            'ok': True,
            'points': [{'t': i / 60} for i in range(20)],
            'players': {
                'batter': [10, 20, 30, 40],
                'batterUnreliable': False,
                'ballReachedBatter': True,
                'contact': {'t': 0.3},
            },
            'warnings': [],
        }
        q = summarise(result)
        self.assertEqual(q['status'], 'measured')
        self.assertEqual(q['confidence'], 'high')
        self.assertIn('timed bat contact', q['evidence'])
        self.assertFalse(q['accuracyClaim'])

    def test_short_track_is_measured_but_not_high_confidence(self):
        result = {
            'ok': True,
            'points': [{'t': i / 60} for i in range(5)],
            'players': {'batter': [10, 20, 30, 40], 'contact': {'t': 0.1}},
            'warnings': [],
        }
        q = summarise(result)
        self.assertEqual(q['status'], 'measured')
        self.assertEqual(q['confidence'], 'medium')
        self.assertTrue(any('short ball track' in item for item in q['limitations']))

    def test_soft_contact_is_not_high_confidence(self):
        result = {
            'ok': True,
            'points': [{'t': i / 60} for i in range(20)],
            'players': {
                'batter': [10, 20, 30, 40],
                'batterUnreliable': False,
                'ballReachedBatter': True,
                'contact': {'t': 0.3, 'kind': 'soft', 'turnDeg': 27.1, 'speedGain': 0.32},
            },
            'warnings': [],
        }
        q = summarise(result)
        self.assertEqual(q['status'], 'measured')
        self.assertEqual(q['confidence'], 'medium')
        self.assertTrue(any('soft contact' in item for item in q['limitations']))

    def test_refusal_is_held_not_measured(self):
        result = {
            'ok': False,
            'reason': 'Batter detection unreliable: camera is at the bowler end, but no person was detected at the far (batter) end.',
            'players': {'batter': None, 'batterUnreliable': True},
            'points': [],
        }
        q = summarise(result)
        self.assertEqual(q['status'], 'held')
        self.assertEqual(q['confidence'], 'low')
        self.assertIn(q['reason'], q['limitations'])
        self.assertFalse(q['accuracyClaim'])

    def test_attach_never_breaks_a_non_dict_result(self):
        self.assertIsNone(attach(None))
        self.assertEqual(attach({'ok': False})['quality']['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
