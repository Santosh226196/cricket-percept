import unittest

from machines import PassiveMachine, SerialRelayMachine, make_machine


class FakePort:
    def __init__(self, fail=False):
        self.written, self.fail = [], fail

    def write(self, data):
        if self.fail:
            raise OSError('unplugged')
        self.written.append(data.decode('ascii'))

    def flush(self):
        pass


class MachineTests(unittest.TestCase):
    def test_default_is_passive(self):
        m = make_machine('passive')
        self.assertIsInstance(m, PassiveMachine)
        self.assertTrue(m.ready())
        m.fire(); m.stop()

    def test_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            make_machine('turbo')

    def test_serial_sends_pulse_and_release(self):
        port = FakePort()
        m = SerialRelayMachine('/dev/fake', pulse_ms=150, opener=lambda *a, **k: port)
        self.assertTrue(m.ready())
        m.fire(); m.stop()
        self.assertEqual(port.written, ['F150;', 'X;'])

    def test_serial_that_cannot_open_never_fires(self):
        def broken(*a, **k):
            raise OSError('no such port')
        m = SerialRelayMachine('/dev/none', opener=broken)
        self.assertFalse(m.ready())
        self.assertIn('/dev/none', m.error)
        m.fire()   # must not raise

    def test_write_failure_marks_not_ready(self):
        m = SerialRelayMachine('/dev/fake', opener=lambda *a, **k: FakePort(fail=True))
        m.fire()
        self.assertFalse(m.ready())
        self.assertIn('unplugged', m.error)


if __name__ == '__main__':
    unittest.main()
