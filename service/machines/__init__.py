"""Bowling machine adapters. Pick one with MACHINE=passive|serial.

Every adapter has the same three calls used by main.py:
  fire()   ask the machine for one delivery
  ready()  True when a delivery can be requested
  stop()   release the feed at once (the machine's own emergency stop stays the
           real safety device; this is never a substitute for it)

passive (default): nothing is connected. The operator presses the machine's
own remote, and the service only records.

serial: a relay board (Arduino/ESP32 with your own firmware) that closes the
machine remote's feed button. Protocol, ASCII over serial:
  F<ms>;  close the relay for <ms> milliseconds (one feed pulse)
  X;      open the relay now
"""
import os


class PassiveMachine:
    error = ''

    def fire(self):
        pass

    def ready(self):
        return True

    def stop(self):
        pass


class SerialRelayMachine:
    def __init__(self, port, pulse_ms=200, baud=9600, opener=None):
        self.port, self.pulse_ms = port, int(pulse_ms)
        self.error = ''
        self.conn = None
        try:
            if opener is None:
                import serial  # pyserial
                opener = serial.Serial
            self.conn = opener(port, baud, timeout=1)
        except Exception as exc:                       # noqa: BLE001 - report, never crash
            self.error = f'cannot open {port}: {exc}'

    def _send(self, text):
        if self.conn is None:
            return False
        try:
            self.conn.write(text.encode('ascii'))
            self.conn.flush()
            return True
        except Exception as exc:                       # noqa: BLE001
            self.error = f'serial write failed: {exc}'
            return False

    def fire(self):
        self._send(f'F{self.pulse_ms};')

    def ready(self):
        return self.conn is not None and not self.error

    def stop(self):
        self._send('X;')


def make_machine(kind=None):
    """Build the adapter from MACHINE, SERIAL_PORT and PULSE_MS.

    A serial machine that cannot be opened still starts the service, but
    reports ready() False and the reason in .error, so it never fires blindly.
    """
    kind = (kind or os.getenv('MACHINE', 'passive')).strip().lower()
    if kind == 'passive':
        return PassiveMachine()
    if kind == 'serial':
        return SerialRelayMachine(os.getenv('SERIAL_PORT', '/dev/ttyUSB0'),
                                  pulse_ms=os.getenv('PULSE_MS', '200'))
    raise ValueError(f'unknown MACHINE={kind!r}: use passive or serial')
