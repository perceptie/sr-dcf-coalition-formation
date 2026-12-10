"""Idempotent 16-byte task-site CAS word."""
import struct


class SiteWord:
    layout = struct.Struct('<iIIB3x')
    def __init__(self):
        self.data = bytearray(self.layout.pack(-1, 0, 0, 0))

    def read(self):
        return self.layout.unpack(self.data)

    def write(self, c, epoch, until, committed):
        self.layout.pack_into(self.data, 0, c, epoch, until, committed)

    def request(self, t, p, until):
        c, epoch, expiry, committed = self.read()
        if t >= until or (c < 0 and committed):
            return 'denied'
        if c >= 0 and t < expiry:
            if (c, epoch, expiry) == (p.c, p.epoch, until):
                return 'duplicate'
            return 'denied'
        self.write(p.c, p.epoch, until, 0)
        return 'granted'

    def commit(self, t, p):
        c, epoch, expiry, _ = self.read()
        if (c, epoch) != (p.c, p.epoch) or t >= expiry:
            return False
        self.write(c, epoch, expiry, 1)
        return True

    def finish(self):
        # The workpiece itself has physically finished. Permanent terminal bit.
        self.write(-1, 0, 0, 1)
