import asyncio
import unittest

from remote import RemoteHub, normalize_code, normalize_role


class FakeSocket:
    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    async def send_json(self, message):
        if self.fail:
            raise RuntimeError("closed")
        self.sent.append(message)


class RemoteHubTests(unittest.TestCase):
    def test_codes_and_roles_are_normalised(self):
        self.assertEqual(normalize_code(" ab-12 xyz "), "AB12XYZ")
        self.assertEqual(normalize_code(""), "LIVE")
        self.assertEqual(normalize_role("MOBILE"), "mobile")
        self.assertEqual(normalize_role("tablet"), "laptop")

    def test_video_is_forwarded_only_to_the_laptop(self):
        hub = RemoteHub()
        laptop = FakeSocket()
        phone = FakeSocket()
        hub.join("AB12", "laptop", laptop)
        hub.join("AB12", "mobile", phone)
        asyncio.run(hub.broadcast("AB12", {"type": "video", "data": "abc"}, roles={"laptop"}))
        self.assertEqual(len(laptop.sent), 1)
        self.assertEqual(laptop.sent[0]["type"], "video")
        self.assertEqual(phone.sent, [])

    def test_room_counts_and_leave(self):
        hub = RemoteHub()
        laptop = FakeSocket()
        phone = FakeSocket()
        hub.join("ROOM", "laptop", laptop)
        hub.join("ROOM", "mobile", phone)
        self.assertEqual(hub.counts("ROOM"), {"laptop": 1, "mobile": 1})
        hub.leave("ROOM", phone)
        self.assertEqual(hub.counts("ROOM"), {"laptop": 1, "mobile": 0})

    def test_two_match_centres_stay_in_separate_rooms(self):
        hub = RemoteHub()
        lap_a, phone_a, lap_b = FakeSocket(), FakeSocket(), FakeSocket()
        hub.join("MATCHA", "laptop", lap_a)
        hub.join("MATCHA", "mobile", phone_a)
        hub.join("MATCHB", "laptop", lap_b)
        self.assertEqual(hub.counts("MATCHA"), {"laptop": 1, "mobile": 1})
        self.assertEqual(hub.counts("MATCHB"), {"laptop": 1, "mobile": 0})
        asyncio.run(hub.broadcast("MATCHA", {"type": "video"}, roles={"laptop"}))
        self.assertEqual(len(lap_a.sent), 1)
        self.assertEqual(phone_a.sent, [])
        self.assertEqual(lap_b.sent, [])

    def test_dead_sockets_are_removed_after_a_failed_send(self):
        hub = RemoteHub()
        laptop = FakeSocket(fail=True)
        hub.join("DEAD", "laptop", laptop)
        removed = asyncio.run(hub.broadcast("DEAD", {"type": "status"}))
        self.assertEqual(removed, 1)
        self.assertEqual(hub.count("DEAD"), 0)


if __name__ == "__main__":
    unittest.main()
