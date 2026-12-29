"""Ontbrekende instelling aanmaken: alleen country en locale. Draaien: python -m unittest discover tests"""
import unittest
from unittest.mock import patch

from unifi_mcp import server


class Nep:
    def __init__(self):
        self.settings = [{"_id": "1", "key": "ips", "ips_mode": "disabled"}]
        self.aangemaakt = []

    async def legacy_site_name(self, _):
        return "abc"

    async def legacy_get_settings(self, _):
        return self.settings

    async def legacy_create_setting(self, _, key, body):
        self.aangemaakt.append((key, body))
        self.settings.append({"_id": "2", "key": key, **body})

    async def legacy_update_setting(self, _, key, _id, body):
        self.settings = [body if s["key"] == key else s for s in self.settings]


class Test(unittest.IsolatedAsyncioTestCase):
    async def doe(self, nep, key, wijziging, dry_run=False):
        fn = getattr(server.network_update_setting, "fn", server.network_update_setting)
        with patch.object(server, "_get_network_client", return_value=nep):
            return await fn("uuid", key, wijziging, dry_run)

    async def test_aanmaken(self):
        nep = Nep()
        self.assertIn("DRY RUN", await self.doe(nep, "country", '{"code": "528"}', True))
        self.assertEqual(nep.aangemaakt, [])
        self.assertIn("Verified", await self.doe(nep, "country", '{"code": "528"}'))
        self.assertIn("Verified", await self.doe(nep, "locale", '{"timezone": "Europe/Amsterdam"}'))
        self.assertEqual(len(nep.aangemaakt), 2)

    async def test_weigeren(self):
        nep = Nep()
        for key, w in [("usg", '{"x": 1}'), ("country", '{"code": 528}'), ("country", '{"code": "528", "x": 1}'), ("locale", '{"timezone": "a b"}')]:
            self.assertIn("Error", await self.doe(nep, key, w))
        self.assertEqual(nep.aangemaakt, [])

    async def test_bestaande_blijft_wijzigen(self):
        nep = Nep()
        self.assertIn("Verified", await self.doe(nep, "ips", '{"ips_mode": "ips"}'))
        self.assertEqual(nep.aangemaakt, [])


if __name__ == "__main__":
    unittest.main()
