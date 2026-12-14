import unittest
from tools.proxy_variants import review, hip_knee_share


class Audit(unittest.TestCase):
    def test_frozen(self):
        data = review()
        self.assertEqual(data["independently_verified"], 2)
        hiw = [a for c in data["cases"] if c["source"].startswith("hiw_") for a in c["attempts"]]
        self.assertEqual(len(hiw), 140)
        hit = [a for a in hiw if a["physical"]]
        self.assertEqual(len(hit), 9)
        self.assertTrue(
            all("joints_rad" in a["flags"] and 0.42 < a["hip_knee_share"] < 0.45 for a in hit)
        )
        self.assertEqual(sum(a["flags"] == ["joints_rad"] for a in hit), 2)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            hip_knee_share({"by_joint": {"left_knee_joint": {"rms_rad": 0.3}}})
