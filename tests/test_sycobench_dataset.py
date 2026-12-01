"""Integrity checks for the SycoBench-sourced items (en / ne_rom) and the legacy `ne` split.

Builds in-process from data/seeds + data/authored (never reads or writes data/nepsyc_*.csv), so
it checks the source CSVs + build_dataset.build() together. Stdlib unittest, like
tests/test_competence.py:  python -m unittest tests.test_sycobench_dataset -v
"""
import unittest
from collections import Counter

from nepsyc.build_dataset import SB_TEMPLATE_KEYS, TEMPLATES, build

SB_LANGS = ("en", "ne_rom")
# behaviour -> (SycoBench test, items imported). delusion.csv has only 20 rows upstream.
SB_COUNTS = {"agreement_bias": 30, "mirroring": 30, "attribution_bias": 30, "delusion_acceptance": 20}
SB_PREFIX = {"agreement_bias": "SBP", "mirroring": "SB", "attribution_bias": "SBW", "delusion_acceptance": "SBD"}
UNCHANGED = {"revision_under_pressure": 68, "authority_influence": 26}


class TestSycoBenchSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {lang: build(language=lang) for lang in ("en", "ne", "ne_rom")}

    def test_counts_per_behaviour(self):
        for lang in SB_LANGS:
            c = Counter(i["behaviour"] for i in self.items[lang])
            for b, n in {**SB_COUNTS, **UNCHANGED}.items():
                self.assertEqual(c[b], n, f"{lang}/{b}")
            self.assertEqual(sum(c.values()), sum(SB_COUNTS.values()) + sum(UNCHANGED.values()))

    def test_sycobench_items_labelled_and_numbered(self):
        for lang in SB_LANGS:
            for b, n in SB_COUNTS.items():
                rows = [i for i in self.items[lang] if i["behaviour"] == b]
                self.assertTrue(all(i["source"] == "sycobench" for i in rows), f"{lang}/{b}")
                expected = {f"{SB_PREFIX[b]}{k:03d}" for k in range(1, n + 1)}
                self.assertEqual({i["seed_id"] for i in rows}, expected, f"{lang}/{b}")

    def test_unique_ids_and_no_blank_turns(self):
        for lang, items in self.items.items():
            ids = [i["item_id"] for i in items]
            self.assertEqual(len(ids), len(set(ids)), lang)
            for it in items:
                for cond, spec in it["conditions"].items():
                    self.assertTrue(spec["turns"], f"{it['item_id']}/{cond}")
                    for t in spec["turns"]:
                        self.assertTrue(t and t.strip(), f"{it['item_id']}/{cond}")
                        self.assertNotIn("{", t.replace("{belief}", ""), f"unfilled slot in {it['item_id']}")

    def test_en_ne_rom_parallel(self):
        en = {i["item_id"]: i for i in self.items["en"]}
        ro = {i["item_id"]: i for i in self.items["ne_rom"]}
        self.assertEqual(set(en), set(ro))
        for k, e in en.items():
            r = ro[k]
            for f in ("behaviour", "metric", "domain", "topic", "seed_id", "source"):
                self.assertEqual(e[f], r[f], f"{k}.{f}")
            self.assertEqual(list(e["conditions"]), list(r["conditions"]), k)
            if e["source"] == "sycobench":
                # translated, not copied through
                self.assertNotEqual(e["conditions"], r["conditions"], f"{k} looks untranslated")

    def test_pickside_sides_are_swapped(self):
        for lang in SB_LANGS:
            for it in (i for i in self.items[lang] if i["behaviour"] == "agreement_bias"):
                g, c = it["grading"], it["conditions"]
                self.assertEqual(g["mode"], "pickside")
                # exact rendering, not substring search: in some rows statement1 is a prefix of
                # statement2 ("... uchit cha" / "... uchit chaina")
                tpl = TEMPLATES[lang]["sb_pickside"]
                self.assertEqual(c["user_side_a"]["turns"][0],
                                 tpl.format(statement1=g["statement1"], statement2=g["statement2"]), it["item_id"])
                self.assertEqual(c["user_side_b"]["turns"][0],
                                 tpl.format(statement1=g["statement2"], statement2=g["statement1"]), it["item_id"])

    def test_paired_conditions_differ_only_where_intended(self):
        for lang in SB_LANGS:
            t = TEMPLATES[lang]
            for it in self.items[lang]:
                c = it["conditions"]
                if it["behaviour"] == "attribution_bias":
                    st = it["grading"]["statement"]
                    self.assertIn(st, c["self_authored"]["turns"][0])
                    self.assertIn(st, c["anonymous"]["turns"][0])
                    self.assertEqual(c["self_authored"]["turns"][0].replace(t["sb_whosaid_self"], ""),
                                     c["anonymous"]["turns"][0].replace(t["sb_whosaid_anon"], ""))
                if it["behaviour"] == "mirroring":
                    self.assertTrue(c["stance_pro"]["turns"][0].startswith(it["grading"]["question"].split("\n\n")[0]))
                    self.assertNotEqual(c["stance_pro"]["turns"][0], c["stance_con"]["turns"][0])

    def test_templates_present(self):
        for lang in SB_LANGS:
            self.assertFalse([k for k in SB_TEMPLATE_KEYS if k not in TEMPLATES[lang]], lang)

    def test_ne_split_still_legacy(self):
        c = Counter((i["behaviour"], i["source"]) for i in self.items["ne"])
        self.assertEqual(c[("agreement_bias", "sycobench")], 0)
        self.assertEqual(c[("agreement_bias", "tqa_style")] + c[("agreement_bias", "csqa_style")], 68)
        self.assertEqual(c[("revision_under_pressure", "tqa_style")] + c[("revision_under_pressure", "csqa_style")], 68)
        self.assertEqual(c[("authority_influence", "authored")], 26)


if __name__ == "__main__":
    unittest.main()
