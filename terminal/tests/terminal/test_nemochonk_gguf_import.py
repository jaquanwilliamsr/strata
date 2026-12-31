"""`strata models import --plan` of a NemoChonk GGUF (#10327, lifted for the loaded quants): the ncx engine dequantizes the IQ2..IQ4 family,
Q8_0 and the Q4_K family, so those community GGUFs (Unsloth UD builds included) import as nemochonk; the rest (MXFP4_MOE, Q3_K, unknown files)
are still rejected cleanly with `nemochonk_gguf_unsupported`."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import models, nemochonk_family as F

NEMOCHONK_MERGES = 532_391


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _string_array(count: int, element: str = "a b") -> bytes:
    return struct.pack("<IQ", 8, count) + _string(element) * count


def make_gguf(*, architecture: str = "nemochonk", tokens: int = 1, merges: int = 1, pre: str | None = "tekken", expert_type: int = 12, tokenizer_model: str = "gpt2") -> bytes:
    """A GGUF v3 shard: the metadata, one expert tensor (Q4_K = 256 elements, 144 bytes; type 12) and its payload."""
    pairs = [("general.architecture", 8, _string(architecture)), ("tokenizer.ggml.model", 8, _string(tokenizer_model)),
             ("tokenizer.ggml.tokens", 9, _string_array(tokens, "t")), ("tokenizer.ggml.merges", 9, _string_array(merges))]
    if pre:
        pairs.append(("tokenizer.ggml.pre", 8, _string(pre)))
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, len(pairs)) +
              b"".join(_string(key) + struct.pack("<I", kind) + value for key, kind, value in pairs))
    geom = {12: (256, 144), 8: (32, 34), 42: (64, 18)}
    elements, payload = geom[expert_type]
    header += _string("blk.0.ffn_gate_exps.weight") + struct.pack("<IQIQ", 1, elements, expert_type, 0)
    return header + b"\x00" * (-len(header) % 32) + b"\x00" * payload


class Import(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def test_unsloth_ud_quants_import_as_nemochonk(self):
        for fname, want in (("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "UD-IQ2_XXS"),
                            ("NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf", "UD-IQ3_XXS"),
                            ("NemoChonk-Nano-95B-A7B-Preview-UD-IQ4_XS.gguf", "UD-IQ4_XS"),
                            ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf", "UD-Q4_K_XL")):
            p = self.write(fname, make_gguf(tokens=131_072, merges=NEMOCHONK_MERGES))
            plan = models.plan_import(str(p))
            sel = plan["candidate_selection"]
            self.assertEqual((sel["family"], sel["model"], sel["basis"]), ("nemochonk", want, "nemochonk_community_gguf"), fname)
            self.assertEqual(plan["file_set_status"], "plausible", fname)
            self.assertEqual(plan["metadata"]["architecture"], "nemochonk")
            self.assertNotIn("nemochonk_gguf_unsupported", plan["issues"], fname)

    def test_iq_family_and_q8_import_and_unsupported_quants_stay_refused(self):
        for fname, etype, want in (
            ("NemoChonk-Nano-95B-A7B-IQ2_XS.gguf", 12, True),
            ("NemoChonk-Nano-95B-A7B-Q8_0.gguf", 8, True),
            ("NemoChonk-MXFP4_MOE.gguf", 42, False),
            ("NemoChonk-Nano-95B-A7B-Q3_K_M.gguf", 12, False),
            ("nemochonk-mine.gguf", 12, False),
        ):
            p = self.write(fname, make_gguf(tokens=262_144, merges=NEMOCHONK_MERGES, expert_type=etype))
            plan = models.plan_import(str(p))
            if want:
                self.assertIsNotNone(plan["candidate_selection"], fname)
            else:
                self.assertIsNone(plan["candidate_selection"], fname)
                self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"], fname)
                self.assertIn(F.GGUF_UNSUPPORTED_WORDS, plan["plain_issues"], fname)

    def test_a_folder_with_an_unsupported_nemochonk_gguf_is_rejected(self):
        self.write("NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf", make_gguf(expert_type=42))
        plan = models.plan_import(str(self.dir))
        self.assertIsNone(plan["candidate_selection"])
        self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"])

    def test_other_architectures_are_still_refused(self):
        p = self.write("x-Q4_K_M.gguf", make_gguf(architecture="llama"))
        plan = models.plan_import(str(p))
        self.assertIsNone(plan["candidate_selection"])
        self.assertTrue(plan["issues"])

    def test_a_tokenizer_that_is_not_bpe_is_refused(self):
        p = self.write("NemoChonk-Q4_K_M.gguf", make_gguf(tokenizer_model="llama"))
        self.assertIn("unsupported_or_incomplete_tokenizer_metadata", models.plan_import(str(p))["issues"])


if __name__ == "__main__":
    unittest.main()
