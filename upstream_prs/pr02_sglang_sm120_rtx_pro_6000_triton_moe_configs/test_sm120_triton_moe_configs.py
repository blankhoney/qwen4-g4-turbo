# SPDX-License-Identifier: Apache-2.0
"""Local JSON schema validator for SM120 RTX PRO 6000 Triton 3.9 FP8 MoE configs."""

import json
import unittest
from pathlib import Path

REQUIRED_KEYS = {
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
}


class TestSm120RtxPro6000TritonMoeConfigs(unittest.TestCase):
    def test_up_and_down_json_schema(self):
        cfg_dir = Path(__file__).resolve().parent / "configs"
        up_p = cfg_dir / "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json"
        dn_p = cfg_dir / "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128]_down.json"
        up = json.loads(up_p.read_text(encoding="utf-8"))
        dn = json.loads(dn_p.read_text(encoding="utf-8"))
        self.assertEqual(set(up.keys()), set(dn.keys()))
        for m_key in up:
            self.assertTrue(m_key.isdigit(), f"Non-integer M key: {m_key}")
            for name, entry in (("up", up[m_key]), ("down", dn[m_key])):
                self.assertTrue(REQUIRED_KEYS.issubset(entry.keys()), f"Missing keys in {name}[{m_key}]")
                self.assertIn(entry["BLOCK_SIZE_K"], (64, 128))
                self.assertIn(entry["num_warps"], (2, 4, 8))
            self.assertEqual(up[m_key]["BLOCK_SIZE_M"], dn[m_key]["BLOCK_SIZE_M"])


if __name__ == "__main__":
    unittest.main()
