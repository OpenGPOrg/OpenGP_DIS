import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordinator import activation_links


def stage(prev, node, following):
    return SimpleNamespace(node_id=node, prev_node_id=prev, next_node_id=following,
                           is_head=node == "head", is_tail=node == "tail")


def capability(host):
    return {"activation_codec": "split-zstd-crc32-v1", "activation_host": host}


class ActivationLinksTest(unittest.TestCase):
    def test_direction_and_colocation(self):
        caps = {"head": capability("a"), "middle": capability("a"), "tail": capability("b")}
        head = activation_links(stage("tail", "head", "middle"), caps)
        middle = activation_links(stage("head", "middle", "tail"), caps)
        tail = activation_links(stage("middle", "tail", "head"), caps)
        self.assertEqual(head, {"compressed_sender": "", "compressed_receiver": ""})
        self.assertEqual(middle, {"compressed_sender": "", "compressed_receiver": "tail"})
        self.assertEqual(tail, {"compressed_sender": "middle", "compressed_receiver": ""})

    def test_replacement_and_legacy(self):
        caps = {"head": capability("a"), "tail": capability("b")}
        head = stage("tail", "head", "tail")
        self.assertEqual(activation_links(head, caps)["compressed_receiver"], "tail")
        for replacement in ({}, capability("a"), capability(""),
                            {"activation_host": "c", "activation_codec": "other"}):
            caps["tail"] = replacement
            self.assertEqual(activation_links(head, caps)["compressed_receiver"], "")
        self.assertEqual(activation_links(head, {})["compressed_receiver"], "")
