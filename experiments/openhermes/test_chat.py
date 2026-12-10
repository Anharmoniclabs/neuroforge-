"""Offline data-contract tests. Run with unittest discovery."""
import copy
import unittest
from unittest.mock import patch

import chat


class RoleTokenizer:
    """Role markers and EOS deliberately have distinct IDs for mask tests."""
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        result = []
        for msg in messages:
            result += [{"system": 1, "user": 2, "assistant": 3}[msg["role"]]]
            result += [ord(c) for c in msg["content"]] + [4]
        if add_generation_prompt:
            result.append(3)
        return result


def row(prompt, answer):
    return {"conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": answer}]}


class DataTests(unittest.TestCase):
    def test_roles_system_and_multiturn_loss(self):
        source = row("q", "a")
        source["system_prompt"] = "s"
        source["conversations"] += row("u", "b")["conversations"]
        messages = chat.conversation(source)
        ids, labels = chat.encode(RoleTokenizer(), messages, 32)
        self.assertEqual(len(ids), len(labels))
        self.assertEqual([v for v in labels if v >= 0], [ord("a"), 4, ord("b"), 4])
        self.assertEqual(ids[0], 1)
        self.assertIsNone(chat.conversation({"conversations": [{"from": "gpt", "value": "a"}]}))

    def test_whole_turn_budget(self):
        source = row("q", "a")
        source["conversations"] += row("u", "b" * 32)["conversations"]
        ids, labels = chat.encode(RoleTokenizer(), chat.conversation(source), 12)
        self.assertEqual(ids, [2, ord("q"), 4, 3, ord("a"), 4])
        self.assertEqual(labels[-2:], [ord("a"), 4])
        self.assertIsNone(chat.encode(RoleTokenizer(), chat.conversation(source), 5))

    def test_split_before_training_and_prompt_dedup(self):
        records = [row("hello", "hi"), row("HELLO ", "different"),
                   row("next", "sure"), row("third", "ok")]
        train, valid = chat.prepare(RoleTokenizer(), enumerate(records), 2, 1, 64, 41)
        self.assertEqual({r["row"] for r in train+valid}, {0, 2, 3})
        self.assertTrue({r["row"] for r in train}.isdisjoint(r["row"] for r in valid))

    def test_row_api_pagination(self):
        source = row("a question", "an answer")
        def page(offset, size):
            return dict(num_rows_total=34, rows=[
                dict(row_idx=i, row=copy.deepcopy(source),
                     truncated_cells=["conversations"] if i==17 else [])
                for i in range(offset, offset+size)])
        with patch.object(chat, "viewer_page", page):
            items = list(chat.sample_rows(3))
        self.assertEqual({i for i, _ in items}, set(range(34)) - {17})


if __name__ == "__main__":
    unittest.main()
