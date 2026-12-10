import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import corpus


def rows():
    return [(i, {"conversations":[{"from":"human", "value":f"Can you explain number {i}?"},
                                  {"from":"gpt", "value":"I can count. " * 45 + str(i)}]}) for i in range(8)]


class CorpusTests(unittest.TestCase):
    def test_split_and_duplicate(self):
        pairs = rows()
        train, valid = corpus.split_rows([pairs[0], pairs[0], *pairs[1:]], 5, 3, 41)
        self.assertEqual(len({r["row"] for r in train+valid}), 8)
        self.assertFalse({r["row"] for r in train} & {r["row"] for r in valid})

    def test_roles(self):
        data = rows()[0][1]
        data["system_prompt"] = "help"
        self.assertEqual([m["role"] for m in corpus.conversation(data)], ["system","user","assistant"])
        self.assertIsNone(corpus.conversation({"conversations":[{"from":"gpt","value":"bad"}]}))


class TrainingTests(unittest.TestCase):
    def test_causal_attentions_and_byte_coverage(self):
        import torch
        from chat import ScratchLM
        tok = corpus.fit_tokenizer(corpus.split_rows(rows(), 4, 2, 9)[0])
        text = "unseen 🦊 <assistant>"
        self.assertEqual(tok.decode(tok.encode(text).ids), text)
        ids, mask = corpus.encode(tok, [{"role":"user","content":"hello"},{"role":"assistant","content":"ok"}])
        self.assertEqual([x for x, m in zip(ids, mask) if m], tok.encode("ok").ids + [corpus.role_ids(tok)["end"]])
        model = ScratchLM(tok.get_vocab_size()+5).eval()
        x = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            left = model(x)
            x[0, 2:] = 0
            torch.testing.assert_close(left[:, :2], model(x)[:, :2])

    def test_resume_matches_uninterrupted_and_reloads(self):
        import torch
        import chat
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as work, patch.object(chat, "sample_rows", lambda seed: iter(rows())), contextlib.redirect_stdout(io.StringIO()):
            paths = [Path(work)/"one", Path(work)/"two"]
            for run, steps in zip(paths, [4, 2]):
                chat.train(SimpleNamespace(run=run, steps=steps, examples=5, heldout=3, seed=1, resume=False))
            # A downloaded artifact omits raw source text. Resume rebuilds and verifies the split.
            (paths[1]/"splits.json").unlink()
            chat.train(SimpleNamespace(run=paths[1], steps=2, examples=None, heldout=None, seed=None, resume=True))
            s1, tok, m1 = chat.load_state(paths[0])
            s2, _, m2 = chat.load_state(paths[1])
            self.assertEqual(s1["step"], s2["step"])
            for key, v in m1.state_dict().items():
                torch.testing.assert_close(v, m2.state_dict()[key], atol=0, rtol=0)
            self.assertEqual(json.loads((paths[0]/"report.json").read_text())["greedy_reply"],
                             chat.generate(m1, tok, [{"role":"user","content":chat.PROBE}]))


if __name__ == "__main__":
    unittest.main()
