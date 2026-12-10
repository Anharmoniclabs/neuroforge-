import openhermes


def row(prompt, reply="ok", source="s"):
    return {
        "conversations": [{"from": "human", "value": prompt}, {"from": "gpt", "value": reply}],
        "source": source,
        "category": None,
    }


def test_format_conversation_chatml_and_rejections():
    turns = row("Hi", "Hello")["conversations"]
    text, reason = openhermes.format_conversation(turns, 100)
    assert text == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
    assert reason is None
    assert openhermes.format_conversation(turns, 5) == (None, "too_long")
    assert openhermes.format_conversation(row("héllo")["conversations"], 100) == (None, "non_ascii")
    assert openhermes.format_conversation(row("héllo")["conversations"], 100, ascii_only=False)[0]
    assert openhermes.format_conversation(turns[:1], 100) == (None, "unusable")
    assert openhermes.format_conversation([{"from": "bot", "value": "x"}], 100) == (None, "unusable")


def test_sample_is_deterministic_disjoint_and_deduplicated():
    rows = [row(f"question number {i}") for i in range(3000)] + [row("question number 7")] * 5
    first = openhermes.sample_rows(rows, 50, 10, seed=1, max_chars=1000)
    again = openhermes.sample_rows(reversed(rows), 50, 10, seed=1, max_chars=1000)
    assert [i["text"] for i in first["train"]] == [i["text"] for i in again["train"]]
    assert len(first["train"]) == 50
    assert len(first["test"]) == 10
    assert not {i["text"] for i in first["train"]} & {i["text"] for i in first["test"]}
    assert first["stats"]["duplicate_prompts"] == 5
    other = openhermes.sample_rows(rows, 50, 10, seed=2, max_chars=1000)
    assert [i["text"] for i in other["train"]] != [i["text"] for i in first["train"]]
