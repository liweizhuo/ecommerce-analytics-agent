import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import pytest
from analytics import load_data
from comment_evidence import retrieve, summarize, validate_summary
from llm_runtime import ModelError, Settings, UsageStore, read_policy


@pytest.fixture(scope="module")
def data():
    o, _, _ = load_data()
    return o, {
        "start": str(o.purchased_at.min().date()),
        "end": str(o.purchased_at.max().date()),
        "state": "全部",
        "category": "全部",
        "min_orders": 100,
    }


def test_retrieve_scope_and_count(data):
    o, scope = data
    e = retrieve(o, dict(scope, state="SP"), sample_size=8)
    expected = o[o.customer_state.eq("SP") & o.valid_review.fillna(False) & o.review_score.le(2)]
    text = expected.review_comment_title.fillna("").str.strip() + expected.review_comment_message.fillna("").str.strip()
    assert e["matched_orders"] == int(text.str.len().gt(0).sum())
    assert e["sample_count"] == 8 and all(len(x["text"]) <= 300 for x in e["rows"])
    assert e == retrieve(o, dict(scope, state="SP"), sample_size=8)


def test_keyword_and_seller(data):
    o, scope = data
    e = retrieve(o, scope, keyword="[not-a-regex]")
    assert e["matched_orders"] == 0
    seller = o.single_seller_id.dropna().iloc[0]
    e = retrieve(o, scope, seller=seller)
    ids = {x["order_id"] for x in e["rows"]}
    assert ids <= set(o.loc[o.single_seller_id.eq(seller) & o.seller_count.eq(1), "order_id"])


def test_invalid_citations():
    rows = [{"ref": "E1", "text": "Produto quebrado"}]
    good = {"themes": [{"label": "破损", "evidence": [{"ref": "E1", "quote": "quebrado"}]}]}
    assert validate_summary(good, rows) == good
    for ref, quote in [("E9", "quebrado"), ("E1", "not present"), ("E1", "")]:
        with pytest.raises(ValueError):
            validate_summary({"themes": [{"label": "破损", "evidence": [{"ref": ref, "quote": quote}]}]}, rows)


def test_single_call_and_cache(data, tmp_path):
    e = retrieve(*data, sample_size=4)
    store = UsageStore(tmp_path / "usage.sqlite")
    calls = []

    class Client:
        def call(self, messages, job, phase):
            calls.append(messages)
            assert phase == "answer"
            payload = json.loads(messages[1]["content"])
            assert all(set(x) == {"ref", "text"} for x in payload["samples"])
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "themes": [
                                        {
                                            "label": "样本诉求",
                                            "evidence": [{"ref": "E1", "quote": e["rows"][0]["text"][:10]}],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }

    kwargs = dict(
        settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
        policy=read_policy(),
        store=store,
        client=Client(),
    )
    a = summarize(e, **kwargs)
    b = summarize(e, **kwargs)
    assert len(calls) == 1 and not a["cache_hit"] and b["cache_hit"]


def test_no_text_no_api(data):
    e = retrieve(*data, keyword="definitely-no-matching-comment-xyz")
    assert summarize(e)["tokens"] == 0


def test_invalid_summary_stops(data, tmp_path):
    class Client:
        def call(self, *args):
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"themes":[{"label":"假引用","evidence":[{"ref":"E99","quote":"fake"}]}]}'
                        }
                    }
                ]
            }

    with pytest.raises(ModelError):
        summarize(
            retrieve(*data),
            settings=Settings("fake", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "x.sqlite"),
            client=Client(),
        )


def test_validation_failure_records_reason_without_secrets(data, tmp_path, monkeypatch):
    import comment_evidence as module

    class Client:
        def call(self, *args):
            return {
                "choices": [
                    {"message": {"content": '{"themes":[{"label":"少件","evidence":[{"ref":"E99","quote":"fake"}]}]}'}}
                ]
            }

    monkeypatch.setattr(module, "ROOT", tmp_path)
    with pytest.raises(ModelError):
        summarize(
            retrieve(*data),
            settings=Settings("PRIVATE_TEST_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            store=UsageStore(tmp_path / "x.sqlite"),
            client=Client(),
        )
    logs = list((tmp_path / "logs/llm_validation").glob("*.json"))
    assert len(logs) == 1
    text = logs[0].read_text(encoding="utf-8")
    assert "PRIVATE_TEST_KEY" not in text and "validation_error" in text and "E99" in text
