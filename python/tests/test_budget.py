import logging

from agentruntime.budget import RunSpend, run_limit
from agentruntime.usage import Price, price_of


def test_run_limit_takes_a_number_from_the_run():
    assert run_limit({"max_run_usd": 2}, 5.0) == 2.0
    assert run_limit({"max_run_usd": 0.5}, None) == 0.5
    assert run_limit({"max_run_usd": True}, 5.0) == 5.0
    assert run_limit({"max_run_usd": "1"}, None) is None
    assert run_limit({}, 5.0) == 5.0


def test_a_price_kept_under_a_gateways_full_id_and_one_under_the_bare_name_are_found():
    gateway, bare = Price(2, 10), Price(1, 1)
    assert price_of("openai/gpt-6.2-sol", {"openai/gpt-6.2-sol": gateway}) is gateway
    assert price_of("OpenAI/GPT-6.2-sol", {"openai/gpt-6.2-sol": gateway}) is gateway
    assert price_of("xai/grok-9", {"grok-9": bare}) is bare
    assert price_of("xai/grok-9", {"other/grok-9": gateway}) is None


def test_spend_prices_cached_input_and_skips_unpriced_models(caplog):
    spend = RunSpend(1.0, {"gpt": Price(input=10, output=40, cache_read=1)}, {}, owner={})
    spend.add({"model": "openai/gpt", "input_tokens": 1000, "cached_tokens": 500})
    assert round(spend.usd, 6) == 0.0055
    with caplog.at_level(logging.WARNING, logger="agentruntime.budget"):
        spend.add({"model": "local", "input_tokens": 10**9})
        spend.add({"model": "local", "input_tokens": 10**9})
    assert round(spend.usd, 6) == 0.0055
    assert len([r for r in caplog.records if "no price" in r.getMessage()]) == 1
    assert not spend.reached
    spend.add({"model": "gpt", "output_tokens": 25_000})
    assert spend.reached
