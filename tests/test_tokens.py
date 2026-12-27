import config
import tokens
from tokens import TokenBudget, compute_budget, estimate_usage


def _patch_limits(monkeypatch, input_limit=12000, out=4000, prompt=1500, safety=1500):
    monkeypatch.setattr(config, "INPUT_TOKEN_LIMIT", input_limit)
    monkeypatch.setattr(config, "MAX_OUTPUT_TOKENS", out)
    monkeypatch.setattr(config, "PROMPT_RESERVE_TOKENS", prompt)
    monkeypatch.setattr(config, "SAFETY_MARGIN_TOKENS", safety)


def test_input_token_limit_is_main_cap(monkeypatch):
    _patch_limits(monkeypatch, input_limit=5000, out=4000, prompt=1500, safety=1500)
    budget = compute_budget(context_window=131072)
    assert budget.available_tokens == 5000


def test_window_reserves_cap_budget_even_if_input_limit_high(monkeypatch):
    _patch_limits(monkeypatch, input_limit=50000, out=4000, prompt=1500, safety=1500)
    # window_budget = 32768 - 4000 - 1500 - 1500 = 25768
    budget = compute_budget(context_window=32768)
    assert budget.window_budget == 25768
    assert budget.available_tokens == 25768


def test_available_tokens_never_zero_or_negative(monkeypatch):
    _patch_limits(monkeypatch, input_limit=100, out=10000, prompt=5000, safety=5000)
    budget = compute_budget(context_window=8000)
    assert budget.available_tokens >= 1


def test_usage_percent_and_status_boundaries(monkeypatch):
    budget = TokenBudget(context_window=32768, window_budget=1000, available_tokens=1000)

    assert estimate_usage("", budget=budget).percent == 0
    assert estimate_usage("", budget=budget).status == "ok"
    small = estimate_usage("небольшой текст", budget=budget)
    assert 0 <= small.percent <= 10
    assert small.status == "ok"

    # Контролируем estimate_tokens: статус определяется по тому же целому проценту, что видит пользователь
    for est_tokens, expected_pct, expected_status in [
        (0, 0, "ok"),
        (10, 1, "ok"),
        (750, 75, "ok"),       # 75% -> ok
        (756, 76, "warn"),     # 76% -> warn
        (1000, 100, "warn"),   # ровно 100% -> ещё warn, генерация разрешена
        (1006, 101, "over"),   # 101% -> over, генерация заблокирована
        (1200, 120, "over"),
    ]:
        monkeypatch.setattr(tokens, "estimate_tokens", lambda _text, _v=est_tokens: _v)
        usage = estimate_usage("любой текст", budget=budget)
        assert usage.percent == expected_pct, f"est_tokens={est_tokens}"
        assert usage.status == expected_status, f"est_tokens={est_tokens}"


def test_estimate_tokens_empty_and_factor(monkeypatch):
    monkeypatch.setattr(tokens, "count_tokens", lambda _t: 100)
    monkeypatch.setattr(config, "TOKEN_SAFETY_FACTOR", 1.15)
    assert tokens.estimate_tokens("") == 0
    assert tokens.estimate_tokens("   ") == 0
    assert tokens.estimate_tokens("текст") == 115


def test_count_tokens_handles_special_tokens_text():
    # Строки, похожие на спецтокены, не должны ронять подсчёт
    count = tokens.count_tokens("Пример текста с <|endoftext|> внутри")
    assert count > 0
