"""The browser module (SPEC §37) over a scripted browser; the conformance cases cover the rest."""

import pytest

import agentruntime.browser as browser_mod
from agentruntime.browser import (
    BROWSER_HAND_OVER,
    BROWSER_OPEN,
    BrowserError,
    PageView,
    browser_error,
    browser_module,
    format_action,
    format_view,
)
from agentruntime.citations import SourceCollector
from agentruntime.host import ToolRequest
from agentruntime.mcp import McpNetwork

PAGE = PageView("https://shop.example/", "Shop", '- link "Flour" [ref=e2]')


async def resolve(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


NETWORK = McpNetwork(resolve=resolve, proxy_for=lambda url: None)


def request() -> ToolRequest:
    return ToolRequest(configurable={}, store=None, sources=SourceCollector(), effort="thinking")


class Scripted:
    """Answers each method with what the test set for it; an exception is raised."""

    def __init__(self, **answers):
        self.answers = answers
        self.calls: list = []

    def __getattr__(self, name):
        async def call(*args):
            self.calls.append((name, *args))
            answer = self.answers.get(name, PAGE)
            if isinstance(answer, Exception):
                raise answer
            return answer

        return call


def tools(driver, **options):
    built = browser_module(driver, network=NETWORK, **options).build(request())
    return {tool.name: tool for tool in built}


def test_a_browser_function_decides_per_request():
    assert browser_module(lambda req: None).build(request()) == []
    driver = Scripted()
    built = browser_module(lambda req: driver, handover=False).build(request())
    assert BROWSER_OPEN in [t.name for t in built] and BROWSER_HAND_OVER not in [
        t.name for t in built
    ]
    module = browser_module(driver)
    assert module.external and module.policy.pausing == frozenset({BROWSER_HAND_OVER})
    assert browser_module(driver, sites=object()).policy.pausing == frozenset(
        {BROWSER_OPEN, BROWSER_HAND_OVER}
    )
    assert module.labels[BROWSER_OPEN]({"url": "https://www.shop.example/x"}) == (
        "Opening shop.example"
    )
    assert module.labels[BROWSER_OPEN](None) == "Opening a page"


def test_views_and_errors_as_text():
    assert format_view(PageView("https://a.example/", "", "")) == (
        "Address: https://a.example/\n\nThe page shows nothing readable."
    )
    assert format_view(PAGE, -5) == format_view(PAGE)
    assert format_view(PAGE, 500) == "There is no more of this page."
    assert format_action(PAGE) == format_view(PAGE)
    assert browser_error(RuntimeError("boom"), True) == "The browser could not do that: boom."
    assert browser_error(BrowserError("gone"), True).startswith("That element is not on the page")


async def test_a_driver_that_fails_answers_with_text():
    failing = Scripted(
        open=RuntimeError("the page took too long"),
        view=BrowserError("failed", "the browser has gone"),
        click=BrowserError("no_page"),
    )
    built = tools(failing)
    assert await built["browser_open"].ainvoke({"url": "https://shop.example/"}) == (
        "The browser could not do that: the page took too long."
    )
    assert await built["browser_read"].ainvoke({}) == (
        "The browser could not do that: the browser has gone."
    )
    assert (await built["browser_click"].ainvoke({"ref": "e2"})).startswith("There is no open page")
    assert await built["browser_hand_over"].ainvoke({"reason": "Sign in"}) == (
        "The browser could not be shown to the owner: the browser has gone."
    )
    assert await tools(Scripted(), page_chars=10)["browser_select"].ainvoke(
        {"ref": "e1", "option": "x" * 4001}
    ) == ("That is too long to type: at most 4000 characters.")


@pytest.mark.parametrize(
    "answers, reply, expected",
    [
        ({"show": BrowserError("failed", "no screen")}, True, "could not be shown to the owner"),
        ({"hide": None}, True, "The owner handed the browser back with no page open."),
        ({"hide": RuntimeError("it closed")}, True, "The browser could not do that: it closed."),
        ({}, {"accepted": True}, "The owner has handed the browser back.\n\nTitle: Shop"),
        ({}, "yes", "The owner did not take over the browser."),
    ],
)
async def test_hand_over_answers(monkeypatch, answers, reply, expected):
    asked = []
    monkeypatch.setattr(browser_mod, "interrupt", lambda value: asked.append(value) or reply)
    driver = Scripted(**answers)
    result = await tools(driver)["browser_hand_over"].ainvoke({"reason": "x" * 400})
    assert expected in result
    if "show" not in answers:
        assert asked[0]["reason"] == "x" * 300 and asked[0]["site"] == "shop.example"
        assert [c[0] for c in driver.calls] == ["view", "show", "hide"]
