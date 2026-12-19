import pytest

from agentruntime.code import (
    CRASHED,
    EXITED,
    LANGUAGES,
    NO_OUTPUT,
    TIMEOUT,
    CodeLimits,
    CodeResult,
    checked,
    checked_files,
    code_module,
    create_run_code_tool,
    format_result,
    format_seconds,
    run_code_label,
)
from agentruntime.host import ToolRequest
from agentruntime.modules import ModularTools

LIMITS = CodeLimits()


class RecordingSandbox:
    def __init__(self, result: CodeResult | None = None):
        self.result = result or CodeResult(EXITED, 0, "4\n")
        self.runs: list = []
        self.files: list = []

    async def run(self, language, code, limits, files=None):
        self.runs.append((language, code, limits))
        self.files.append(files)
        return self.result


class TestFormatResult:
    def test_stdout_alone(self):
        assert format_result(CodeResult(EXITED, 0, "a\nb\n"), LIMITS) == "a\nb"

    def test_nothing_printed(self):
        assert format_result(CodeResult(EXITED, 0, " \n\t\r\n"), LIMITS) == NO_OUTPUT

    def test_stderr_goes_under_its_heading(self):
        result = CodeResult(EXITED, 0, "out\n", "warn\n")

        assert format_result(result, LIMITS) == "out\n[stderr]\nwarn"

    def test_only_trailing_whitespace_is_dropped(self):
        assert format_result(CodeResult(EXITED, 0, "  indented\n\n"), LIMITS) == "  indented"

    def test_other_trailing_characters_stay(self):
        assert format_result(CodeResult(EXITED, 0, "a\x0b\n"), LIMITS) == "a\x0b"

    def test_nonzero_exit(self):
        result = CodeResult(EXITED, 3, "", "Traceback\n")

        assert format_result(result, LIMITS) == "[stderr]\nTraceback\n[exit code 3]"

    def test_timeout(self):
        result = CodeResult(TIMEOUT, None, "partial\n")

        assert format_result(result, CodeLimits(seconds=2.5)) == (
            "partial\n[timed out after 2.5 s and was stopped]"
        )

    def test_crash_names_the_memory_limit(self):
        text = format_result(CodeResult(CRASHED), CodeLimits(memory_mb=64))

        assert text == (
            "[crashed: the interpreter stopped. The usual cause is running out of memory "
            "(limit 64 MB) or runaway recursion]"
        )

    def test_cut_output_is_said_before_the_status(self):
        result = CodeResult(EXITED, 1, "x", "y", truncated=True)

        assert format_result(result, CodeLimits(output_bytes=1)) == (
            "x\n[stderr]\ny\n"
            "[output cut: stdout and stderr are limited to 1 bytes each]\n"
            "[exit code 1]"
        )

    @pytest.mark.parametrize(("seconds", "text"), [(10, "10"), (10.0, "10"), (0.5, "0.5")])
    def test_seconds(self, seconds, text):
        assert format_seconds(seconds) == text


class TestChecked:
    def test_a_good_call_passes(self):
        checked("python", "print(1)", LIMITS, LANGUAGES)

    def test_unknown_language(self):
        with pytest.raises(ValueError, match="Unknown language ruby. Use one of: python, type"):
            checked("ruby", "puts 1", LIMITS, LANGUAGES)

    def test_a_language_the_module_left_out(self):
        with pytest.raises(ValueError, match="Use one of: python.$"):
            checked("javascript", "1", LIMITS, ("python",))

    @pytest.mark.parametrize("code", ["", "  \n\t", "\u2028\u3000"])
    def test_empty_code(self, code):
        with pytest.raises(ValueError, match="The code is empty."):
            checked("python", code, LIMITS, LANGUAGES)

    def test_code_over_the_limit(self):
        with pytest.raises(ValueError, match="The code is 6 characters; the limit is 5."):
            checked("python", "print(", CodeLimits(code_chars=5), LANGUAGES)

    def test_the_limit_counts_code_points(self):
        checked("python", "'📄📄'", CodeLimits(code_chars=4), LANGUAGES)


class TestCheckedFiles:
    def test_none_is_no_files(self):
        assert checked_files(None, LIMITS) == {}

    def test_files_come_back_as_bytes_in_name_order(self):
        files = {"b.txt": "héllo", "a.bin": bytearray(b"\0\xff"), "C.csv": b"x"}

        assert list(checked_files(files, LIMITS).items()) == [
            ("C.csv", b"x"),
            ("a.bin", b"\0\xff"),
            ("b.txt", "héllo".encode()),
        ]

    @pytest.mark.parametrize(
        "name",
        ["", ".hidden", "..", "a/b", "/etc/passwd", "a b", "é.txt", "a\n", "-x", "a" * 129, "a\0b"],
    )
    def test_names_that_are_not_allowed(self, name):
        with pytest.raises(ValueError, match="is not allowed: use letters, digits"):
            checked_files({name: b""}, LIMITS)

    @pytest.mark.parametrize("name", ["a", "A1", "report.final_v2-1.csv", "9", "a" * 128])
    def test_names_that_are_allowed(self, name):
        assert list(checked_files({name: b""}, LIMITS)) == [name]

    def test_names_sort_by_code_point_whatever_they_look_like(self):
        files = {name: b"" for name in ("a", "9", "10", "2024", "007", "B")}

        assert list(checked_files(files, LIMITS)) == ["007", "10", "2024", "9", "B", "a"]

    def test_a_lone_surrogate_in_text_becomes_the_replacement_character(self):
        assert checked_files({"a": "x\ud800y"}, LIMITS) == {"a": "x\ufffdy".encode()}

    @pytest.mark.parametrize("value", [3, None, ["a"], 1.5])
    def test_a_value_that_is_neither_bytes_nor_text(self, value):
        with pytest.raises(ValueError, match='The input file "a" is neither bytes nor text.'):
            checked_files({"a": value}, LIMITS)

    def test_the_bytes_are_the_run_s_own(self):
        data = bytearray(b"before")

        given = checked_files({"a": data, "b": memoryview(b"view")}, LIMITS)
        data[:] = b"after!"

        assert given == {"a": b"before", "b": b"view"}

    def test_a_refused_name_is_shown_cut(self):
        with pytest.raises(ValueError, match='name "' + "é" * 64 + '" is not allowed'):
            checked_files({"é" * 500: b""}, LIMITS)
        with pytest.raises(ValueError, match='name "3" is not allowed'):
            checked_files({3: b""}, LIMITS)

    def test_too_many_files(self):
        with pytest.raises(ValueError, match="There are 3 input files; the limit is 2."):
            checked_files({"a": b"", "b": b"", "c": b""}, CodeLimits(input_files=2))

    def test_too_many_bytes_in_all(self):
        with pytest.raises(ValueError, match="The input files are 7 bytes in all; the limit is 6."):
            checked_files({"a": b"1234", "b": "é1"}, CodeLimits(input_bytes=6))
        assert checked_files({"a": b"1234", "b": b"56"}, CodeLimits(input_bytes=6))


class TestTool:
    async def test_runs_the_code_and_formats_the_result(self):
        sandbox = RecordingSandbox()
        limits = CodeLimits(seconds=3)
        tool = create_run_code_tool(sandbox, limits)

        result = await tool.ainvoke({"language": "python", "code": "print(2 + 2)"})

        assert result == "4"
        assert sandbox.runs == [("python", "print(2 + 2)", limits)]

    async def test_a_refused_call_never_reaches_the_sandbox(self):
        sandbox = RecordingSandbox()
        tool = create_run_code_tool(sandbox)

        with pytest.raises(ValueError, match="Unknown language"):
            await tool.ainvoke({"language": "bash", "code": "ls"})

        assert sandbox.runs == []

    async def test_the_run_s_files_go_to_the_sandbox(self):
        sandbox = RecordingSandbox()
        asked = []

        def files():
            asked.append(1)
            return {"b.txt": "two", "a.txt": b"one"}

        tool = create_run_code_tool(sandbox, files=files)

        await tool.ainvoke({"language": "python", "code": "1"})
        await tool.ainvoke({"language": "python", "code": "2"})

        assert sandbox.files == [{"a.txt": b"one", "b.txt": b"two"}] * 2
        assert len(asked) == 2

    async def test_files_may_be_awaited_and_none_is_no_files(self):
        sandbox = RecordingSandbox()

        async def later():
            return None

        await create_run_code_tool(sandbox, files=later).ainvoke(
            {"language": "python", "code": "1"}
        )
        await create_run_code_tool(sandbox).ainvoke({"language": "python", "code": "1"})

        assert sandbox.files == [{}, {}]

    async def test_files_that_cannot_be_given_fail_the_call(self):
        sandbox = RecordingSandbox()
        tool = create_run_code_tool(sandbox, files=lambda: {"../x": b""})

        with pytest.raises(ValueError, match="is not allowed"):
            await tool.ainvoke({"language": "python", "code": "1"})

        assert sandbox.runs == []

    async def test_files_are_not_asked_for_a_refused_call(self):
        tool = create_run_code_tool(RecordingSandbox(), files=lambda: pytest.fail("asked"))

        with pytest.raises(ValueError, match="Unknown language"):
            await tool.ainvoke({"language": "bash", "code": "ls"})

    def test_schema(self):
        tool = create_run_code_tool(RecordingSandbox())

        assert tool.name == "run_code"
        assert set(tool.args) == {"language", "code"}
        assert "no network" in tool.description and "/input" in tool.description


class TestModule:
    async def test_module_offers_run_code_with_no_policy(self):
        module = code_module(RecordingSandbox())
        provider = ModularTools([module])

        tools = await provider.tools(
            ToolRequest(configurable={}, store=None, sources=[], effort="thinking")
        )

        assert [t.name for t in tools.tools] == ["run_code"]
        assert tools.modules == {"run_code": "code"}
        assert tools.external == frozenset()
        assert all(not names for names in vars(provider.policy).values())

    async def test_the_module_asks_for_files_with_the_run_s_keys(self):
        sandbox = RecordingSandbox()
        module = code_module(
            sandbox, files=lambda configurable: {"who.txt": configurable["user_id"]}
        )
        request = ToolRequest(configurable={"user_id": "u1"}, store=None, sources=[], effort="fast")
        (tool,) = module.build(request)

        await tool.ainvoke({"language": "python", "code": "1"})

        assert sandbox.files == [{"who.txt": b"u1"}]

    @pytest.mark.parametrize("free", [{"run_code"}, frozenset({"calc", "run_code"})])
    def test_input_files_and_a_guard_that_calls_run_code_content_free_do_not_mix(self, free):
        class Guard:
            content_free = free

        class Host:
            guard = Guard()

        request = ToolRequest(configurable={}, store=None, sources=[], effort="fast", host=Host())

        with pytest.raises(ValueError, match="take run_code out of the guard's content_free"):
            code_module(RecordingSandbox(), files=lambda configurable: {}).build(request)
        assert code_module(RecordingSandbox()).build(request)

    def test_input_files_are_fine_with_a_guard_that_wraps_run_code(self):
        class Guard:
            content_free = frozenset({"calc"})

        class Host:
            guard = Guard()

        class Bare:
            guard = None

        for host in (Host(), Bare(), None):
            request = ToolRequest(configurable={}, store=None, sources=[], effort="fast", host=host)

            assert code_module(RecordingSandbox(), files=lambda configurable: {}).build(request)

    async def test_languages_narrow_the_tool(self):
        sandbox = RecordingSandbox()
        module = code_module(sandbox, languages=("python",))
        (tool,) = module.build(
            ToolRequest(configurable={}, store=None, sources=[], effort="thinking")
        )

        with pytest.raises(ValueError, match="Unknown language typescript"):
            await tool.ainvoke({"language": "typescript", "code": "1"})

    @pytest.mark.parametrize("languages", [(), ("python", "ruby")])
    def test_languages_must_be_known(self, languages):
        with pytest.raises(ValueError, match="languages must be among"):
            code_module(RecordingSandbox(), languages=languages)

    @pytest.mark.parametrize(
        ("args", "label"),
        [
            ({"language": "python"}, "Running Python code"),
            ({"language": "typescript"}, "Running TypeScript code"),
            ({"language": "javascript"}, "Running JavaScript code"),
            ({"language": "ruby"}, "Running code"),
            ({"language": ["python"]}, "Running code"),
            ({}, "Running code"),
            ("python", "Running code"),
        ],
    )
    def test_label(self, args, label):
        assert run_code_label(args) == label
        assert ModularTools([code_module(RecordingSandbox())]).label("run_code", args) == label
