import asyncio
import base64
import json
import logging
import os
import shutil
import time
from pathlib import Path

import pytest
import wasmtime

from agentruntime.code import CRASHED, EXITED, TIMEOUT, CodeLimits, CodeResult, format_result
from agentruntime.code import __main__ as cli
from agentruntime.code import wasm as wasm_module
from agentruntime.code.artifacts import PYTHON, QUICKJS, ArtifactError, default_dir
from agentruntime.code.wasm import WasmSandbox, check_module, guest, utf8

CONFORMANCE = Path(__file__).resolve().parents[2] / "conformance" / "code"
VECTORS = json.loads((CONFORMANCE / "sandbox.json").read_text())
GUESTS = json.loads((CONFORMANCE / "guests.json").read_text())
LIMITS = CodeLimits()


@pytest.fixture(scope="module")
def sandbox():
    box = WasmSandbox()
    if not box.available():
        if os.environ.get("AGENTRUNTIME_CODE_REQUIRED"):
            pytest.fail(f"the interpreters are not in {default_dir()}")
        pytest.skip("the interpreters are not fetched: python -m agentruntime.code fetch")
    yield box


@pytest.mark.parametrize("vector", VECTORS, ids=[v["name"] for v in VECTORS])
async def test_vector(sandbox, vector):
    limits = CodeLimits(**vector.get("limits", {}))
    files = {name: text.encode() for name, text in vector.get("files", {}).items()}
    files |= {name: base64.b64decode(data) for name, data in vector.get("files_base64", {}).items()}

    result = await sandbox.run(vector["language"], vector["code"], limits, files)

    assert result.status == vector["expect"]["status"]
    assert format_result(result, limits) == vector["expect"]["text"]


class TestFreshState:
    async def test_python_keeps_nothing_between_runs(self, sandbox):
        plant = (
            "import builtins, sys\n"
            "builtins.planted = 1\n"
            "sys.modules['planted'] = sys\n"
            "sys.path.insert(0, '/input')\n"
            "print('planted')"
        )
        look = (
            "import builtins, os, sys\n"
            "print(hasattr(builtins, 'planted'), 'planted' in sys.modules, '/input' in sys.path)"
        )

        first = await sandbox.run("python", plant, LIMITS)
        second = await sandbox.run("python", look, LIMITS)

        assert first.stdout == "planted\n"
        assert (second.exit_code, second.stdout) == (0, "False False False\n")

    async def test_javascript_keeps_nothing_between_runs(self, sandbox):
        plant = "globalThis.planted = 1; Object.prototype.planted = 1; console.log('planted')"
        look = "console.log(typeof planted, ({}).planted)"

        await sandbox.run("javascript", plant, LIMITS)
        second = await sandbox.run("typescript", look, LIMITS)

        assert second.stdout == "undefined undefined\n"


@pytest.mark.usefixtures("sandbox")
class TestTogether:
    async def test_runs_side_by_side_do_not_see_or_stop_each_other(self):
        box = WasmSandbox(parallel=3)
        loop_forever = box.run("python", "while True: pass", CodeLimits(seconds=0.5))
        slow = box.run(
            "python", "import time\ntime.sleep(1)\nprint('slow done')", CodeLimits(seconds=5)
        )
        quick = box.run("javascript", "console.log('quick done')", LIMITS)

        results = await asyncio.gather(loop_forever, slow, quick)

        assert [r.status for r in results] == [TIMEOUT, EXITED, EXITED]
        assert [r.stdout for r in results] == ["", "slow done\n", "quick done\n"]

    async def test_runs_queue_past_the_parallel_limit(self):
        box = WasmSandbox(parallel=1)
        started = time.monotonic()

        results = await asyncio.gather(
            *(box.run("python", "import time\ntime.sleep(0.3)", LIMITS) for _ in range(3))
        )

        assert all(r.exit_code == 0 for r in results)
        assert time.monotonic() - started >= 0.9

    async def test_a_cancelled_run_ends_by_its_time_limit_and_frees_its_slot(self):
        box = WasmSandbox(parallel=1)
        task = asyncio.ensure_future(box.run("python", "while True: pass", CodeLimits(seconds=0.5)))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        after = await box.run("python", "print('next')", LIMITS)

        assert after.stdout == "next\n"

    async def test_the_time_limit_is_kept(self, sandbox):
        started = time.monotonic()

        result = await sandbox.run("javascript", "for (;;) {}", CodeLimits(seconds=0.5))

        assert result.status == TIMEOUT
        assert 0.5 <= time.monotonic() - started < 1.5

    async def test_prepare_compiles_both(self):
        box = WasmSandbox()
        await box.prepare()

        assert set(box._modules) == {"python", "quickjs"}

    async def test_an_error_in_the_thread_reaches_the_caller(self, tmp_path):
        with pytest.raises(ArtifactError, match="is missing"):
            await WasmSandbox(tmp_path).run("python", "print(1)", LIMITS)

    async def test_recursion_ends_inside_the_guest(self, sandbox):
        deep = "import sys\nsys.setrecursionlimit(10**8)\ndef f(n): return f(n + 1)\nf(0)"

        small = CodeLimits(memory_mb=48)
        python = await sandbox.run("python", deep, small)
        javascript = await sandbox.run("javascript", "function r() { return r() + 1 }\nr()", small)
        after = await sandbox.run("python", "print('still here')", LIMITS)

        assert python.status == CRASHED or python.exit_code == 1
        assert javascript.status == CRASHED or javascript.exit_code == 1
        assert after.stdout == "still here\n"

    def test_a_run_whose_loop_is_gone_is_dropped(self, sandbox):
        loop = asyncio.new_event_loop()
        task = loop.create_task(sandbox.run("python", "import time\ntime.sleep(0.3)", LIMITS))
        loop.run_until_complete(asyncio.sleep(0.05))
        task.cancel()
        loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        loop.close()
        time.sleep(0.6)

        assert sandbox.run_sync("python", "print('ok')", LIMITS).stdout == "ok\n"


class TestGuests:
    """Hand-written guests in place of an interpreter: what the host does with any module."""

    def run(self, wasm: bytes, limits: CodeLimits = LIMITS, files=None) -> CodeResult:
        box = WasmSandbox()
        module = wasmtime.Module(box._engine, wasm)
        check_module(module, PYTHON)
        box._modules["python"] = (module, {})
        return box.run_sync("python", "", limits, files)

    @pytest.mark.parametrize("guest", GUESTS["guests"], ids=[g["name"] for g in GUESTS["guests"]])
    def test_guest(self, guest):
        wasm = base64.b64decode(guest["wasm"])
        expect = guest["expect"]

        files = {name: text.encode() for name, text in guest.get("files", {}).items()}

        result = self.run(wasm, CodeLimits(**guest.get("limits", {})), files)

        assert bytes(wasmtime.wat2wasm(guest["wat"])) == wasm
        assert result == CodeResult(
            expect["status"], expect["exit_code"], stdout=expect.get("stdout", "")
        )

    def test_a_host_error_is_a_crash_and_is_logged(self, monkeypatch, caplog):
        def broken(self, name, memory, args):
            raise RuntimeError("host bug")

        monkeypatch.setattr(wasm_module.Wasi, "call", broken)
        exits = next(g for g in GUESTS["guests"] if g["name"] == "exits")

        with caplog.at_level(logging.WARNING, logger="agentruntime.code.wasm"):
            assert self.run(base64.b64decode(exits["wasm"])) == CodeResult(CRASHED)

        assert "host bug" in caplog.text

    @pytest.mark.parametrize("guest", GUESTS["refused"], ids=[g["name"] for g in GUESTS["refused"]])
    def test_refused_module(self, guest):
        wasm = base64.b64decode(guest["wasm"])
        module = wasmtime.Module(wasmtime.Engine(), wasm)
        message = "imports" if guest["error"] == "imports" else "does not export"

        assert bytes(wasmtime.wat2wasm(guest["wat"])) == wasm
        with pytest.raises(ArtifactError, match=message):
            check_module(module, PYTHON)


class TestArtifacts:
    def test_a_changed_interpreter_is_never_run(self, sandbox, tmp_path):
        for artifact in (PYTHON, QUICKJS):
            shutil.copy(sandbox.directory / artifact.file, tmp_path / artifact.file)
        with open(tmp_path / QUICKJS.file, "r+b") as file:
            file.seek(1000)
            file.write(b"\x00")
        box = WasmSandbox(tmp_path)

        assert box.available()
        with pytest.raises(ArtifactError, match="not the pinned build"):
            box.run_sync("javascript", "console.log(1)", LIMITS)
        assert box.run_sync("python", "print(1)", LIMITS).stdout == "1\n"

    def test_missing_interpreters(self, tmp_path):
        box = WasmSandbox(tmp_path)

        assert not box.available()
        with pytest.raises(ArtifactError, match="is missing"):
            box.run_sync("python", "print(1)", LIMITS)


class TestGuestSetup:
    def test_python_reads_its_program_from_stdin(self):
        artifact, args, environment, stdin = guest("python", "print('é')")

        assert artifact is PYTHON
        assert args == [b"python", b"-I", b"-u", b"-B", b"-"]
        assert environment == [b"NO_COLOR=1"]
        assert stdin == "print('é')".encode()

    def test_typescript_adds_the_stripper_before_the_prelude(self):
        _, js_args, _, _ = guest("javascript", "1")
        artifact, ts_args, environment, stdin = guest("typescript", "1")

        assert artifact is QUICKJS
        assert environment == []
        assert js_args[:5] == [b"qjs", b"--std", b"--stack-size", b"512", b"-e"]
        assert b"__strip" in js_args[5] and len(js_args[5]) < 3000
        assert ts_args[5].endswith(b"\n" + js_args[5]) and len(ts_args[5]) > 200_000
        assert stdin == b"1"

    def test_unknown_language(self):
        with pytest.raises(ValueError, match="Unknown language ruby"):
            guest("ruby", "puts 1")

    def test_a_lone_surrogate_becomes_the_replacement_character(self):
        assert utf8("a\ud800b📄") == "a�b📄".encode()


class TestCli:
    def test_fetch_prints_the_paths(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(cli, "fetch", lambda directory: [directory / "a.wasm"])

        assert cli.main(["fetch", "--dir", str(tmp_path)]) == 0
        assert capsys.readouterr().out == f"{tmp_path / 'a.wasm'}\n"

    def test_fetch_failure(self, monkeypatch, tmp_path, capsys):
        def fail(directory):
            raise ArtifactError("not the pinned build")

        monkeypatch.setattr(cli, "fetch", fail)

        assert cli.main(["fetch", "--dir", str(tmp_path)]) == 1
        assert "not the pinned build" in capsys.readouterr().err

    def test_check_runs_each_language(self, sandbox, capsys):
        assert cli.main(["check", "--dir", str(sandbox.directory)]) == 0
        assert capsys.readouterr().out == "python: ok\ntypescript: ok\njavascript: ok\n"

    def test_check_without_interpreters(self, tmp_path, capsys):
        assert cli.main(["check", "--dir", str(tmp_path)]) == 1
        assert "is missing" in capsys.readouterr().err

    def test_check_reports_a_wrong_answer(self, sandbox, monkeypatch, capsys):
        monkeypatch.setitem(cli.HELLO, "python", "print(41)")

        assert cli.main(["check", "--dir", str(sandbox.directory)]) == 1
        assert capsys.readouterr().out.startswith("python: 41\n")


async def test_a_turn_runs_real_code(sandbox):
    from langchain_core.messages import AIMessage, HumanMessage

    from agentruntime.code import code_module
    from agentruntime.graph import create_agent_runtime
    from agentruntime.modules import ModularTools
    from agentruntime.testing import ScriptedChatModel, make_host, tool_call
    from agentruntime.threads import MemoryThreadStore

    model = ScriptedChatModel(
        responses=[
            tool_call(
                "run_code",
                "c1",
                language="python",
                code="import datetime\nprint(datetime.date(2026, 1, 31) + datetime.timedelta(45))",
            ),
            tool_call(
                "run_code", "c2", language="typescript", code="const n: number = 6 * 7;\nn()"
            ),
            AIMessage(content="Done."),
        ]
    )
    host = make_host(model, ModularTools([code_module(sandbox)]))
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)

    values = await runtime.ainvoke(
        {"messages": [HumanMessage(content="When?")]}, {"configurable": {"thread_id": "t"}}
    )

    results = [m.content for m in values["messages"] if m.type == "tool"]
    assert results == [
        "2026-03-17",
        "[stderr]\nTypeError: not a function\n    at <eval> (<evalScript>:2:1)\n[exit code 1]",
    ]


class TestReviewFixes:
    @pytest.mark.usefixtures("sandbox")
    async def test_runs_ending_together_keep_their_own_outcome(self):
        """wasmtime hands a host call's exception to whichever run leaves next."""
        aligned = "import os, time\nt = time.time()\ntime.sleep(0.25 - (t % 0.25))\n"
        box = WasmSandbox(parallel=3)

        for _ in range(8):
            results = await asyncio.gather(
                box.run("python", aligned + "os._exit(3)", LIMITS),
                box.run("python", aligned + "os._exit(99)", LIMITS),
                box.run("python", aligned + "raise ValueError('mine')", LIMITS),
            )

            assert [(r.status, r.exit_code) for r in results] == [
                (EXITED, 3),
                (EXITED, 99),
                (EXITED, 1),
            ]
            assert "ValueError: mine" in results[2].stderr

    @pytest.mark.usefixtures("sandbox")
    async def test_a_run_cancelled_while_it_waits_never_runs(self):
        box = WasmSandbox(parallel=1)
        await box.prepare()
        loop_forever = CodeLimits(seconds=1)
        tasks = [
            asyncio.ensure_future(box.run("python", "while True: pass", loop_forever))
            for _ in range(6)
        ]
        await asyncio.sleep(0.2)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        started = time.monotonic()

        after = await box.run("python", "print('next')", LIMITS)

        assert after.stdout == "next\n"
        assert time.monotonic() - started < 2.5
        assert (box._running, len(box._waiting)) == (0, 0)

    async def test_a_slot_granted_to_a_cancelled_waiter_is_passed_on(self):
        box = WasmSandbox(parallel=1)
        await box._acquire()
        first = asyncio.ensure_future(box._acquire())
        second = asyncio.ensure_future(box._acquire())
        await asyncio.sleep(0)

        box._release()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(second, 1)

        assert (box._running, len(box._waiting)) == (1, 0)

    async def test_a_waiter_whose_loop_is_gone_is_skipped(self):
        box = WasmSandbox(parallel=1)
        await box._acquire()
        gone = asyncio.new_event_loop()
        gone.close()
        box._waiting.append((gone, asyncio.get_running_loop().create_future()))

        box._release()

        assert (box._running, len(box._waiting)) == (0, 0)

    async def test_a_loop_without_host_calls_ends_at_its_limit(self, sandbox):
        started = time.monotonic()

        result = await sandbox.run("python", "while True: pass", CodeLimits(seconds=3))

        assert result.status == TIMEOUT
        assert 3 <= time.monotonic() - started < 3.6

    def test_the_epoch_catches_up_after_a_late_tick(self, monkeypatch):
        box = WasmSandbox()
        ticks = []
        naps = iter([0.0, 0.0])
        clock = iter([0.0, 0.26, 0.31])
        monkeypatch.setattr(wasm_module.time, "monotonic", lambda: next(clock))
        monkeypatch.setattr(box._engine, "increment_epoch", lambda: ticks.append(1), raising=False)

        def sleep(seconds):
            if next(naps, None) is None:
                box._ticker._runs = 0

        monkeypatch.setattr(wasm_module.time, "sleep", sleep)
        box._ticker._runs = 1

        box._ticker._tick()

        assert len(ticks) == 6

    def test_a_64_bit_or_shared_memory_is_refused(self):
        config = wasmtime.Config()
        config.wasm_memory64 = True
        config.wasm_threads = True
        config.shared_memory = True
        engine = wasmtime.Engine(config)
        for memory in ('(memory (export "memory") i64 1)', '(memory (export "memory") 1 2 shared)'):
            module = wasmtime.Module(engine, f'(module {memory} (func (export "_start")))')

            with pytest.raises(ArtifactError, match="unsupported memory"):
                check_module(module, PYTHON)

    def test_run_sync_raises_what_the_run_raised(self, tmp_path):
        with pytest.raises(ArtifactError, match="is missing"):
            WasmSandbox(tmp_path).run_sync("python", "print(1)", LIMITS)

    def test_a_zero_length_write_at_the_end_of_memory_is_fine(self):
        end = wasmtime.wat2wasm(
            '(module (import "wasi_snapshot_preview1" "random_get" (func $r (param i32 i32)'
            ' (result i32))) (import "wasi_snapshot_preview1" "proc_exit" (func $e (param i32)))'
            ' (memory (export "memory") 1) (func (export "_start")'
            " (call $e (call $r (i32.const 65536) (i32.const 0)))))"
        )

        assert TestGuests().run(bytes(end)) == CodeResult(EXITED, 0)


async def test_a_turn_s_program_reads_the_run_s_files(sandbox):
    from langchain_core.messages import AIMessage, HumanMessage

    from agentruntime.code import code_module
    from agentruntime.graph import create_agent_runtime
    from agentruntime.modules import ModularTools
    from agentruntime.testing import ScriptedChatModel, make_host, tool_call
    from agentruntime.threads import MemoryThreadStore

    model = ScriptedChatModel(
        responses=[
            tool_call(
                "run_code",
                "c1",
                language="python",
                code="print(open('/input/who.txt').read(), len(open('/input/rent.csv').readlines()))",
            ),
            tool_call(
                "run_code",
                "c2",
                language="javascript",
                code="console.log(input.list().join(), input.text('who.txt'))",
            ),
            AIMessage(content="Done."),
        ]
    )

    def files(configurable):
        return {"who.txt": configurable["thread_id"], "rent.csv": b"month,amount\n2026-01,1200\n"}

    host = make_host(model, ModularTools([code_module(sandbox, files=files)]))
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)

    values = await runtime.ainvoke(
        {"messages": [HumanMessage(content="Who?")]}, {"configurable": {"thread_id": "t"}}
    )

    assert [m.content for m in values["messages"] if m.type == "tool"] == [
        "t 2",
        "rent.csv,who.txt t",
    ]
