import { describe, expect, it } from "vitest";

import { HEADER, MAX_KEY_CHARS, marked, render, size, written } from "../src/scratchpad.js";

describe("written", () => {
  it("appends new keys in order", () => {
    const [first, result] = written([], "b", "two", 100);
    const [notes] = written(first, "a", "one", 100);

    expect(notes).toEqual([
      { key: "b", text: "two" },
      { key: "a", text: "one" },
    ]);
    expect(result).toBe("Saved note b.");
  });

  it("replaces a rewritten key in place and drops its mark", () => {
    const [after] = written(
      [
        { key: "a", text: "old", outside: true },
        { key: "b", text: "x" },
      ],
      " a ",
      " new ",
      100,
    );

    expect(after).toEqual([
      { key: "a", text: "new" },
      { key: "b", text: "x" },
    ]);
  });

  it("deletes on empty text", () => {
    expect(written([{ key: "a", text: "x" }], "a", "  ", 100)).toEqual([[], "Deleted note a."]);
  });

  it("changes nothing when deleting a missing key", () => {
    expect(written([{ key: "a", text: "x" }], "b", "", 100)).toEqual([[{ key: "a", text: "x" }], "No note b."]);
  });

  it.each(["", "   ", "k".repeat(MAX_KEY_CHARS + 1)])("refuses the key %j", (key) => {
    expect(() => written([], key, "x", 100)).toThrow();
  });

  it("refuses a write over the limit", () => {
    expect(() => written([{ key: "a", text: "bc" }], "d", "ef", 5)).toThrow(/limited to 5 characters/);
  });

  it("counts only a replacement's new text", () => {
    expect(size(written([{ key: "a", text: "bcde" }], "a", "b", 5)[0])).toBe(2);
  });

  it("counts code points, as Python does", () => {
    expect(size([{ key: "é", text: "📄" }])).toBe(2);
  });
});

it("marks or unmarks only the touched keys", () => {
  const notes = [
    { key: "a", text: "1" },
    { key: "b", text: "2", outside: true },
  ];

  expect(marked(notes, ["a"], true)).toEqual([
    { key: "a", text: "1", outside: true },
    { key: "b", text: "2", outside: true },
  ]);
  expect(marked(notes, ["b"], false)[1]).toEqual({ key: "b", text: "2" });
});

it("renders the notes", () => {
  expect(render([])).toBe("");
  expect(
    render([
      { key: "a", text: "1" },
      { key: "b", text: "2", outside: true },
    ]),
  ).toBe(`${HEADER}\n- a: 1\n- b (written after reading outside content): 2`);
});
