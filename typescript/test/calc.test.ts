import { describe, expect, it } from "vitest";

import { CalcError, createCalcTool, evaluateExpression } from "../src/tools/calc.js";

const result = (expression: string) => evaluateExpression(expression).result;

describe("basic arithmetic", () => {
  it("multiplication", () => {
    expect(result("769.1469 * 3500.5")).toBeCloseTo(769.1469 * 3500.5, 6);
  });

  it("division", () => {
    expect(result("(2391291.20 * 1.19) / 3500.5")).toBeCloseTo((2391291.2 * 1.19) / 3500.5, 9);
  });

  it("percent variance", () => {
    expect(result("100 * (2535826.53 - 2391291.20) / 2391291.20")).toBeCloseTo(
      (100 * (2535826.53 - 2391291.2)) / 2391291.2,
      12,
    );
  });

  it("parentheses and precedence", () => {
    expect(result("2 + 3 * 4")).toBe(14);
    expect(result("(2 + 3) * 4")).toBe(20);
  });

  it("power", () => {
    expect(result("2 ** 10")).toBe(1024);
  });

  it("negative and unary", () => {
    expect(result("-5 + 3")).toBe(-2);
    expect(result("+7")).toBe(7);
  });
});

describe("whitelisted functions", () => {
  it("sqrt", () => {
    expect(result("sqrt(2500)")).toBe(50.0);
  });

  it("round", () => {
    expect(result("round(1156.1776, 2)")).toBe(1156.18);
  });

  it("abs", () => {
    expect(result("abs(-8076.26)")).toBe(8076.26);
  });

  it("min and max", () => {
    expect(result("min(1, 2, 3)")).toBe(1);
    expect(result("max(1, 2, 3)")).toBe(3);
  });

  it("constants", () => {
    expect(result("pi")).toBeCloseTo(Math.PI, 12);
    expect(result("e")).toBeCloseTo(Math.E, 12);
  });
});

describe("formatted output", () => {
  it("integer floats render as int", () => {
    expect(evaluateExpression("100 * 1.19").formatted).toBe("119");
  });

  it("non-integer floats keep precision", () => {
    const r = evaluateExpression("2391291.20 * 1.19");
    expect(r.formatted.includes(".") || r.formatted.includes(",")).toBe(true);
    expect(parseFloat(r.formatted)).toBeCloseTo(2391291.2 * 1.19, 6);
  });
});

describe("rejects", () => {
  it("a string literal", () => {
    expect(() => evaluateExpression("'select 1'")).toThrow(CalcError);
  });

  it("variable names", () => {
    expect(() => evaluateExpression("x + 1")).toThrow(/name not allowed/);
  });

  it("attribute access", () => {
    expect(() => evaluateExpression("math.pi")).toThrow(CalcError);
  });

  it("an unknown function", () => {
    expect(() => evaluateExpression("eval('1+1')")).toThrow(/function not allowed/);
  });

  it("a comparison", () => {
    expect(() => evaluateExpression("1 < 2")).toThrow(CalcError);
  });

  it("boolean ops", () => {
    expect(() => evaluateExpression("True and False")).toThrow(CalcError);
  });

  it("empty", () => {
    expect(() => evaluateExpression("")).toThrow(CalcError);
    expect(() => evaluateExpression("   ")).toThrow(CalcError);
  });

  it("oversized", () => {
    expect(() => evaluateExpression("1 + ".repeat(200) + "1")).toThrow(/too long/);
  });

  it("a syntax error", () => {
    expect(() => evaluateExpression("1 +")).toThrow(/syntax error/);
  });

  it("a call with kwargs", () => {
    expect(() => evaluateExpression("round(1.5, ndigits=0)")).toThrow(/keyword arguments/);
  });

  it("every rejection is a CalcError", () => {
    for (const bad of ["x + 1", "eval('1+1')", "1 +", "round(1.5, ndigits=0)", "1 + ".repeat(200) + "1"]) {
      expect(() => evaluateExpression(bad)).toThrow(CalcError);
    }
  });
});

describe("batch tool", () => {
  type Out = Record<string, unknown> & { results?: Record<string, unknown>[]; error?: string };

  async function invoke(input: Record<string, unknown>): Promise<Out> {
    const out: unknown = await createCalcTool().invoke(input);
    return (typeof out === "string" ? JSON.parse(out) : out) as Out;
  }

  it("keeps the single expression shape", async () => {
    const r = await invoke({ expression: "2 + 3" });
    expect(r.result).toBe(5);
    expect(r.formatted).toBe("5");
    expect(r.expression).toBe("2 + 3");
  });

  it("a batch returns a results list", async () => {
    const r = await invoke({ expressions: ["2 + 3", "10 * 4", "sqrt(9)"] });
    expect(r).toHaveProperty("results");
    expect(r.results!.length).toBe(3);
    expect(r.results![0]!.result).toBe(5);
    expect(r.results![1]!.result).toBe(40);
    expect(r.results![2]!.result).toBe(3.0);
  });

  it("one bad expression does not kill the batch", async () => {
    const r = await invoke({ expressions: ["2 + 3", "1 +", "10 * 4"] });
    expect(r.results![0]!.result).toBe(5);
    expect(r.results![1]).toHaveProperty("error");
    expect(r.results![2]!.result).toBe(40);
  });

  it("rejects both forms", async () => {
    const r = await invoke({ expression: "1", expressions: ["2"] });
    expect(r.error).toContain("exactly one");
  });

  it("rejects neither form", async () => {
    const r = await invoke({});
    expect(r.error).toContain("either");
  });

  it("rejects an oversized batch", async () => {
    const r = await invoke({ expressions: Array<string>(51).fill("1") });
    expect(r.error).toContain("batch too large");
  });
});

describe("bounds", () => {
  it("rounding past every digit of an integer is zero", () => {
    expect(result("round(5, -10000000)")).toBe(0);
    expect(result("round(-5, -100000000000)")).toBe(0);
    expect(result("round(5.5, -10000000)")).toBe(0);
  });

  it("integers round to tens, half to even", () => {
    const cases: Record<string, number> = {
      "round(123456789, -3)": 123457000,
      "round(25, -1)": 20,
      "round(35, -1)": 40,
      "round(-25, -1)": -20,
      "round(-26, -1)": -30,
      "round(50, -2)": 0,
      "round(51, -2)": 100,
      "round(7, 2)": 7,
    };
    for (const [expression, expected] of Object.entries(cases)) expect(result(expression), expression).toBe(expected);
  });

  it("a fractional power of a negative number is a domain error", () => {
    expect(() => result("(-8) ** (1/3)")).toThrow("math domain error");
  });

  it("names every object has are not functions or constants", () => {
    for (const name of ["constructor", "toString", "__proto__"]) {
      expect(() => result(name)).toThrow("name not allowed");
      expect(() => result(`${name}(1)`)).toThrow("function not allowed");
    }
  });

  it("deeply nested arguments", () => {
    let nested = "1";
    for (let depth = 0; depth < 40; depth++) nested = `abs((${nested}) + 1)`;
    expect(result(nested)).toBe(41);
  });

  it("a list is only a whole argument", () => {
    expect(result("sum([1, 2], (3))")).toBe(6);
    expect(result("max((1, 2))")).toBe(2);
    expect(() => result("sum([1, 2] * 2)")).toThrow("expression node not allowed: List");
    expect(() => result("sum((1, 2) + 2)")).toThrow("expression node not allowed: Tuple");
  });
});
