import { describe, expect, it } from "vitest";
import { isoDay, qps, share, short, signed } from "./format";

describe("format", () => {
  it("prints speeds with a decimal only when small", () => {
    expect(qps(10894.7)).toBe("10,895");
    expect(qps(1.13)).toBe("1.1");
  });
  it("shortens axis labels", () => {
    expect([10, 1000, 100000].map(short)).toEqual(["10", "1k", "100k"]);
  });
  it("signs differences, and never prints a negative zero", () => {
    expect(signed(0.0649)).toBe("+0.0649");
    expect(signed(-0.0691)).toBe("−0.0691");
    expect(signed(-0.00001)).toBe("+0.0000");
  });
  it("prints shares without trailing zeros", () => {
    expect(share(0.001)).toBe("0.1%");
    expect(share(0.5)).toBe("50%");
  });
  it("turns days since 1970 into dates", () => {
    expect(isoDay(0)).toBe("1970-01-01");
    expect(isoDay(20443)).toBe("2025-12-21");
  });
});
