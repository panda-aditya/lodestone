import { describe, expect, it } from "vitest";
import { decades, scale } from "./scale";

describe("scale", () => {
  it("maps evenly", () => {
    const s = scale(0, 10, 100, 200, false, []);
    expect(s.at(5)).toBe(150);
  });
  it("maps by powers of ten, in either direction", () => {
    const s = scale(1, 100, 200, 0, true, []);
    expect(s.at(10)).toBeCloseTo(100);
  });
  it("encloses the values in whole decades", () => {
    expect(decades([1.1, 3879])).toEqual([1, 10, 100, 1000, 10000]);
    expect(decades([20, 30])).toEqual([10, 100]);
  });
});
