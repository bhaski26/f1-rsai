import { describe, expect, it } from "vitest";
import {
  fmtBool,
  fmtClockMs,
  fmtLapTime,
  fmtNumber,
  fmtOperator,
  fmtPercent,
  fmtSigned,
  getCompoundStyle,
} from "../src/utils/format";

describe("format utilities", () => {
  it("handles missing values honestly without fabricating numbers", () => {
    expect(fmtNumber(null)).toBe("—");
    expect(fmtSigned(undefined)).toBe("—");
    expect(fmtPercent(null)).toBe("—");
    expect(fmtLapTime(null)).toBe("—");
    expect(fmtBool(null)).toBe("Unavailable");
  });

  it("formats motorsport timings, signed deltas, and percentages", () => {
    expect(fmtLapTime(91.452)).toBe("1:31.452");
    expect(fmtLapTime(42.1)).toBe("42.100s");
    expect(fmtClockMs(402680)).toBe("06:42.6");
    expect(fmtSigned(1.25)).toBe("+1.25");
    expect(fmtSigned(-0.5)).toBe("-0.50");
    expect(fmtPercent(0.6667)).toBe("66.7%");
    expect(fmtOperator("ge")).toBe("≥");
  });

  it("maps tyre compounds to standard motorsport colors", () => {
    expect(getCompoundStyle("soft").letter).toBe("S");
    expect(getCompoundStyle("medium").letter).toBe("M");
    expect(getCompoundStyle("hard").letter).toBe("H");
    expect(getCompoundStyle("intermediate").letter).toBe("I");
    expect(getCompoundStyle("wet").letter).toBe("W");
    expect(getCompoundStyle(null).letter).toBe("?");
  });
});
