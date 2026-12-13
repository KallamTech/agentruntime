// Excel number formats and serial dates, read the way the Python reference reads them.

/** A time of day without a date (a serial below 1 under a date format). */
export class TimeOfDay {
  constructor(
    readonly hours: number,
    readonly minutes: number,
    readonly seconds: number,
  ) {}
}

/** A length of time (a serial under a `[h]`, `[m]` or `[s]` format), in whole milliseconds. */
export class Duration {
  constructor(readonly ms: number) {}
}

export const BUILTIN_FORMATS: Record<number, string> = {
  0: "General",
  1: "0",
  2: "0.00",
  3: "#,##0",
  4: "#,##0.00",
  5: '"$"#,##0_);("$"#,##0)',
  6: '"$"#,##0_);[Red]("$"#,##0)',
  7: '"$"#,##0.00_);("$"#,##0.00)',
  8: '"$"#,##0.00_);[Red]("$"#,##0.00)',
  9: "0%",
  10: "0.00%",
  11: "0.00E+00",
  12: "# ?/?",
  13: "# ??/??",
  14: "mm-dd-yy",
  15: "d-mmm-yy",
  16: "d-mmm",
  17: "mmm-yy",
  18: "h:mm AM/PM",
  19: "h:mm:ss AM/PM",
  20: "h:mm",
  21: "h:mm:ss",
  22: "m/d/yy h:mm",
  37: "#,##0_);(#,##0)",
  38: "#,##0_);[Red](#,##0)",
  39: "#,##0.00_);(#,##0.00)",
  40: "#,##0.00_);[Red](#,##0.00)",
  41: '_(* #,##0_);_(* \\(#,##0\\);_(* "-"_);_(@_)',
  42: '_("$"* #,##0_);_("$"* \\(#,##0\\);_("$"* "-"_);_(@_)',
  43: '_(* #,##0.00_);_(* \\(#,##0.00\\);_(* "-"??_);_(@_)',
  44: '_("$"* #,##0.00_)_("$"* \\(#,##0.00\\)_("$"* "-"??_)_(@_)',
  45: "mm:ss",
  46: "[h]:mm:ss",
  47: "mmss.0",
  48: "##0.0E+0",
  49: "@",
};

const STRIP = /".*?"|\[(?!hh?\]|mm?\]|ss?\])[^\]]*\]/g;
const DATE = /(?<![_\\])[dmhysDMHYS]/;
const TIMEDELTA = /\[hh?\](:mm(:ss(\.0*)?)?)?|\[mm?\](:ss(\.0*)?)?|\[ss?\](\.0*)?/i;
export const WINDOWS_EPOCH = Date.UTC(1899, 11, 30);
export const MAC_EPOCH = Date.UTC(1904, 0, 1);
const DAY_MS = 86_400_000;
const MAX_TIMEDELTA_MS = 999_999_999 * DAY_MS;

export function isDateFormat(fmt: string | null | undefined): boolean {
  if (fmt === null || fmt === undefined) return false;
  return DATE.test(fmt.split(";")[0]!.replace(STRIP, ""));
}

export function isTimedeltaFormat(fmt: string | null | undefined): boolean {
  if (fmt === null || fmt === undefined) return false;
  return TIMEDELTA.test(fmt.split(";")[0]!);
}

/** Python's `round()`: halves go to the even neighbour. */
export function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** A serial as a duration, a time of day (below 1) or a date; `#VALUE!` outside years 1-9999. */
export function fromExcel(value: number, epoch: number, duration: boolean): Date | TimeOfDay | Duration | string {
  if (!Number.isFinite(value)) return "#VALUE!";
  if (duration) {
    const ms = pyRound(value * DAY_MS);
    return Math.abs(ms) > MAX_TIMEDELTA_MS ? "#VALUE!" : new Duration(ms);
  }
  let day = Math.floor(value);
  const ms = pyRound((value - day) * DAY_MS);
  if (value >= 0 && value < 1 && ms < DAY_MS) {
    const seconds = Math.floor(ms / 1000);
    return new TimeOfDay(Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60);
  }
  if (value > 0 && value < 60 && epoch === WINDOWS_EPOCH) day += 1;
  const date = new Date(epoch + day * DAY_MS + ms);
  const year = date.getUTCFullYear();
  return Number.isNaN(year) || year < 1 || year > 9999 ? "#VALUE!" : date;
}
