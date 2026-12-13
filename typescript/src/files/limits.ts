/** How much of a file is read, and what reading it may cost. */
export interface Limits {
  pdfPages: number;
  rows: number;
  textChars: number;
  renderPages: number;
  dpi: number;
  hint: string;
  maxBytes: number;
  cells: number;
  renderBytes: number;
  seconds: number;
  memoryMb: number;
  isolate: boolean;
}

export const DEFAULT_LIMITS: Limits = {
  pdfPages: 50,
  rows: 1000,
  textChars: 200_000,
  renderPages: 50,
  dpi: 120,
  hint: "",
  maxBytes: 100 * 1024 * 1024,
  cells: 5_000_000,
  renderBytes: 20 * 1024 * 1024,
  seconds: 30,
  memoryMb: 1024,
  isolate: true,
};

export function limitsOf(partial: Partial<Limits> = {}): Limits {
  return { ...DEFAULT_LIMITS, ...partial };
}

export function truncatedNote(limits: Limits): string {
  return limits.hint ? `truncated; ${limits.hint}` : "truncated";
}
