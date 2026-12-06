/** Deterministic UTF-16 code-unit string comparator without ICU locale collation overhead. */
export function compareAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}
