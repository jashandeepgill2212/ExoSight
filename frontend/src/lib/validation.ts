import type { ParsedWindowResult } from "./types";

export const EXPECTED_LENGTH = 101;
export const EXPECTED_CHANNELS = 2;
export const MAX_UPLOAD_BYTES = 256 * 1024; // 256 KB strict safety limit for a single (2, 101) CSV.

function parseStrictFiniteNumber(raw: string, context: string): number {
  const trimmed = raw.trim();
  if (trimmed === "") {
    throw new Error(`${context}: blank/missing value.`);
  }
  const lower = trimmed.toLowerCase();
  if (lower === "nan" || lower === "inf" || lower === "-inf" || lower === "infinity" || lower === "-infinity") {
    throw new Error(`${context}: non-finite value "${trimmed}" is not allowed.`);
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    throw new Error(`${context}: "${trimmed}" is not a valid finite number.`);
  }
  return num;
}

/**
 * Validate a pasted/typed sequence of exactly 101 finite numeric values.
 * Accepts comma-, whitespace-, or newline-separated numbers.
 */
export function parseChannelText(text: string, channelLabel: string): number[] {
  const tokens = text
    .trim()
    .split(/[\s,;]+/)
    .filter((t) => t.length > 0);

  if (tokens.length !== EXPECTED_LENGTH) {
    throw new Error(
      `${channelLabel} must contain exactly ${EXPECTED_LENGTH} numeric values (found ${tokens.length}).`
    );
  }

  return tokens.map((tok, i) =>
    parseStrictFiniteNumber(tok, `${channelLabel} point ${i}`)
  );
}

/**
 * Validate two structured channel text fields into a (2, 101) matrix.
 */
export function validateManualChannels(ch0Text: string, ch1Text: string): ParsedWindowResult {
  try {
    const ch0 = parseChannelText(ch0Text, "Channel 0");
    const ch1 = parseChannelText(ch1Text, "Channel 1");
    return {
      ok: true,
      window: [ch0, ch1],
      summary: `Validated manual input: 2 channels × ${EXPECTED_LENGTH} finite values.`,
    };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : "Invalid numeric input.",
    };
  }
}

/**
 * Validate an uploaded CSV file containing ONE preprocessed (2, 101) transit window.
 *
 * Supported CSV layouts (strictly checked):
 * 1. Column layout (with header): 101 data rows with columns:
 *    - [index,] ch0_shape_normalized_flux, ch1_signed_log_relative_flux
 *    - OR exactly 2 numeric columns (ch0, ch1)
 * 2. Row layout (no header or 2 rows): exactly 2 rows of 101 numeric values each.
 *
 * Rejects FITS/binary files, wrong row/column counts, extra columns, NaN/Inf, and non-numeric values.
 */
export function validateWindowCsv(
  fileName: string,
  fileSizeBytes: number,
  content: string
): ParsedWindowResult {
  const lowerName = fileName.toLowerCase();
  if (lowerName.endsWith(".fits") || lowerName.endsWith(".fit") || lowerName.endsWith(".fz")) {
    return {
      ok: false,
      error:
        "Raw Kepler FITS files are not supported by the prediction endpoint. Upload a preprocessed CSV containing exactly 2 channels × 101 numeric points.",
    };
  }
  if (!lowerName.endsWith(".csv")) {
    return {
      ok: false,
      error: "Only .csv files are accepted for preprocessed transit window upload.",
    };
  }
  if (fileSizeBytes === 0) {
    return { ok: false, error: "Uploaded CSV file is empty." };
  }
  if (fileSizeBytes > MAX_UPLOAD_BYTES) {
    return {
      ok: false,
      error: `CSV file is too large (${(fileSizeBytes / 1024).toFixed(1)} KB). Maximum allowed size is ${MAX_UPLOAD_BYTES / 1024} KB.`,
    };
  }
  if (content.includes("\u0000")) {
    return {
      ok: false,
      error: "File appears to contain binary data rather than plain-text CSV.",
    };
  }

  const lines = content
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("#"));

  if (lines.length === 0) {
    return { ok: false, error: "CSV contains no data rows." };
  }

  const rows = lines.map((line) => line.split(",").map((cell) => cell.trim()));
  const firstRow = rows[0];

  try {
    // Layout 2: exactly 2 rows of 101 numeric values (row 0 = ch0, row 1 = ch1).
    if (rows.length === EXPECTED_CHANNELS && firstRow.length === EXPECTED_LENGTH) {
      if (rows[1].length !== EXPECTED_LENGTH) {
        throw new Error(
          `Row layout expects ${EXPECTED_LENGTH} values in row 2 (found ${rows[1].length}).`
        );
      }
      const ch0 = rows[0].map((v, i) => parseStrictFiniteNumber(v, `Row 1, col ${i + 1}`));
      const ch1 = rows[1].map((v, i) => parseStrictFiniteNumber(v, `Row 2, col ${i + 1}`));
      return {
        ok: true,
        window: [ch0, ch1],
        summary: `Validated row-oriented CSV "${fileName}": 2 channels × ${EXPECTED_LENGTH} points.`,
      };
    }

    // Layout 1: column layout with optional header row.
    const firstRowIsHeader = firstRow.some((cell) => {
      if (cell === "") return true;
      return !Number.isFinite(Number(cell));
    });

    const header = firstRowIsHeader ? firstRow.map((h) => h.toLowerCase()) : null;
    const dataRows = firstRowIsHeader ? rows.slice(1) : rows;

    if (dataRows.length !== EXPECTED_LENGTH) {
      throw new Error(
        `Column-oriented CSV must have exactly ${EXPECTED_LENGTH} data rows (found ${dataRows.length}). ` +
          `Alternatively, upload 2 rows of ${EXPECTED_LENGTH} comma-separated values.`
      );
    }

    let ch0Idx = 0;
    let ch1Idx = 1;

    if (header) {
      const explicitCh0 = header.indexOf("ch0_shape_normalized_flux");
      const explicitCh1 = header.indexOf("ch1_signed_log_relative_flux");
      if (explicitCh0 !== -1 && explicitCh1 !== -1) {
        if (header.length !== 2 && header.length !== 3) {
          throw new Error(
            `Expected 2 channel columns (or index + 2 channel columns), found ${header.length} columns.`
          );
        }
        ch0Idx = explicitCh0;
        ch1Idx = explicitCh1;
      } else if (header.length === 2) {
        ch0Idx = 0;
        ch1Idx = 1;
      } else if (header.length === 3 && (header[0] === "index" || header[0] === "bin" || header[0] === "t")) {
        ch0Idx = 1;
        ch1Idx = 2;
      } else {
        throw new Error(
          `Unsupported CSV header (${header.join(", ")}). Expected columns: "ch0_shape_normalized_flux,ch1_signed_log_relative_flux" (optionally preceded by "index").`
        );
      }
    } else if (dataRows[0].length !== EXPECTED_CHANNELS) {
      throw new Error(
        `Headerless column CSV must have exactly 2 columns (found ${dataRows[0].length}).`
      );
    }

    const expectedColCount = header ? header.length : EXPECTED_CHANNELS;
    const ch0: number[] = [];
    const ch1: number[] = [];

    for (let i = 0; i < dataRows.length; i++) {
      const row = dataRows[i];
      if (row.length !== expectedColCount) {
        throw new Error(
          `Row ${i + 1} has ${row.length} columns; expected ${expectedColCount}.`
        );
      }
      ch0.push(parseStrictFiniteNumber(row[ch0Idx], `Row ${i + 1}, ch0`));
      ch1.push(parseStrictFiniteNumber(row[ch1Idx], `Row ${i + 1}, ch1`));
    }

    return {
      ok: true,
      window: [ch0, ch1],
      summary: `Validated column-oriented CSV "${fileName}": 2 channels × ${EXPECTED_LENGTH} points.`,
    };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : "CSV validation failed.",
    };
  }
}
