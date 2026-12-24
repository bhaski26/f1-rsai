import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";

const METADATA_URL =
  "https://api.jolpi.ca/data/dumps/download/";

const DELAYED_URL =
  "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv";

const MAX_DUMP_BYTES = 128 * 1024 * 1024;

const curl = process.platform === "win32" ? "curl.exe" : "curl";
const tar = process.platform === "win32" ? "tar.exe" : "tar";

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {
    encoding: "utf8",
    maxBuffer: 8 * 1024 * 1024,
    ...options,
  });

  if (result.error) {
    throw result.error;
  }

  if (result.status !== 0) {
    throw new Error(
      command + " failed: " + result.stderr,
    );
  }

  return result.stdout;
}

const curlOptions = [
  "--fail",
  "--silent",
  "--show-error",
  "--location",
  "--proto", "=https",
  "--proto-redir", "=https",
  "--retry", "2",
  "--retry-delay", "3",
  "--connect-timeout", "30",
  "--max-time", "180",
];

function firstLines(archive, entry) {
  return new Promise((resolve, reject) => {
    const child = spawn(
      tar,
      ["-xOf", archive, "--", entry],
      { stdio: ["ignore", "pipe", "pipe"] },
    );

    let prefix = "";
    let stderr = "";
    let complete = false;

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");

    child.stdout.on("data", (chunk) => {
      if (complete) {
        return;
      }

      prefix += chunk;

      if (
        prefix.split(/\r?\n/).length >= 3 ||
        prefix.length >= 16384
      ) {
        complete = true;
        child.kill();
      }
    });

    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });

    child.on("error", reject);

    child.on("close", (code) => {
      if (code !== 0 && !complete) {
        reject(new Error("CSV inspection failed: " + stderr));
        return;
      }

      const lines = prefix.split(/\r?\n/);

      resolve({
        header: lines[0]?.replace(/^\uFEFF/, "") ?? "",
        first_row: (lines[1] ?? "").slice(0, 3000),
      });
    });
  });
}

const directory = fs.mkdtempSync(
  path.join(os.tmpdir(), "f1-rsai-jolpica-"),
);

try {
  console.log("Reading official Jolpica dump metadata...");

  const metadata = JSON.parse(
    run(curl, [
      ...curlOptions,
      "--max-filesize", "1048576",
      METADATA_URL,
    ]),
  );

  const dump = metadata.delayed_dumps?.csv;

  assert.ok(dump, "No delayed CSV dump is available.");

  assert.match(
    dump.file_hash,
    /^[0-9a-f]{64}$/,
    "Invalid published dump checksum.",
  );

  assert.ok(
    Number.isSafeInteger(dump.file_size) &&
      dump.file_size > 0 &&
      dump.file_size <= MAX_DUMP_BYTES,
    "Dump exceeds the configured size budget.",
  );

  assert.ok(
    Number.isFinite(Date.parse(dump.uploaded_at)),
    "Invalid dump publication timestamp.",
  );

  console.log(JSON.stringify({
    source: "Jolpica-F1",
    license: "CC BY-NC-SA 4.0",
    access_tier: "delayed_noncommercial",
    uploaded_at: dump.uploaded_at,
    file_bytes: dump.file_size,
    expected_sha256: dump.file_hash,
    delay_days: metadata.delay_days,
  }, null, 2));

  const archive = path.join(directory, "official-dump");

  console.log("\nDownloading official delayed database dump...");

  run(curl, [
    ...curlOptions,
    "--max-filesize", String(MAX_DUMP_BYTES),
    "--output", archive,
    DELAYED_URL,
  ]);

  const bytes = fs.readFileSync(archive);

  assert.equal(
    bytes.length,
    dump.file_size,
    "Database dump size differs from its published metadata.",
  );

  const checksum = createHash("sha256")
    .update(bytes)
    .digest("hex");

  assert.equal(
    checksum,
    dump.file_hash,
    "Database dump checksum verification failed.",
  );

  console.log("Official database dump integrity: PASSED.");

  const entries = run(tar, ["-tf", archive])
    .split(/\r?\n/)
    .filter((entry) => /\.csv$/i.test(entry));

  assert.ok(entries.length > 0, "No CSV tables found.");

  console.log("\n=== VERIFIED CSV TABLE SCHEMAS ===");

  for (const entry of entries) {
    assert.ok(
      !entry.startsWith("-") &&
      !entry.includes("\0") &&
      entry.length < 512,
      "Unsafe archive member name.",
    );

    console.log(JSON.stringify({
      table_file: entry,
      ...await firstLines(archive, entry),
    }));
  }

  console.log("\n=== DATABASE ACQUISITION PROBE ===");

  console.log(JSON.stringify({
    status: "passed",
    source: "jolpica",
    csv_tables: entries.length,
    dump_sha256: checksum,
    uploaded_at: dump.uploaded_at,
    source_license: "CC BY-NC-SA 4.0",
    network_source: DELAYED_URL,
    database_import_performed: false,
    fastf1_acquisition_performed: false,
  }, null, 2));
} finally {
  fs.rmSync(directory, { recursive: true, force: true });
}
