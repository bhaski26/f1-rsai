import {
  existsSync,
  mkdtempSync,
  rmSync,
} from "node:fs";

import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const frontend = fileURLToPath(new URL("../", import.meta.url));
const repository = fileURLToPath(new URL("../../", import.meta.url));

const output = join(
  frontend,
  "server",
  "researchSnapshot.generated.js",
);

function run(command, args, cwd = frontend) {
  console.log("\n=== " + command + " " + args.join(" ") + " ===");

  const result = spawnSync(command, args, {
    cwd,
    stdio: "inherit",
  });

  if (result.error) {
    throw result.error;
  }

  if (result.status !== 0) {
    throw new Error(
      command + " failed with exit code " + result.status,
    );
  }
}

function findPython() {
  for (const command of [
    "python3.12",
    "python3.11",
    "python3",
    "python",
  ]) {
    const version = spawnSync(
      command,
      [
        "-c",
        "import sys; print(str(sys.version_info.major)+'.'+str(sys.version_info.minor))",
      ],
      { encoding: "utf8" },
    );

    if (
      version.status === 0 &&
      ["3.11", "3.12"].includes(version.stdout.trim())
    ) {
      return command;
    }
  }

  throw new Error(
    "The cloud builder requires Python 3.11 or 3.12.",
  );
}

function prepare() {
  if (!existsSync(join(repository, "pyproject.toml"))) {
    throw new Error(
      "Enable source files outside the frontend root in Vercel.",
    );
  }

  const directory = mkdtempSync(
    join(tmpdir(), "f1-rsai-release-"),
  );

  try {
    const environment = join(directory, "venv");

    run(findPython(), ["-m", "venv", environment]);

    const python = process.platform === "win32"
      ? join(environment, "Scripts", "python.exe")
      : join(environment, "bin", "python");

    run(python, [
      "-m",
      "pip",
      "install",
      "--disable-pip-version-check",
      "--no-input",
      "-c",
      join(frontend, "scripts", "release-constraints.txt"),
      repository,
    ]);

    run(python, ["-m", "pip", "check"]);

    run(python, [
      "-m",
      "f1_rsai.dashboard.dashboard_release",
      "--output",
      output,
    ]);
  } finally {
    rmSync(directory, {
      recursive: true,
      force: true,
    });
  }
}

const mode = process.argv[2];

if (mode === "--prepare") {
  prepare();
} else if (mode === "--build") {
  if (!existsSync(output)) {
    prepare();
  }

  run(process.execPath, [
    "--test",
    "scripts/test-release-api.mjs",
    "scripts/test-public-history.mjs",
  ]);

  run("npm", ["run", "typecheck"]);
  run("npm", ["run", "lint"]);
  run("npm", ["test"]);
  run("npm", ["audit", "--audit-level=low"]);
  run("npm", ["run", "build"]);

  console.log("\nF1-RSAI v1.0.0 cloud build passed.");
} else {
  throw new Error("Expected --prepare or --build.");
}
