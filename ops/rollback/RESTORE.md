# Rollback kit — pipx venv snapshots (code only, no data)

Live `slm` runs from a **copied** (non-editable) pipx venv, so `main`
changes reach the daemon only via file overlay. These tarballs are the
pre-overlay states. The repo dir persists; `/tmp` does not, so every
restore extracts into `$HOME/slm-restore-work`, not `/tmp`.
`*.tgz` files are git-ignored on purpose — reinstallable bytes do not
belong in history. The procedures below are the durable part.

Paths used below:

```bash
REPO=/Users/barryg/Git/superlocalmemory
SITE=/Users/barryg/.local/pipx/venvs/superlocalmemory/lib/python3.14/site-packages
SP=$SITE/superlocalmemory          # the installed package directory
WORK=$HOME/slm-restore-work        # extraction scratch; delete after a restore
```

## Contents

| File | State it restores |
|---|---|
| `venv-pre-main-overlay-4.2.35.tgz` | Installed 4.2.35 **before** the `main` c1bcc948 overlay (2026-12-07). Current-state rollback. Top dir: `superlocalmemory/` |
| `venv-pre-effort-4.1.17.tgz` | Pristine 4.1.17 (pre-experiment — full revert). Top dir: `slm-venv-pre-sync-backup/` |
| `venv-effort-tier-pre-unify.tgz` | Effort-tiering, pre-unification. Top dir: `slm-venv-pre-unify-backup/` |
| `venv-pre-erase-fix-4.1.17.tgz` | 4.1.17 before the erase fix |
| `slm_effort_ab.out` | Earlier A/B harness evidence (32 live calls) |
| `slm_effort_ab_20261207.out` | A/B on `main` c1bcc948, 2026-12-07: 8/8 verdict agreement, truncation default 1/16 vs low 2/16, mean reasoning tokens 248 vs 216 |
| `slm_unify_tests.out` | Full-suite run evidence |

## Restart the daemon

The daemon runs under the launchd job `com.superlocalmemory.lan`
(`KeepAlive: true`). Restart it with launchd, not by hand:

```bash
launchctl kickstart -k "gui/$(id -u)/com.superlocalmemory.lan"
sleep 15 && slm serve status
```

Check the PID changed and `slm serve status` says RUNNING.
(`slm serve stop && slm serve start` was the old step. It has not been
checked against the KeepAlive job, so prefer `kickstart`.)

## Restore to the state before the 2026-12-07 overlay (current state)

Use this to undo the `main` c1bcc948 overlay and return to installed 4.2.35
as it was before. The restore is exact: `--delete` removes files the overlay
added.

```bash
mkdir -p "$WORK"
tar -xzf "$REPO/ops/rollback/venv-pre-main-overlay-4.2.35.tgz" -C "$WORK"
# Dry run first (-c compares content, not timestamps): expect 7 `>fcst`
# lines (the port files) and `*deleting runtimes/locks/.gitkeep`.
rsync -a -c --delete -n -i --exclude '__pycache__' "$WORK/superlocalmemory/" "$SP/"
# Apply.
rsync -a -c --delete --exclude '__pycache__' "$WORK/superlocalmemory/" "$SP/"
find "$SP" -name "__pycache__" -type d -prune -exec rm -rf {} +
launchctl kickstart -k "gui/$(id -u)/com.superlocalmemory.lan"
sleep 15 && slm serve status
slm recall "rollback check" --json
rm -rf "$WORK"
```

## Restore to pristine 4.1.17 (full revert)

```bash
mkdir -p "$WORK"
tar -xzf "$REPO/ops/rollback/venv-pre-effort-4.1.17.tgz" -C "$WORK"
rsync -a -c --delete -n -i "$WORK/slm-venv-pre-sync-backup/" "$SP/"   # dry run
rsync -a -c --delete "$WORK/slm-venv-pre-sync-backup/" "$SP/"
find "$SP" -name "__pycache__" -type d -prune -exec rm -rf {} +
launchctl kickstart -k "gui/$(id -u)/com.superlocalmemory.lan"
sleep 15 && slm serve status
slm recall "rollback check" --json
rm -rf "$WORK"
```

## Soft off-switch (no reinstall)

```bash
slm config set llm.reasoning_effort ""   # unset → provider default
```

Effort tiering then runs at the provider default. The daemon picks this up
on the next request. A restart is not needed, but check the config value
with `slm config get llm.reasoning_effort` if unsure.

## Overlay log

- **2026-12-07:** overlaid `main` c1bcc948 (source = `$REPO` main checkout
  `src/superlocalmemory/`, via `rsync -a --exclude __pycache__`, no
  `--delete`) onto `$SP`. Pre-overlay backup:
  `venv-pre-main-overlay-4.2.35.tgz`. Dry run showed 7 port files
  (`cli/commands.py`, `core/config.py`, `core/summarizer.py`,
  `infra/data_root.py`, `llm/backbone.py`, `retrieval/agentic.py`,
  `server/routes/chat.py`) plus `runtimes/locks/.gitkeep`. The LAN files
  already matched. Restart via `kickstart`: PID 29667 → 51620. Smoke
  test: `slm recall "rollback check" --json` returned results.

## Source of truth

Venv snapshots are a convenience. The reproducible record is git:
effort tiering is on `main` as the reviewed port `b3e8beaf`
(`feat(llm): llm.reasoning_effort reaches the outgoing OpenRouter request`).
The LAN fixes are on `main` via merge `250bffb1`. The pre-port
commits (`4d9a98df` and related) are kept only on
`backup/main-pre-rebase-20261207-161924`. See `git log --oneline` on `main`.
