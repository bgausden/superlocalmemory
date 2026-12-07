# Rollback kit — pipx venv snapshots (code only, no data)

Live `slm` runs from a **copied** (non-editable) pipx venv, so `main`
changes reach the daemon only via file overlay. These tarballs are the
pre-overlay states, kept here (repo dir persists; `/tmp` does not).
`*.tgz` files are git-ignored on purpose — 14 MB of reinstallable
bytes do not belong in history. The procedures below are the durable
part.

## Contents

| File | State it restores |
|---|---|
| `venv-pre-effort-4.1.17.tgz` | Pristine 4.1.17 (pre-experiment — full revert) |
| `venv-effort-tier-pre-unify.tgz` | Effort-tiering, pre-unification |
| `slm_effort_ab.out` | A/B harness evidence (32 live calls) |
| `slm_unify_tests.out` | Full-suite run evidence |

## Restore (full)

```bash
SP=/Users/barryg/.local/pipx/venvs/superlocalmemory/lib/python3.14/site-packages/superlocalmemory
tar -xzf ops/rollback/venv-pre-effort-4.1.17.tgz -C /tmp
cp -r /tmp/slm-venv-pre-sync-backup/. "$SP/"
find "$SP" -name "__pycache__" -type d -prune -exec rm -rf {} +
slm serve stop && slm serve start
slm recall "rollback check" --json
```

## Soft off-switch (no reinstall)

```bash
slm config set llm.reasoning_effort ""   # unset → provider default
```

## Source of truth

Venv snapshots are a convenience. The reproducible record is git:
effort tiering is on `main` as the reviewed port `b3e8beaf`
(`feat(llm): llm.reasoning_effort reaches the outgoing OpenRouter request`).
The pre-port commits (`4d9a98df` and related) are kept only on
`backup/main-pre-rebase-20261207-161924`. See `git log --oneline` on `main`.
