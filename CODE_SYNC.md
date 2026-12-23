# CPU / GPU code synchronization

Repository: https://github.com/time-northern/ContextFlow-victr-sync (private)

Shared branch: `experiments/victr-retrieval`

## Authenticate on each machine

Use GitHub CLI with an account that can access the repository. The CLI is
also available on the shared Bitahub mount if `gh` is not installed locally.

```bash
/context-flow-storage/contextflow/tools/github-cli/gh auth login --hostname github.com --git-protocol https --web
/context-flow-storage/contextflow/tools/github-cli/gh auth setup-git
```

## First clone on the GPU machine

```bash
git clone --recurse-submodules --branch experiments/victr-retrieval \
  https://github.com/time-northern/ContextFlow-victr-sync.git ContextFlow-victr
cd ContextFlow-victr
```

If `ContextFlow-victr` already exists, preserve its local edits and reuse its
worktree. The original CPU worktree uses the `sync` remote; new clones use
`origin`. To connect an existing worktree that has no `sync` remote yet:

```bash
git remote add sync https://github.com/time-northern/ContextFlow-victr-sync.git
git fetch sync
```

After reviewing the local changes and switching to `experiments/victr-retrieval`,
configure the upstream and incorporate the latest shared changes:

```bash
git branch --set-upstream-to=sync/experiments/victr-retrieval
git pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
```

If the branch is absent locally, create it with
`git switch --track sync/experiments/victr-retrieval` before pulling.

## Synchronize changes in either direction

Before editing or launching a new inference run:

```bash
git status --short --branch
git pull --ff-only
git rev-parse HEAD
```

After making and testing changes, review and commit the relevant files:

```bash
git status --short
git diff
git add <changed-files>
git commit -m "Describe the change"
git push
```

Commit or preserve local edits before pulling. If both machines create commits,
reconcile the histories before pushing; do not force-push to synchronize them.
The commit printed by `git rev-parse HEAD` identifies the code used for a run.
Restart an inference process to load source changes.

## Machine-local resources

Git synchronizes source, scripts, documentation, and dependency definitions.
Virtual environments, checkpoints, datasets, caches, logs, and inference output
remain outside version control and must be installed or provisioned separately.
Keep credentials in environment variables or an ignored `.env` file.

`env.sh`, `scripts/setup_storage.py`, and the storage recovery scripts describe
the existing Bitahub host and require its `/context-flow-storage` mount and
local runtime setup. A fresh clone does not recreate those resources. See
`ENVIRONMENT_SETUP.md` and `STORAGE_LAYOUT.md` before using these scripts on
another machine. The original model dependencies are in `pyproject.toml` and
`uv.lock`; LIBERO has a separate environment under `examples/libero`.
