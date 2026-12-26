# Repository instructions

## After merging a pull request into main

1. Run `git fetch --prune origin` and fast-forward a clean local `main` to
   `origin/main` with `git merge --ff-only origin/main`.
2. Remove clean linked worktrees used for completed work and prune stale worktree
   registrations with `git worktree prune`. Keep worktrees with uncommitted work.
3. Delete local and GitHub topic branches once their tips are reachable from
   `origin/main` and no open pull request uses them. Keep branches with unmerged
   commits, and prune the deleted remote-tracking refs with `git fetch --prune origin`.
4. Verify that local `main` matches `origin/main`.
