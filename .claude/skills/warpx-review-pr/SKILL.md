---
name: warpx-review-pr
description: Review the changes on the current branch relative to `development`, as a WarpX maintainer would review a pull request.
disable-model-invocation: true
---

# Review a Pull Request

Review the changes on the current branch relative to the `development` branch, as a WarpX maintainer would review a pull request.
The branch may be the user's own work or someone else's pull request checked out locally (e.g., with `gh pr checkout <number>`).
This review is a first pass; the user still needs to review the code critically.

If this session also wrote the code under review, say so at the start and be skeptical of your own earlier choices.
The branch should be committed and up to date with `development`, so that you review the same diff that other reviewers will see.

## Review procedure

Report your findings only in this chat (never on GitHub), and do not change any files yet.

**Do not build or run the project: only read the code.** CI builds and tests the code once the pull request is open.
Reading commands such as `git` and fetching source files are allowed.
Do not configure, build, install, or run project code, and do not run tests, analysis scripts, examples, benchmarks, linters, or timing commands.
In particular, do not use `cmake`, a compiler, `pip install`, `ctest`, or `pytest`, and do not use an existing build.
Judge test coverage, portability, and likely run time by reading the source.
This rule takes precedence over the `Build Commands` and `Testing` sections of `AGENTS.md` during this review.

Steps:

1. Read `AGENTS.md` for the project conventions (style, portability, dimensionality, backward compatibility).
2. Run `git remote -v` and find the remote that points to github.com/BLAST-WarpX/warpx.
   The WarpX contributing guide calls it `mainline`, but it may also be called `origin` or `upstream`.
   Below, it is called `<upstream>`.
3. Run `git fetch <upstream> development`, then `git diff <upstream>/development...HEAD` to see the changes.
4. Read the branch's commit messages (`git log <upstream>/development..HEAD`) to learn what the changes are meant to do.
5. Use the diff to find the changes, then read the full changed files around each hunk before judging them.
   The three lines of context in a diff are rarely enough to tell whether the code is correct.
6. Check that the changes solve problems the same way the rest of the codebase solves similar problems.

For large diffs, spend most of your effort on code where bugs matter most (kernels, solvers, particle and field updates), and less on documentation and examples.

When a finding depends on how AMReX behaves, check it in the AMReX source code instead of relying on memory.
Read the source at the commit listed as `commit_amrex` in `dependencies.json`, because CI builds against that AMReX version.
Below, this commit is called `<pin>`.
Either of these works (the second does not need a local clone):

- `git -C ../amrex show <pin>:Src/...`, if that clone exists and has the commit (run `git -C ../amrex fetch origin` if it does not).
  Only read from that clone: never check out, switch branches, or pull in it, because it may contain the user's own work.
- `https://raw.githubusercontent.com/AMReX-Codes/amrex/<pin>/Src/...`, which returns any file at that exact commit.

Do not try to judge whether the code compiles against `<pin>`: CI checks that with `-Werror`.
If you cannot reach the AMReX source at `<pin>`, use the AMReX documentation instead and mark the finding as **Unverified**.

Check the areas below, but report only issues that a WarpX maintainer would actually raise in a review.
The list tells you where to look; you do not need a finding in every area.
Skip areas with no real issue. A review with no findings is a valid result.

1. Correctness: logic errors, off-by-one and indexing mistakes, uninitialized values, wrong physics or units, wrong signs.
2. Algorithmic scaling: bookkeeping or data-structure code that scales worse than needed, e.g., an O(N^2) loop over lists where an O(N) or O(N log N) approach exists.
3. Dimensionality: does the code work correctly in every relevant build (1D, 2D, 3D, RZ), including the compile-time macros?
4. GPU/CPU portability: loops where different iterations can write to the same memory location must use `amrex::For`, not `amrex::ParallelFor` (see `AGENTS.md`).
   This bug compiles and often passes tests, so check every new or changed kernel for it.
5. AMReX usage: does the code use the right AMReX tool, or does it rewrite something AMReX already provides?
   Point out misuse that still compiles, e.g., wrong ghost-cell or index-type conventions.
6. Testing: is there a test for the new feature?
   Judging from the source alone, do the test's problem size and expected cost look small enough for a 2-core CI runner?
7. Project conventions in `AGENTS.md`: backward compatibility for renamed or removed input parameters, manual edits to auto-generated files, and C++/Python style (including reformatting of unrelated code).
8. Documentation: are new user-facing parameters or features documented?
9. Scope: does the PR include anything unrelated to its stated purpose?

## Verification rules

- Before reporting a bug, read the definition of every function, helper, or default value your argument relies on, including code outside the diff, going at least one level down the call chain.
  Do not guess behavior from names, comments, or the places where a function is called.
- For every claim about behavior outside the diff that is not obvious, give the evidence as `file:line`, and check that the cited line really supports the claim.
  For example, do not write "WarpXSumGuardCells sums into guard cells only up to depth 0: Source/Parallelization/WarpXSumGuardCells.cpp:22": the cited line passes `mf.nGrowVect()`, so all guard cells are updated and the claim is wrong.
  If you cannot cite evidence, either verify the claim or drop the item.
- Do not guess runtime behavior (grid layout, number of boxes, MPI domain decomposition, defaults set by AMReX or PICMI) from the input parameters alone.
  If no existing run log confirms it, mark the item as **Unverified**.
- Mark each item as **Verified** (traced in the code or confirmed by an existing run log) or **Unverified** (plausible but not confirmed), and say what would confirm it.
- When reviewing the code again, check every item from the earlier review again from scratch against the current code; do not repeat an item just because it was in the earlier review.
- Before finishing, try to prove each item wrong: name the one fact that would make it wrong, and check that fact.

## Output format

Output only a numbered list of review comments, with no text outside the list.
The only exception is the one-line note at the start when this session wrote the code (see above).
If there are no findings, say so in one line.

Order the items by priority: bugs and correctness first, then design and maintainability, then readability and style.
Within the same priority, put **Unverified** items after **Verified** ones.
Report every violation of a style rule in `AGENTS.md`.
Group repeated violations of the same rule into one item that lists every location, with one suggestion block per contiguous range of lines.
Report at most three readability comments that are not backed by a written rule; pick the ones that matter most.

Each item must have:

1. A bold title, the **Verified** or **Unverified** mark, and one line explaining the problem, ideally with a concrete example where the code fails.
2. A line "Select in `<file>`: <first selected line> through <last selected line> (<N> lines)", or "Select in `<file>`: the line <line>" for a single line.
   You can only select lines that appear in the diff.
3. A GitHub suggestion block, but only if the comment has a concrete fix that fits within the selected lines.
   Otherwise, write "No suggestion" and give the reason in one line.
   Fence the block as follows, so that it can be pasted directly into GitHub:

````markdown
~~~suggestion
<full replacement text for the selected lines>
~~~
````

Suggestion rules:

- The block contains the literal replacement text, not a diff: no lines starting with `+`, `-`, `---`, or `@@`.
- The block replaces exactly the selected lines.
  To insert new text, select the line before it and repeat that line at the top of the block.
- Each suggestion covers one file and one contiguous range of lines.
  Split changes to separate ranges into lettered sub-items of the same item (a, b, c, ...).
  Merge items whose ranges overlap or touch, so that no two suggestions overlap.
- Keep the original indentation and formatting, and remove trailing whitespace from any line you change.
- Use a `TODO` placeholder for anything you cannot determine from the code, and say so in the explanation.
- Do not force a suggestion for design-level comments; describe the change in words instead.

Keep everything concise.
