---
name: warpx-review-pr
description: Review the changes on the current branch relative to `development`, as a WarpX maintainer would review a pull request.
disable-model-invocation: true
---

# Review a Pull Request

Review the changes on the current branch relative to the `development` branch, as if you were a WarpX maintainer reviewing a pull request.
The branch may be the user's own work or someone else's pull request checked out locally (e.g., with `gh pr checkout <number>`).
This is a first pass; it does not replace the user's own critical review.

If this session also wrote the code under review, say so up front and weigh your own prior choices skeptically.
The branch should be committed and up to date with `development`, so the diff reviewed here matches what other reviewers will see.

## Review procedure

Report your findings only in this chat (never on GitHub) and do not make any changes yet.

**Hard constraint:** perform only static inspection; CI builds and tests the code once the pull request is open.
Do not configure, build, install, or execute project code, and do not run tests, analysis scripts, examples, benchmarks, linters, or timing commands.
In particular, do not use `cmake`, a compiler, `pip install`, `ctest`, or `pytest`, and do not use an existing build.
Assess test coverage, portability, and likely runtime from the source alone.
This constraint overrides the `Build Commands` and `Testing` sections of `AGENTS.md` for this review.

Start by reading AGENTS.md for the project conventions (style, portability, dimensionality, backward compatibility), then identify the remote that points at github.com/BLAST-WarpX/warpx with `git remote -v` (the WarpX contributing guide names it `mainline`; it may also be `origin` or `upstream`).
Call it <upstream>, then run `git fetch <upstream> development` followed by `git diff <upstream>/development...HEAD` to see the changes.

To learn the intended purpose of the changes, read the branch's commit messages (`git log <upstream>/development..HEAD`).
Use the diff to locate the changes, then read the full changed files around each hunk before judging them: three lines of diff context is rarely enough to judge correctness.
Check that the changes are consistent with how the rest of the codebase solves similar problems.
For large diffs, spend most of the effort on correctness-critical code (kernels, solvers, particle and field updates) rather than on documentation and examples.

When a finding depends on AMReX behavior, ground it in real source rather than recalling it from memory, and read that source at the commit pinned as `commit_amrex` in `dependencies.json`, which is the AMReX version that CI builds against.
Either of these works, and the second needs no clone:

- `git -C ../amrex show <pin>:Src/...`, if that clone exists and has the commit (run `git -C ../amrex fetch origin` if it does not).
  Keep it read-only: never check out, switch, or pull in that clone, since it may hold the user's own work.
- `https://raw.githubusercontent.com/AMReX-Codes/amrex/<pin>/Src/...`, which serves any file at that exact commit.

Do not judge whether the code compiles against the pin: CI does that with `-Werror`.
If you cannot reach AMReX source at the pin, fall back to the AMReX documentation and mark the finding as **Unverified**.

Check the following, but report only issues a WarpX maintainer would actually raise in a review.
The categories are where to look, not a quota: a category with no real issue gets no item, and an empty review is a valid result.

1. Correctness: logic errors, off-by-one/index mistakes, uninitialized values, incorrect physics or units, wrong sign conventions.
2. Algorithmic scaling: flag book-keeping or data-structure logic with worse asymptotic complexity than necessary, e.g., an O(N^2) loop over lists where an O(N) or O(N log N) approach exists.
3. Dimensionality: does the code handle all relevant builds (1D, 2D, 3D, RZ) correctly, including the compile-time macros?
4. GPU/CPU portability: loops where iterations can write the same memory location must use `amrex::For`, not `amrex::ParallelFor`, as explained in AGENTS.md.
   This bug compiles and often passes tests, so check every new or changed kernel for it.
5. AMReX usage: is this the right AMReX abstraction, or does it hand-roll something AMReX already provides?
   Flag misuse that would still compile, e.g., wrong ghost-cell or index-type conventions.
6. Testing: is there a test covering the new feature?
   From static inspection alone, are its input size and apparent cost plausibly suitable for a 2-core CI runner?
7. Project conventions in AGENTS.md: backward compatibility of renamed or removed input parameters, manual edits to auto-generated files, and C++/Python style (including reformatting of unrelated code).
8. Documentation: are new user-facing parameters or features documented?
9. Scope: is anything unrelated to the stated purpose of the PR included?

## Verification rules

- Before reporting a bug, read the definition of every function, helper, or default your argument depends on, including code outside the diff (at least one call level deep).
  Do not infer behavior from names, comments, or call sites.
- Cite evidence as `file:line` for every non-obvious claim about behavior outside the diff, and check that the cited line supports the claim.
  For example, do not write "WarpXSumGuardCells sums into guard cells only up to depth 0: Source/Parallelization/WarpXSumGuardCells.cpp:22": the cited line passes `mf.nGrowVect()`, so all guard cells are updated and the claim is wrong.
  If you cannot cite it, either verify it or drop the item.
- Do not deduce runtime behavior (grid layout, number of boxes, MPI decomposition, defaults applied by AMReX/PICMI) from input parameters alone.
  If no existing run log confirms it, mark the item as **Unverified**.
- Mark each item as **Verified** (traced in the code or confirmed by an existing run log) or **Unverified** (plausible, not confirmed), and say what would confirm it.
- When re-reviewing, verify each carried-over item again from scratch against the current code; do not repeat it because it appeared in an earlier review.
- Before finishing, try to disprove each item: name the one fact that would make it wrong and check that fact.

## Output format

Output only a numbered list of review comments, with no text outside the list, except the one-line note required above when this session wrote the code.
If there are no findings, say so in one line.
Order items by priority: bugs and correctness first, then design and maintainability, then readability and style.
Report every violation of a style rule in AGENTS.md, grouping repeated violations of the same rule into one item that lists each location, with one suggestion block per contiguous range.
Report at most three readability comments that no written rule backs; pick the ones that matter most.
Within the same category, rank **Unverified** items below **Verified** ones.
Each item must have:

1. A bold title, the **Verified**/**Unverified** mark, then one line explaining the problem, ideally as a concrete counter-example.
2. A line "Select in `<file>`: <first selected line> through <last selected line> (<N> lines)", or "the line <line>" for a single line.
   Only lines visible in the diff can be selected.
3. A GitHub suggestion block, only if the comment has a concrete fix that fits in the selected lines (otherwise say "No suggestion" and why, in one line), fenced as follows so it can be pasted directly:

````markdown
~~~suggestion
<full replacement text for the selected lines>
~~~
````

Suggestion rules:

- The block contains literal replacement text, not diff syntax: no `+`, `-`, `---`, or `@@` lines.
- It replaces exactly the selected lines.
  To insert text, select the preceding line and repeat it at the top of the block.
- One file and one contiguous range per suggestion.
  Split non-contiguous changes into lettered sub-items of the same item, and merge items whose ranges overlap or touch so that no two suggestions overlap.
- Preserve the original indentation and formatting, and remove trailing whitespace on any line you touch.
- Use a `TODO` placeholder for anything you cannot determine from the code, and say so in the explanation.
- Do not force a suggestion for design-level comments; describe the change in words instead.

Keep everything concise.
