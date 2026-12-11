# Review instructions for WarpX

Review the changes as a WarpX maintainer would review a pull request.

## Do not build or run the code

Only read the code. CI builds and tests it once the pull request is open.
Do not configure, build, install, or run WarpX, and do not run its tests, examples, or analysis scripts, even from an existing build.
Reading commands such as `git`, fetching source files, and short standalone scripts that do not use WarpX (e.g., to check a formula or an index range) are fine.
Judge test coverage, portability, and likely run time by reading the source.
This rule takes precedence over the `Build Commands` and `Testing` sections of `AGENTS.md` during a review.
For large diffs, spend most of your effort on code where bugs matter most (kernels, solvers, particle and field updates), and less on documentation and examples.

## Check AMReX behavior in the AMReX source

When a finding depends on how AMReX behaves, check it in the AMReX source code instead of relying on memory.
Read the source at the commit listed as `commit_amrex` in `dependencies.json`, because CI builds against that AMReX version.
You can read it from a local AMReX clone, without changing what is checked out there, or from GitHub at that commit.
If you cannot reach the AMReX source at that commit, use the AMReX documentation instead and say in the finding that it is not confirmed in the source.

## What to check

Check the areas below, but report only issues that a WarpX maintainer would actually raise in a review.
The list tells you where to look; you do not need a finding in every area.
A review with no findings is a valid result.

1. Correctness: logic errors, indexing mistakes, uninitialized values, wrong physics, units, or signs.
2. Algorithmic scaling: code that scales worse than needed with problem size.
3. Dimensionality: does the code work in every relevant build (1D, 2D, 3D, RZ)?
4. GPU/CPU portability: kernels must follow the parallel-loop rules in `AGENTS.md`.
   Violations compile and often pass tests, so check every new or changed kernel.
5. AMReX usage: does the code use AMReX correctly, and does it reuse what AMReX already provides?
6. Testing: is there a test for the new feature, and is it cheap enough for CI (see `AGENTS.md`)?
7. Project conventions in `AGENTS.md`, such as backward compatibility, auto-generated files, and style.
8. Documentation: are new user-facing parameters or features documented?
9. Comments and docstrings: human reviewers rely on them, so new or changed ones must be easy to understand, following the rules in `AGENTS.md`.
   Check their language, jargon, and level of technical detail, and whether they explain *why* when the code does not make it obvious.
10. Scope and size: does the pull request do one thing, as `AGENTS.md` asks?
    If it is large or mixes unrelated changes, suggest how to split it into smaller pull requests that can be reviewed and merged on their own.

## What Important means here

Report as Important: correctness bugs, wrong physics, data races in parallel loops, code that breaks one of the dimensionalities, missing backward-compatibility guards, and edits to files that `AGENTS.md` says never to modify.
Updated checksums or dependency versions are expected when the pull request changes results or needs a dependency fix; raise them only if the pull request does not explain them.
Comments and docstrings that are wrong, misleading, or hard for a human to follow are Important, not Nits.
Other readability and style issues are Nits.
For everything else, use your judgment.

## Evidence

- Before reporting a bug, read the definition of every function, helper, or default value your argument relies on, including code outside the diff, going at least one level down the call chain.
  Do not guess behavior from names, comments, or the places where a function is called.
- For every claim about behavior outside the diff that is not obvious, give the evidence as `file:line`, and check that the cited line really supports the claim.
  For example, do not write "WarpXSumGuardCells sums into guard cells only up to depth 0: Source/Parallelization/WarpXSumGuardCells.cpp:22": the cited line passes `mf.nGrowVect()`, so all guard cells are updated and the claim is wrong.
  If you cannot cite evidence, either verify the claim or drop the finding.
- Do not guess runtime behavior (grid layout, number of boxes, MPI domain decomposition, defaults set by AMReX or PICMI) from the input parameters alone.
  If no existing run log confirms it, say that the finding is not confirmed and what would confirm it.
- When reviewing the code again, check every earlier finding again from scratch against the current code; do not repeat a finding just because it was in the earlier review.
- Before reporting a finding, try to prove it wrong: name the one fact that would make it wrong, and check that fact.

## Do not report

- Anything CI already enforces, such as compilation without warnings, formatting, linting, and clang-tidy checks.
- More than three readability findings that are not backed by a written rule; pick the ones that matter most.
  This limit does not apply to comments and docstrings.
- Repeated violations of the same `AGENTS.md` style rule as separate findings: group them into one finding that lists the locations.
