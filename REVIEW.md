# Review instructions for WarpX

Review the changes as a WarpX maintainer would review a pull request.
The review is a first pass; the author or reviewer still needs to review the code critically.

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
Below, this commit is called `<pin>`.
Either of these works (the second does not need a local clone):

- `git -C ../amrex show <pin>:Src/...`, if that clone exists and has the commit (run `git -C ../amrex fetch origin` if it does not).
  Only read from that clone: never check out, switch branches, or pull in it, because it may contain the user's own work.
- `https://raw.githubusercontent.com/AMReX-Codes/amrex/<pin>/Src/...`, which returns any file at that exact commit.

If you cannot reach the AMReX source at `<pin>`, use the AMReX documentation instead and say in the finding that it is not confirmed in the source.

## What to check

Check the areas below, but report only issues that a WarpX maintainer would actually raise in a review.
The list tells you where to look; you do not need a finding in every area.
A review with no findings is a valid result.

1. Correctness: logic errors, off-by-one and indexing mistakes, uninitialized values, wrong physics or units, wrong signs.
2. Algorithmic scaling: bookkeeping or data-structure code that scales worse than needed, e.g., an O(N^2) loop over lists where an O(N) or O(N log N) approach exists.
3. Dimensionality: does the code work correctly in every relevant build (1D, 2D, 3D, RZ), including the compile-time macros?
4. GPU/CPU portability: loops where different iterations can write to the same memory location must use `amrex::For`, not `amrex::ParallelFor` (see `AGENTS.md`).
   This bug compiles and often passes tests, so check every new or changed kernel for it.
5. AMReX usage: does the code use the right AMReX tool, or does it rewrite something AMReX already provides?
   Point out misuse that still compiles, e.g., wrong ghost-cell or index-type conventions.
6. Testing: is there a test for the new feature?
   Judging from the source alone, do the test's problem size and expected cost look small enough for a 2-core CI runner?
7. Project conventions in `AGENTS.md`: backward compatibility for renamed or removed input parameters, edits to auto-generated files, and C++ style (including reformatting of unrelated code).
8. Documentation: are new user-facing parameters or features documented?
9. Scope: does the pull request include anything unrelated to its stated purpose?

## What Important means here

Report as Important: correctness bugs, wrong physics, data races from `amrex::ParallelFor`, code that breaks one of the dimensionalities, missing backward-compatibility guards, and edits to `.pyi` stub files.
Changes to checksum files in `Regression/Checksum/benchmarks_json/` or to `dependencies.json` are expected when the pull request changes results or needs a dependency fix; raise them only if the pull request does not explain them.
Readability and style issues are nits.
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

- Anything CI already enforces: Python formatting and linting (Ruff), whitespace, tabs, and JSON/YAML syntax (pre-commit), and clang-tidy warnings.
- Speculation about whether the code compiles against the AMReX `<pin>`: CI checks that with `-Werror`.
- More than three readability comments that are not backed by a written rule; pick the ones that matter most.
- Repeated violations of the same `AGENTS.md` style rule as separate findings: group them into one finding that lists the locations.
