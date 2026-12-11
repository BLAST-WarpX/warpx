.. _developers-llm:

LLM-Assisted WarpX Development
==============================

Large Language Models (LLMs) can assist with WarpX development tasks such as navigating the codebase, understanding existing implementations, writing new features, debugging, adding tests, and preparing pull requests.
This guide documents how the WarpX repository is configured for LLM-based coding assistants and how to get the most out of them.

.. important::

   You are responsible for every contribution you make, whether you wrote it yourself or an LLM generated it.
   Please read the :ref:`AI policy in our contributing guidelines <developers-contributing-ai>` before you open a pull request.

.. note::

   This section is not understood as an endorsement of any of the listed (or unlisted) coding assistants or MCP services.
   Contributions to this section documenting further services, clients, skills, etc. are encouraged.

.. tip::

   When working with LLM coding assistants, keep in mind that *"most best practices are based on one constraint: [the] context window fills up fast, and performance degrades as it fills"* (`Claude Code Best Practices <https://code.claude.com/docs/en/best-practices>`__).
   Keep instructions concise, use plan modes, break complex tasks into focused sessions, and provide targeted context rather than overwhelming the assistant with information.


AGENTS.md / CLAUDE.md
---------------------

The repository includes an ``AGENTS.md`` file at its root (as well as a ``CLAUDE.md``, which directly points to ``AGENTS.md``.)
These files are automatically loaded by LLM coding assistants (Claude Code reads ``CLAUDE.md``; other tools such as OpenAI Codex CLI read ``AGENTS.md``) to provide project-specific instructions.

The file contains in a compressed form instructions for an LLM agent:
With this file present, an LLM assistant working inside the WarpX repository will automatically know how to build, test, and style code without being told each time.

To update these instructions, edit ``AGENTS.md``.
Keep this file under 300 lines to preserve LLM context.


Skills
------

WarpX defines reusable *skills* in the ``.claude/skills/`` directory.
Skills are scripted workflows that an LLM assistant can execute on demand, automating multi-step tasks that follow a fixed procedure.

All WarpX skills use the prefix ``warpx-`` for easy discovery (start typing ``/warpx`` to see them).

Currently available skills:

``/warpx-answer-user-question``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Drafts a response to a WarpX user question from a GitHub issue, discussion, or email.

Usage (in Claude Code):

.. code-block:: text

   /warpx-answer-user-question https://github.com/BLAST-WarpX/warpx/discussions/1234

The skill will:

#. Fetch the question from the provided URL (or use a pasted question directly).
#. Categorize the question (installation, input parameters, diagnostics, physics, etc.).
#. Search the WarpX source code, documentation, and past issues for relevant information.
#. Draft a response in the style of an experienced WarpX developer.
#. Present the draft for review before posting.

``/warpx-new-paper-highlight``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Adds a new paper to the WarpX science highlights documentation (``Docs/source/highlights.rst``).

Usage (in Claude Code):

.. code-block:: text

   /warpx-new-paper-highlight https://doi.org/10.1103/PhysRevLett.133.045002

The skill will:

#. Fetch the paper metadata (authors, title, journal, DOI) from the provided URL.
#. Choose the appropriate highlights section (e.g., Plasma-Based Acceleration, HPC and Numerics).
#. Format the entry in the RST style used in the file.
#. Create a branch, commit the change, and optionally open a pull request.

To add new skills, create a directory under ``.claude/skills/<skill-name>/`` containing a ``SKILL.md`` file that describes the step-by-step procedure.


Code Review / REVIEW.md
-----------------------

The repository includes a ``REVIEW.md`` file at its root with instructions specific to code review.
Claude Code's built-in ``/code-review`` command follows these instructions, together with ``CLAUDE.md``.

Use it on your own branch to catch issues before requesting a review from other WarpX developers, or on someone else's pull request to prepare your review of it.
In either case, it is a first pass and does not replace your own critical review.
For best results, run it in a fresh session, not the one that wrote the code.

Usage (in Claude Code):

.. code-block:: text

   /code-review          # review the changes on the current branch
   /code-review 1234     # review pull request #1234

``/code-review`` reads ``REVIEW.md`` from the default branch (``development``) of the Git remote named ``origin``, as of your last fetch, not from your working tree.
Changes to ``REVIEW.md`` therefore take effect only once they are merged into ``development``.
If your ``origin`` remote points to your fork rather than to the main WarpX repository, keep its ``development`` branch up to date.

.. note::

   Earlier versions of our :ref:`contributing guidelines <developers-contributing>` suggested renaming the ``origin`` remote to ``mainline``.
   If you did, ``/code-review`` finds no ``origin`` remote to read ``REVIEW.md`` from.
   Rename the remote back with ``git remote rename mainline origin``, and use ``origin`` wherever you used ``mainline`` before.

Above its findings, the review says whether it followed ``REVIEW.md`` and, if not, why.

With another coding agent, give it the instructions in `REVIEW.md <https://github.com/BLAST-WarpX/warpx/blob/development/REVIEW.md>`__ as a review prompt.
``REVIEW.md`` changes *what* the review checks and reports, not the format of its output.
Keep it short and specific to reviews, and put general project instructions in ``AGENTS.md``.


Documentation Context via MCP Servers
--------------------------------------

LLM assistants work best when they can query up-to-date project documentation.
The :ref:`AI-Assisted Input File Design <ai_input_design>` workflow page describes how to set up `Model Context Protocol (MCP) <https://modelcontextprotocol.io>`__ servers for this purpose.
That setup is equally useful for development tasks: the same documentation context that helps write input files also helps an assistant understand WarpX internals, AMReX and pyAMReX APIs, and conventions when writing C++ or Python code.

See :ref:`ai_input_design` for general MCP setup instructions with Context7.

WarpX and Dependency Documentation on Context7
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Since WarpX builds on top of `AMReX <https://amrex-codes.github.io/amrex/>`__, `pyAMReX <https://pyamrex.readthedocs.io>`__, and `openPMD-api <https://openpmd-api.readthedocs.io>`__, providing documentation for these dependencies alongside WarpX documentation gives the assistant much richer context for development tasks.

The following documentation is available through Context7:

- **WarpX**: `context7.com/blast-warpx/warpx <https://context7.com/blast-warpx/warpx>`__
- **AMReX**: `context7.com/amrex-codes/amrex <https://context7.com/amrex-codes/amrex>`__
- **pyAMReX**: `context7.com/amrex-codes/pyamrex <https://context7.com/amrex-codes/pyamrex>`__
- **openPMD-api**: `context7.com/openpmd/openpmd-api <https://context7.com/openpmd/openpmd-api>`__
- **openPMD-viewer**: `context7.com/openpmd/openpmd-viewer <https://context7.com/openpmd/openpmd-viewer>`__
- **PICSAR-QED**: `context7.com/ecp-warpx/picsar <https://context7.com/ecp-warpx/picsar>`__
- **PICMI**: `context7.com/picmi-standard/picmi <https://context7.com/picmi-standard/picmi>`__
- **pybind11**: `context7.com/pybind/pybind11 <https://context7.com/pybind/pybind11>`__

When Context7 connected, the assistant can look up any of those when needed:
AMReX data structures (e.g., ``MultiFab``, ``ParticleContainer``, ``Geometry``), pyAMReX and pybind11 binding patterns, and openPMD I/O APIs directly, which is especially helpful when working, for instance, on:

- Field solver implementations that use AMReX mesh data structures
- Particle routines built on ``amrex::ParticleContainer``
- Python bindings that wrap C++ classes via pybind11 and pyAMReX
- I/O and diagnostic code that interacts with AMReX plotfiles or openPMD

For instructions on configuring Context7 as an MCP server in your coding assistant (Claude Code, Cursor, VS Code, Windsurf, Codex CLI, and others), see the `Context7 client documentation <https://context7.com/docs/resources/all-clients>`__ and the :ref:`ai_input_design` page.
