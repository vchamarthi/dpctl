# Review instructions for dpctl

dpctl is a thin Python/Cython/C layer over SYCL: device, queue, context, event and USM memory classes, kernel
bundles (`dpctl.compiler`), and the `libsyclinterface` C-API. dpnp, numba-dpex and other extensions compile against
its Cython `.pxd` files, its `dpctl4pybind11.hpp` header and its C-API. `dpctl.tensor` was removed in gh-2245 and is
now in dpnp, so array and NumPy-compatibility rules do not apply here. "Breaking" means that something built against an
earlier dpctl stops working or behaves differently: object layout, vtable order, enumerator values, C-API signatures or
ownership, or a public Python name that changes without a deprecation.

## Severity in this repository
- **Critical**: a crash, use-after-free or double free (for example a NULL `*Ref` dereferenced in a C-API function or
  type caster, or an IPC/USM handle closed twice); a kernel argument passed with the wrong size, so the kernel silently
  reads a wrong value; an exception escaping a C/C++ function or a background thread, which calls `std::terminate`; a
  Python object released while the device work that uses it is still running; a GIL deadlock or a GIL taken during
  interpreter finalization.
- **High**: a binary-compatibility break that the PR does not state (a `cdef` method or field added before existing
  ones in a `.pxd`, a C struct that grows, an enumerator inserted before existing values); a public Python name
  removed, renamed or turned from a property into a method without a deprecation; a new C-API function that leaks
  (missing `Delete`/release on an error path) or has no `__dpctl_give`/`__dpctl_keep` annotation; a test that passes
  without the fix it claims to cover; a build or packaging change that breaks the conda package or the wheels.
- **Medium**: missing NULL-argument or error-path coverage in the gtests; a test that needs a USM kind, aspect or
  backend and does not skip when the device lacks it; a new public name missing from `__all__`, `__init__.py`,
  `.pxd` or the API reference `.rst`; pyproject/recipe pins that drift apart; a workflow permission or secret wider
  than its step needs.
- **Low (nit)**: a new public name or user-visible behaviour change with no `## [dev]` changelog entry;
  changelog wording or placement, docstring `Raises:` sections, comment verbosity. At most 3 low findings per review.

## Always check
1. Flag a `.pxd` change to an existing `cdef class`. A new `cdef`/`cpdef` **method** declared anywhere but after
   the last existing one shifts vtable slots, so extensions built against the earlier dpctl (dpnp) call the wrong
   method; appending it at the end is the accepted fix. A new **field** grows the object at any position, and
   such extensions then warn on import ("size changed") or fail with `-W error`. Suggest a subclass or a separate
   class that leaves the existing layout unchanged.
2. Flag an edit to `libsyclinterface/include/syclinterface/dpctl_sycl_enum_types.h` that changes the value of an
   existing enumerator (typically an implicitly numbered member inserted before others; an insertion that leaves
   every existing value unchanged is safe). The `CHANGELOG.md` `[dev]` section must then carry a **NOTE** about the breaking change, as gh-2335 did.
3. Flag a C-API function (`DPCTL*`) that dereferences a `*Ref` or pointer argument without a NULL check, or that lets
   a C++ exception cross the `extern "C"` boundary. The house pattern is a `try`/`catch` that calls `error_handler(...)`
   and returns `nullptr`, `-1` or a sentinel value.
4. Flag a new C-API function that returns an owned object, array or string with no `__dpctl_give` annotation, no
   doc line naming the `*_Delete` that frees it, or a caller in Cython or the gtests that never frees it.
5. Flag error paths that skip cleanup: `depEvents`/`DPCTLEventVectorRef` not freed when a later check raises, a
   buffer view not released, an OpenCL program not released, `Py_DECREF` missing on a failure branch.
6. Flag an async operation (`*_async`, `submit_async`, `memset_async`, `copy_async`) whose returned event does not
   keep its Python arguments alive. They must go through `keep_args_alive` or the order manager, or the docstring must
   say that the caller keeps them alive.
7. Flag scalar or dtype handling that changes the number of bytes passed to a kernel or a C call (Python `float` as
   8 bytes for a `float` parameter, `int` values from 2**63 up to 2**64-1, `int` vs `uint8_t` for memset). Name the
   input and the device that give the wrong value.
8. Flag a bug-fix test that would also pass on `master`. Ask for the case that fails without the fix: other-queue
   dependency, out-of-order queue, cleanup not yet run.
9. Flag a test that allocates `MemoryUSMDevice`/`MemoryUSMHost`/`MemoryUSMShared`, needs fp64, a backend (Level
   Zero, OpenCL) or an extension, and does not skip when it is missing. Tests run on the OpenCL CPU runtime in CI and
   on CUDA/AdaptiveCpp builds elsewhere. Use the helpers in `dpctl/tests/helper/_helper.py`.
10. Flag SYCL calls guarded for one implementation only. AdaptiveCpp builds are supported (`__ADAPTIVECPP__`,
    `DPCTL_SYCL_PROVIDER`). A new code path using `kernel_bundle`, `kernel_id`, `ext_oneapi_*` or
    `sycl::ext::oneapi::experimental` needs the same guard or fallback as its neighbours, and must not change the
    Intel-build behaviour (for example a skip that now also fires on Windows Intel builds).
11. Flag new public Python names (classes, functions, properties, constants) not exported or documented: `__all__`,
    the package `__init__.py` (for example `from . import utils`), the matching `.pxd` for `cimport`, and the `.rst`
    under `docs/doc_sources/api_reference/`. New Cython C-API functions go in `dpctl_capi.rst`.
12. Flag free-threading hazards in Cython/C++: shared caches or maps (`_update_map`, queue/device caches) changed
    outside their lock; a GIL released or reacquired without a comment explaining why; a background thread that takes
    the GIL without checking whether the interpreter is finalizing.
13. Flag a removal or behaviour change of a public API with no deprecation cycle (a `DeprecationWarning`,
    `.. deprecated::` with the next release version, and a changelog entry). Changes that would break dpnp's test
    suite deserve a note in the review.

14. Flag lifetime gaps on exception paths in `keep_args_alive`-style code: if an exception occurs after work was
    submitted but before the gate or marker event exists, the arguments must be kept alive (leaked or waited on),
    not released.
15. Flag timing-dependent assertions in tests of asynchronous work: an assertion that only holds while a kernel is
    still running must be guarded by the event status, or the test must skip when the work finishes too early.
    The same applies to a setting the assertion depends on (e.g. a pool or cache option): the test sets or clears it.
    Runtime configuration CI provides (`OCL_ICD_FILENAMES`, `LD_LIBRARY_PATH`) is inherited, not touched.

## By type of change

### libsyclinterface C/C++ (`libsyclinterface/source`, `include`, `helper`)
- Each new function needs a gtest that covers the normal case and a NULL argument (`Chk...` tests), and uses
  `ASSERT_*` before dereferencing results.
- Doxygen comments must match the code: parameter meaning (bytes vs elements), which `*_Delete` to call, return on error.
- Unsigned results are not checked with `>= 0`; a `default:` in an enum switch returns the `*_UNKNOWN`/indeterminate
  value, and does not fall through silently.

### Cython bindings (`dpctl/*.pyx`, `dpctl/*.pxd`, `dpctl/compiler`, `dpctl/memory`)
- `.pxd` ordering, as in Always check 1. `_backend.pxd` declarations must match the C header types exactly.
- Exceptions match the documented ones (`SyclKernelSubmitError`, `SyclDeviceCreationError`, `ValueError` vs
  `TypeError`), and docstrings list them under `Raises:`.
- `__eq__` returns `NotImplemented` for foreign types and has a matching `__hash__`; `__reduce__`/pickling restores
  the same device, context and queue, or raises `PicklingError`.
- Classes with a C ref need `__cinit__` that leaves no NULL-ref object reachable from Python (`__new__` included).

### pybind11 header and deferred releases (`dpctl/apis/include`, `dpctl/*.hpp`)
- These headers are compiled into dpnp and other extensions. Inline layout or behaviour changes are an ABI change,
  and duplicate inline helpers across headers break builds that include both.
- Background threads and callbacks catch every exception, including non-`std::exception` types.
- A new type caster checks for a NULL ref before use.

### Python modules (`dpctl/*.py`, `dpctl/utils`)
- The order manager is per-thread and holds queues by weak reference. Check that `wait()`, `clear()`, and
  `submitted_events` still cover events of other queues and in-order queues.
- Input types are validated where the API is entered (`isinstance(e, SyclEvent)`), not at the next submission.

### Tests (`dpctl/tests`, `libsyclinterface/tests`)
- The test fails without the change (Always check 8), parametrizes over USM kinds where relevant, and skips on
  missing aspects (Always check 9).
- Markers are registered before use (`--strict-markers` is on). Tests use `q.keep_args_alive`, not the deprecated
  `_submit_keep_args_alive`.
- A test that needs an optional package (`ml_dtypes`) only counts if CI installs that package. Otherwise say it is
  always skipped.

### Docs (`docs/doc_sources`, `docs/_legacy`)
- Renamed or removed APIs are also updated in `docs/_legacy` and the README. Links to removed modules
  (`dpctl.program`, `dpctl.tensor`) are flagged.
- Heading underline length matches the heading text, and the `.. py:module::`/`currentmodule` names are correct.

### CI and workflows (`.github/workflows`, `ci/`)
- Secrets and `GH_TOKEN` are scoped to the steps that need them, never to steps that build or test PR code.
  `workflow_dispatch` inputs are validated. (SHA pinning and `permissions:` are checked by zizmor; do not repeat.)
- Caches are keyed on what they cache (for example `hashFiles('.github/sycl-build-deps.env')`). A stale cache once
  hid a broken runtime bump (gh-2411, reverted in gh-2417).
- `ci/` scripts must fail loudly: a non-zero return code, missing compiler or missing device should fail the run,
  not deselect tests.

### Packaging and build (`pyproject.toml`, `conda-recipe/`, `CMakeLists.txt`, `cmake/`)
- `pyproject.toml` `[build-system]`/`dependencies` and `conda-recipe/meta.yaml` are marked "keep in sync". Flag a
  pin changed in one and not the other (cython, numpy bounds, cmake minimum, pybind11).
- New Python versions go in `conda-recipe/conda_build_config.yaml` and the `pyproject.toml` classifiers.
- CMake must not override variables a packager passes with `-D` (use `if(NOT DEFINED ...)`), and must keep the
  `option()` lines with their defaults for options the recipes still pass.

### Dependency and bot bumps (dependabot, `Bump open source SYCL build dependencies`)
- Version-only bumps need no review beyond a green CI. For `.github/sycl-build-deps.env`, check that the run really
  installed the new runtime and did not restore it from cache.

### Release and changelog (`CHANGELOG.md`, version start/backport PRs)
- Entries go under `## [dev]` in Keep-a-Changelog section order, each with its `[gh-NNNN](...)` link, no blank lines
  inside a list, and the fully qualified name (`dpctl.compiler.SyclKernelBundle`).
- Deprecation and `versionadded` notes name the release being developed, not the last released one.

## Do not report
- Formatting and lint that pre-commit enforces: black, isort, flake8 (80 columns), clang-format, cython-lint,
  codespell, bandit, shellcheck, actionlint, gitleaks, pretty-format-toml, end-of-file/trailing-whitespace; and
  unpinned actions or missing workflow `permissions:`, which the zizmor workflow scans on every PR.
- Copyright years: a single creation year per file is correct (gh-2319 removed ranges). Do not ask for a range or
  for this year's date on an existing file, whatever CONTRIBUTING.md says.
- Binary SPIR-V test inputs (`dpctl/tests/input_files/*.spv`).
- A missing changelog entry on a `[MAINT]`, CI-only, test-only or docs-only PR; those PRs normally have none.
- dpnp-side follow-ups and code removed with `dpctl.tensor`/`dpctl.program`.
- Exception-safety gaps in `examples/` that only matter when a second allocation fails while handling a first
  failure. Examples favour clarity; report only defects reachable on the normal path.

## Evidence bar
- Cite file:line for every behavioural claim. For a crash or wrong-value claim, give the call, the device or backend
  (Level Zero, OpenCL CPU, CUDA, AdaptiveCpp) and what happens.
- For a SYCL behaviour claim, name the SYCL 2020 spec rule or the DPC++ extension it relies on. Experimental
  extension behaviour (`ext_oneapi_get_last_event`) is not guaranteed.
- For an ABI claim, name the `.pxd`/header element that moved and the consumer that breaks.
