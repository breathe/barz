"""Reads LiteRT's and ML Drift's Bazel BUILD files and writes, as CMake, what one target is
made of: the C++ sources of its transitive dependencies, their `defines`, and the FlatBuffers
schemas they generate headers from, with each schema's flatc arguments.

LiteRT builds its GPU accelerators only with Bazel, and its BUILD files are what says what goes
into one. Rather than copy that list into barz, where it would go stale when LiteRT moves, this
reads it at build time. BUILD files are Starlark, close enough to Python to run as Python with
the rules replaced by functions that record their arguments; `select()` takes the branch of the
first condition named on the command line, else the default. Macros and rules that do not
matter here (tests, packaging, other platforms) are ignored.

usage: bazel_sources.py <litert source> <ml_drift source> <target label> [condition ...]
"""

import fnmatch
import glob as globlib
import os
import re
import sys

LITERT, ML_DRIFT, TARGET = sys.argv[1:4]
CONDITIONS = sys.argv[4:]
ROOTS = {"": LITERT, "ml_drift": ML_DRIFT}

targets = {}  # (repository, package, name) -> recorded arguments
evaluated = set()
here = ["", ""]  # repository and package of the BUILD file being read


class Selected:
    """A list with select() parts, resolved once the package's conditions are known."""

    def __init__(self, parts):
        self.parts = parts

    def __add__(self, other):
        return Selected(self.parts + [other])

    def __radd__(self, other):
        return Selected([other] + self.parts)

    def resolve(self):
        out = []
        for part in self.parts:
            if isinstance(part, dict):
                key = next((c for c in CONDITIONS if c in part), "//conditions:default")
                part = part.get(key, [])
            out += resolve(part)
        return out


def resolve(value):
    if isinstance(value, Selected):
        return value.resolve()
    return value if isinstance(value, list) else []


def label(text):
    """Normalizes a label to (repository, package, name), relative to the current package."""
    if text.startswith("@"):
        if "//" not in text:
            text += "//:" + text[1:]
        repository, rest = text[1:].split("//", 1)
    elif text.startswith("//"):
        repository, rest = here[0], text[2:]
    else:
        repository, rest = here[0], here[1] + ":" + text.lstrip(":")
    package, _, name = rest.partition(":")
    return repository, package, name or package.rsplit("/", 1)[-1]


def record(kind):
    def rule(name=None, **kwargs):
        targets[(here[0], here[1], name)] = dict(kind=kind, **kwargs)

    return rule


def glob(include, exclude=(), **_):
    base = os.path.join(ROOTS[here[0]], here[1])
    found = set()
    for pattern in include:
        for path in globlib.glob(os.path.join(base, pattern), recursive=True):
            relative = os.path.relpath(path, base)
            if os.path.isfile(path) and not any(fnmatch.fnmatch(relative, e) for e in exclude):
                found.add(relative)
    return sorted(found)


def accelerator_library(name, srcs=(), hdrs=(), deps=(), **_):
    # litert_accelerator_library: `name` links LiteRT statically, `name_runtimecapi` (what the
    # shared accelerator is built from) reaches it through the runtime context.
    for suffix in ("", "_runtimecapi"):
        targets[(here[0], here[1], name + suffix)] = dict(
            kind="cc_library", srcs=srcs, hdrs=hdrs, deps=deps
        )


def c_api_library(name, srcs=[], hdrs=[], deps=[], header_deps=[], impl_deps=[], **_):
    # litert_c_api_library: `name_header` and `name_impl`, and `name` choosing the latter
    # unless the runtime is linked dynamically (it is not, here). Lists may hold select()s,
    # so they are joined with `+`.
    rule = record("cc_library")
    rule(name + "_header", hdrs=hdrs, deps=deps + header_deps)
    rule(name + "_impl", srcs=srcs, hdrs=hdrs, deps=deps + [":" + name + "_header"] + impl_deps)
    rule(name, deps=[":" + name + "_impl"])


def testonly_vis_library(name, rule=None, **kwargs):
    # cc_library_with_testonly_vis: the library, and a test-only copy.
    record("cc_library")(name, **kwargs)


class Ignored:
    """Any other symbol: a rule (recorded, so aliases resolve), a struct, a constant."""

    def __call__(self, *args, **kwargs):
        if "name" in kwargs:
            targets[(here[0], here[1], kwargs["name"])] = dict(kind="other", **kwargs)
        return Ignored()

    def __getattr__(self, _):
        return Ignored()

    def __iter__(self):
        return iter(())

    def __add__(self, other):
        return other

    __radd__ = __add__


class Scope(dict):
    def __missing__(self, key):
        return Ignored()


def evaluate(repository, package):
    if (repository, package) in evaluated or repository not in ROOTS:
        return
    evaluated.add((repository, package))
    for name in ("BUILD", "BUILD.bazel"):
        path = os.path.join(ROOTS[repository], package, name)
        if os.path.exists(path):
            break
    else:
        return
    with open(path) as f:
        text = f.read()
    # load() statements name Starlark files this does not read.
    text = re.sub(r"^load\((?:[^()]|\([^()]*\))*\)", "", text, flags=re.M)
    here[:] = [repository, package]
    scope = Scope(
        select=lambda branches, **_: Selected([branches]),
        glob=glob,
        cc_library=record("cc_library"),
        # LiteRT's and ML Drift's macros over cc_library (litert/build_common, ml_drift/common).
        litert_lib=record("cc_library"),
        litert_cc_library=record("cc_library"),
        litert_c_api_library=c_api_library,
        cc_library_with_testonly_vis=testonly_vis_library,
        mld_platform_alias=lambda name, directory: [directory + "default:" + name],
        flatbuffer_cc_library=record("flatbuffer_cc_library"),
        litert_accelerator_library=accelerator_library,
    )
    exec(compile(text, path, "exec"), scope)


def closure(top):
    found, stack = {}, [label(top)]
    while stack:
        key = stack.pop()
        if key in found:
            continue
        evaluate(key[0], key[1])
        found[key] = target = targets.get(key)
        if target is None:
            continue
        here[:] = key[:2]
        for dep in resolve(target.get("deps", [])) + resolve(target.get("implementation_deps", [])):
            if isinstance(dep, str):
                stack.append(label(dep))
        actual = target.get("actual")
        if isinstance(actual, str):
            stack.append(label(actual))
    return {k: v for k, v in found.items() if v is not None}


def main():
    sources, defines, schemas = {r: [] for r in ROOTS}, [], []
    for (repository, package, _), target in sorted(closure(TARGET).items()):
        here[:] = [repository, package]
        for define in resolve(target.get("defines", [])):
            if define not in defines:
                defines.append(define)
        for src in resolve(target.get("srcs", [])):
            if not isinstance(src, str) or src.startswith((":", "//", "@")):
                continue
            path = os.path.join(package, src)
            if target["kind"] == "flatbuffer_cc_library" and src.endswith(".fbs"):
                args = " ".join(a for a in target.get("flatc_args", []) if a != "-I .")
                schemas.append((repository, path, args))
            elif src.endswith((".cc", ".c")):
                sources[repository].append(path)
    out = sys.stdout
    out.write("# Written by bazel_sources.py from the Bazel target %s.\n" % TARGET)
    for repository, variable in (("", "LITERT"), ("ml_drift", "ML_DRIFT")):
        out.write("set(BARZ_%s_SOURCES\n" % variable)
        out.write("".join("  %s\n" % s for s in sorted(set(sources[repository]))))
        out.write(")\n")
    out.write("set(BARZ_DEFINES %s)\n" % " ".join(defines))
    out.write("set(BARZ_SCHEMAS\n")
    for repository, path, args in schemas:
        out.write('  "%s|%s|%s"\n' % ("ML_DRIFT" if repository else "LITERT", path, args))
    out.write(")\n")


main()
