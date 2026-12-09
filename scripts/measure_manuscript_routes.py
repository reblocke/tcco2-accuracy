"""Compare repository-local reporting dependencies at two Git revisions (no private inputs)."""

import argparse
import ast
import subprocess

BASE = "d491fbdff24d21d4eb13daa3501bc0fa18b8ae14"
SCRIPTS = "scripts/manuscript/"
PREVIOUS = [
    SCRIPTS + stem + ".py"
    for stem in (
        "reporting_grid",
        "inverse_exhibits",
        "referral_report",
        "referral_independent",
        "referral_accuracy",
    )
]
WORD = [
    SCRIPTS + stem + "_documents.py"
    for stem in ("inverse", "endpoint", "referral", "referral_independent")
]


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def measure(revision, roots, checked=(), exclude=()):
    paths = set(git("ls-tree", "-r", "--name-only", revision).splitlines())
    modules = {}
    for path in paths:
        if not path.endswith(".py"):
            continue
        name = (
            path.removeprefix("src/")
            .removeprefix(SCRIPTS)
            .removesuffix(".py")
            .replace("/", ".")
            .removesuffix(".__init__")
        )
        modules[name] = path
    sources = {}
    pending = list(roots)
    while pending:
        path = pending.pop()
        if path in sources or path in exclude:
            continue
        source = sources[path] = git("show", f"{revision}:{path}")
        package = path.removeprefix("src/").removesuffix(".py").split("/")[:-1]
        names = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = package[: len(package) + 1 - node.level] if node.level else []
                if node.module:
                    prefix += node.module.split(".")
                names.add(".".join(prefix))
                names.update(".".join([*prefix, a.name]) for a in node.names)
        for name in names:
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                dep = modules.get(".".join(parts[:i]))
                if dep:
                    pending.append(dep)
    for path in checked:
        if path not in sources:
            sources[path] = git("show", f"{revision}:{path}")
    specific = [
        p for p in sources if p.startswith((SCRIPTS, "analysis/")) and not p.endswith("__init__.py")
    ]

    def count(items):
        return len(items), sum(len(sources[p].splitlines()) for p in items)

    return count(specific), count(sources), sorted(sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--current", default="HEAD")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    # A digest reader requires the source bytes but does not execute its imports.
    band_sources = [
        SCRIPTS + n + ".py" for n in ("inverse_figure", "inverse_draws", "referral_precision")
    ]
    model_sources = [
        "src/tcco2_accuracy/" + n + ".py"
        for n in ("core/conway_meta", "workflows/future_setting_data")
    ]
    inventory = git("ls-tree", "-r", "--name-only", args.base, SCRIPTS).splitlines()
    print(
        "Predecessor manuscript source directory:",
        len(inventory),
        "files,",
        sum(len(git("show", f"{args.base}:{p}").splitlines()) for p in inventory),
        "lines",
    )
    for label, rev, roots, checked, exclude in (
        ("Previous exhibits", args.base, PREVIOUS, band_sources, ()),
        ("Previous exhibits and Word predecessors", args.base, PREVIOUS + WORD, band_sources, ()),
        (
            "Current empirical exhibits",
            args.current,
            ["analysis/run.py"],
            band_sources + model_sources,
            ("analysis/fixture.py",),
        ),
    ):
        specific, whole, paths = measure(rev, roots, checked, exclude)
        print(
            f"{label}: {len(roots)} entry points; manuscript-specific {specific[0]} files / {specific[1]} lines; all project Python {whole[0]} files / {whole[1]} lines"
        )
        if args.list:
            print("\n".join(paths))


if __name__ == "__main__":
    main()
