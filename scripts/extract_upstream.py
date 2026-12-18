#!/usr/bin/env python3
"""Pull build inputs out of the upstream datahub-docker-stack Dockerfiles.

This image tracks ucsd-ets/datahub-docker-stack instead of copying from it:
the Dockerfile fetches upstream's datascience-notebook and scipy-ml-notebook
Dockerfiles at build time and runs this script on them to get

  * every package those Dockerfiles `apt-get install`, plus the local
    additions in apt/extra.txt and apt/research.txt, minus the local
    exclusions in apt/exclude.txt
  * the default value of selected build ARGs (e.g. JUPYTERHUB_VERSION)

It deliberately understands only the plain constructs upstream uses today
(shell-form RUN, `\\` line continuations, literal package names). Anything it
can't interpret with certainty -- heredocs, variables in package names,
`xargs apt-get install`, an upstream file that suddenly yields no packages --
is an error, so an upstream refactor breaks the build loudly instead of
silently dropping packages.

Standard library only; no third-party imports.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

# A Debian package name, optionally with :arch, =version or /release.
PACKAGE_RE = re.compile(
    r"^[a-z0-9][a-z0-9+.-]+"
    r"(?::[a-z0-9-]+)?"
    r"(?:=[A-Za-z0-9.+~:-]+|/[a-z0-9.-]+)?$"
)
# Values we are willing to hand to a shell / pip as an ARG value.
ARG_VALUE_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
ARG_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
HEREDOC_RE = re.compile(r"<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*")

CONTROL_OPERATORS = {"&&", "||", ";", "|", "&", "(", ")", ";;", "|&"}
APT_COMMANDS = {"apt-get", "apt"}
# apt options that consume the following token as their value.
APT_OPTIONS_WITH_VALUE = {
    "-o", "--option", "-c", "--config-file", "-t", "--target-release",
    "--default-release", "-a", "--host-architecture",
}
# Housekeeping that commonly shares a RUN with apt-get; not worth reporting.
BORING_COMMANDS = {"apt-get", "apt", "rm", "echo"}


class ExtractError(Exception):
    """Upstream contains something this script can't interpret safely."""


@dataclass
class Instruction:
    lineno: int
    keyword: str
    rest: str


@dataclass
class DockerfileInfo:
    path: str
    packages: list[str] = field(default_factory=list)
    args: dict[str, list[str]] = field(default_factory=dict)
    # Non-apt commands that run in the same RUN as an apt install (e.g. the
    # `chmod` upstream does on screen). Reported so maintainers notice them.
    notes: list[str] = field(default_factory=list)


def logical_instructions(text: str, path: str) -> list[Instruction]:
    """Split a Dockerfile into instructions, applying Docker's rules for
    comment lines and backslash line continuations."""
    lines = text.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            break
        m = re.match(r"#\s*escape\s*=\s*(\S)", stripped, re.IGNORECASE)
        if m and m.group(1) != "\\":
            raise ExtractError(f"{path}: unsupported escape directive {m.group(1)!r}")

    instructions: list[Instruction] = []
    buf: list[str] = []
    start = 0
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        # Docker drops comment lines and empty lines, even mid-continuation.
        if not stripped or stripped.startswith("#"):
            continue
        if not buf:
            start = lineno
        m = re.search(r"\\[ \t]*$", line)
        if m:
            buf.append(line[: m.start()])
            continue
        buf.append(line)
        joined = " ".join(part.strip() for part in buf)
        buf = []
        keyword, _, rest = joined.partition(" ")
        instructions.append(Instruction(start, keyword.upper(), rest.strip()))
    if buf:
        joined = " ".join(part.strip() for part in buf)
        keyword, _, rest = joined.partition(" ")
        instructions.append(Instruction(start, keyword.upper(), rest.strip()))
    return instructions


def parse_arg_instruction(rest: str, where: str) -> dict[str, str | None]:
    try:
        tokens = shlex.split(rest)
    except ValueError as exc:
        raise ExtractError(f"{where}: cannot parse ARG: {exc}") from exc
    result: dict[str, str | None] = {}
    for token in tokens:
        name, eq, value = token.partition("=")
        if not ARG_NAME_RE.match(name):
            raise ExtractError(f"{where}: cannot parse ARG token {token!r}")
        result[name] = value if eq else None
    return result


def split_simple_commands(script: str, where: str) -> list[list[str]]:
    lexer = shlex.shlex(script, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError as exc:
        raise ExtractError(f"{where}: cannot tokenize RUN: {exc}") from exc
    commands: list[list[str]] = [[]]
    for token in tokens:
        if token in CONTROL_OPERATORS:
            commands.append([])
        else:
            commands[-1].append(token)
    return [c for c in commands if c]


def command_word(command: list[str]) -> tuple[int, str]:
    """Index and basename of the command word, skipping VAR=value prefixes
    and simple wrappers like `sudo` or `env`."""
    i = 0
    while i < len(command):
        token = command[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", token):
            i += 1
            continue
        if token in ("sudo", "env", "command", "exec"):
            i += 1
            continue
        return i, token.rsplit("/", 1)[-1]
    return len(command), ""


def apt_install_packages(command: list[str], where: str) -> list[str] | None:
    """Packages named by an `apt-get install` command, or None if the
    command is not an apt install."""
    idx, word = command_word(command)
    if word not in APT_COMMANDS:
        # apt hiding behind another command: `xargs apt-get install ...`
        # or `bash -c "apt-get install ..."`. We can't see those packages.
        hidden = any(
            t.rsplit("/", 1)[-1] in APT_COMMANDS for t in command[idx + 1 :]
        ) and "install" in command
        hidden = hidden or any(
            re.search(r"\bapt(-get)?\s+(\S+\s+)*install\b", t) for t in command
        )
        if hidden:
            raise ExtractError(
                f"{where}: apt install that isn't a plain command "
                f"(e.g. via xargs or bash -c): {' '.join(command)!r}"
            )
        return None

    args = command[idx + 1 :]
    subcommand = None
    i = 0
    while i < len(args):
        token = args[i]
        if token in APT_OPTIONS_WITH_VALUE:
            i += 2
            continue
        if token.startswith("-"):
            i += 1
            continue
        subcommand = token
        i += 1
        break
    if subcommand != "install":
        return None

    packages: list[str] = []
    only_operands = False
    while i < len(args):
        token = args[i]
        i += 1
        if not only_operands:
            if token == "--":
                only_operands = True
                continue
            if token in APT_OPTIONS_WITH_VALUE:
                i += 1
                continue
            if token.startswith("-"):
                continue
        if any(ch in token for ch in "$`*?[{"):
            raise ExtractError(f"{where}: dynamic package spec {token!r} is not supported")
        if not PACKAGE_RE.match(token):
            raise ExtractError(f"{where}: not a package name: {token!r}")
        packages.append(token)
    if not packages:
        raise ExtractError(f"{where}: apt install with no packages")
    return packages


def parse_dockerfile(path: str, text: str) -> DockerfileInfo:
    info = DockerfileInfo(path=path)
    for ins in logical_instructions(text, path):
        where = f"{path}:{ins.lineno}"
        if ins.keyword == "ARG":
            for name, value in parse_arg_instruction(ins.rest, where).items():
                if value is not None:
                    info.args.setdefault(name, []).append(value)
            continue
        if ins.keyword != "RUN":
            continue

        script = ins.rest
        # Strip RUN flags such as --mount=... or --network=...
        while script.startswith("--"):
            _, _, script = script.partition(" ")
            script = script.lstrip()
        if script.startswith("["):
            if re.search(r"\bapt(-get)?\b", script):
                raise ExtractError(f"{where}: exec-form RUN with apt is not supported")
            continue
        if HEREDOC_RE.search(script):
            raise ExtractError(f"{where}: heredoc RUN is not supported")

        commands = split_simple_commands(script, where)
        found = False
        others: list[str] = []
        for command in commands:
            packages = apt_install_packages(command, where)
            if packages is not None:
                found = True
                info.packages.extend(packages)
            elif command_word(command)[1] not in BORING_COMMANDS:
                others.append(" ".join(command))
        if found:
            info.notes.extend(others)
    return info


def read_list_file(path: str) -> list[str]:
    """One package per line; `#` starts a comment."""
    names: list[str] = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), start=1):
        name = line.split("#", 1)[0].strip()
        if not name:
            continue
        if not PACKAGE_RE.match(name):
            raise ExtractError(f"{path}:{lineno}: not a package name: {name!r}")
        names.append(name)
    return names


def resolve_args(infos: list[DockerfileInfo], names: list[str]) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for name in names:
        values = {v for info in infos for v in info.args.get(name, [])}
        if not values:
            raise ExtractError(f"ARG {name} has no default value in any upstream Dockerfile")
        if len(values) > 1:
            raise ExtractError(f"ARG {name} has conflicting defaults upstream: {sorted(values)}")
        value = values.pop()
        if not ARG_VALUE_RE.match(value):
            raise ExtractError(f"ARG {name} has an unexpected value: {value!r}")
        resolved[name] = value
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--dockerfile", action="append", required=True, metavar="PATH",
                        help="upstream Dockerfile to read (repeatable); each must install something")
    parser.add_argument("--extra", action="append", default=[], metavar="FILE",
                        help="packages to add, one per line (repeatable)")
    parser.add_argument("--exclude", metavar="FILE", help="upstream packages to drop (one per line)")
    parser.add_argument("--apt-out", metavar="FILE", help="write the final package list here")
    parser.add_argument("--arg", action="append", default=[], metavar="NAME",
                        help="upstream ARG whose default to export (repeatable)")
    parser.add_argument("--args-out", metavar="FILE", help="write NAME=value lines here")
    parser.add_argument("--check-arg", action="append", default=[], metavar="NAME=VALUE",
                        help="warn (not fail) if upstream's default for NAME differs")
    opts = parser.parse_args(argv)

    try:
        infos = []
        for path in opts.dockerfile:
            info = parse_dockerfile(path, Path(path).read_text())
            if not info.packages:
                raise ExtractError(
                    f"{path}: found no apt-get install; upstream's layout changed, "
                    "so update scripts/extract_upstream.py (or drop this file)"
                )
            infos.append(info)

        upstream = sorted({p for info in infos for p in info.packages})
        extra = [pkg for path in opts.extra for pkg in read_list_file(path)]
        exclude = read_list_file(opts.exclude) if opts.exclude else []
        final = sorted((set(upstream) | set(extra)) - set(exclude))

        resolved = resolve_args(infos, opts.arg)
        checks = []
        for spec in opts.check_arg:
            name, eq, expected = spec.partition("=")
            if not eq:
                raise ExtractError(f"--check-arg needs NAME=VALUE, got {spec!r}")
            checks.append((name, expected, resolve_args(infos, [name])[name]))
    except (ExtractError, OSError) as exc:
        print(f"extract_upstream: error: {exc}", file=sys.stderr)
        return 2

    log = sys.stderr
    for info in infos:
        print(f"[upstream] {info.path}: {len(set(info.packages))} packages", file=log)
        for note in info.notes:
            print(f"[upstream]   also runs: {note}", file=log)
    print(f"[upstream] apt packages ({len(upstream)}): {' '.join(upstream)}", file=log)
    if extra:
        print(f"[local] extra: {' '.join(extra)}", file=log)
    if exclude:
        print(f"[local] excluded: {' '.join(exclude)}", file=log)
        for name in sorted(set(exclude) - set(upstream)):
            print(f"[local] WARNING: excluded package {name} is not installed upstream anymore", file=log)
    for name, value in resolved.items():
        print(f"[upstream] {name}={value}", file=log)
    for name, expected, actual in checks:
        if expected != actual:
            print(f"[upstream] WARNING: upstream {name}={actual}, this image uses {expected}", file=log)

    if opts.apt_out:
        Path(opts.apt_out).write_text("".join(f"{p}\n" for p in final))
    else:
        sys.stdout.write("".join(f"{p}\n" for p in final))
    if opts.args_out:
        Path(opts.args_out).write_text("".join(f"{k}={v}\n" for k, v in resolved.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
