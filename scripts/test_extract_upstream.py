"""Tests for extract_upstream.py. Run: python3 -m unittest discover -s scripts"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import extract_upstream as ex

# Trimmed copies of the upstream Dockerfiles, keeping the shapes that matter:
# ARGs before and after FROM, an apt RUN with trailing chmods, and a comment
# line in the middle of a continued RUN (Docker drops it).
DATASCIENCE = """\
ARG PYTHON_VERSION=python-3.13.13
ARG JUPYTERHUB_VERSION=4.1.5
FROM quay.io/jupyter/datascience-notebook:$PYTHON_VERSION
USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -y && \\
    apt-get -qq install -y --no-install-recommends \\
    git \\
    vim \\
    screen \\
    p7zip-full && \\
    apt-get clean && rm -rf /var/lib/apt/lists/* && \\
    chmod g-s /usr/bin/screen && \\
    chmod 1777 /var/run/screen
USER jovyan
ARG JUPYTERHUB_VERSION=4.1.5 JUPYTERSERVER_VERSION=2.14.2 JUPYTERLAB_VERSION=4.2.4
RUN uv pip install jupyterhub==$JUPYTERHUB_VERSION --system && \\
    # (TODO: Re-enable collab once RTC is fixed) uv pip install jupyter-collaboration --system && \\
    uv pip install jupyterlab_rise --system
"""

SCIPY_ML = """\
ARG BASE_TAG=latest
FROM ghcr.io/ucsd-ets/datascience-notebook:${BASE_TAG}
USER root
ARG CUDA_VERSION=12.6 TORCH_VERSION=2.8.0
RUN apt-get update && \\
  apt-get install -y \\
  build-essential && \\
  apt-get clean && rm -rf /var/lib/apt/lists/*
RUN ln -s libncurses.so.6 /usr/lib/x86_64-linux-gnu/libncurses.so.5
"""


def packages(text):
    return ex.parse_dockerfile("Dockerfile", text).packages


class ParseTests(unittest.TestCase):
    def test_datascience_shape(self):
        info = ex.parse_dockerfile("ds", DATASCIENCE)
        self.assertEqual(info.packages, ["git", "vim", "screen", "p7zip-full"])
        self.assertEqual(info.notes, ["chmod g-s /usr/bin/screen", "chmod 1777 /var/run/screen"])
        self.assertEqual(info.args["JUPYTERHUB_VERSION"], ["4.1.5", "4.1.5"])
        self.assertEqual(info.args["JUPYTERLAB_VERSION"], ["4.2.4"])

    def test_scipy_ml_shape(self):
        self.assertEqual(packages(SCIPY_ML), ["build-essential"])

    def test_comment_inside_continuation_does_not_end_the_run(self):
        text = "RUN echo a && \\\n    # apt-get install -y nope && \\\n    apt-get install -y yes\n"
        self.assertEqual(packages(text), ["yes"])

    def test_options_and_version_pins(self):
        text = ("RUN DEBIAN_FRONTEND=noninteractive apt install -y "
                "-o Dpkg::Options::=--force-confdef --no-install-recommends "
                "curl=8.5.0-2ubuntu10 libfoo:amd64 -- bar\n")
        self.assertEqual(packages(text), ["curl=8.5.0-2ubuntu10", "libfoo:amd64", "bar"])

    def test_run_flags_are_skipped(self):
        text = "RUN --mount=type=cache,target=/var/cache/apt apt-get install -y htop\n"
        self.assertEqual(packages(text), ["htop"])

    def test_several_installs_in_one_run(self):
        text = "RUN apt-get install -y htop && apt-get update; apt-get install tmux jq\n"
        self.assertEqual(packages(text), ["htop", "tmux", "jq"])

    def test_non_apt_mentions_are_ignored(self):
        text = ("RUN pip install python-apt && rm -rf /var/lib/apt/lists/* "
                "&& apt-get clean && apt-get -y upgrade\n")
        self.assertEqual(packages(text), [])

    def test_exec_form_without_apt_is_ignored(self):
        self.assertEqual(packages('RUN ["/bin/echo", "hi"]\n'), [])


class RejectTests(unittest.TestCase):
    def assertRejected(self, text):
        with self.assertRaises(ex.ExtractError):
            ex.parse_dockerfile("Dockerfile", text)

    def test_variable_package(self):
        self.assertRejected("RUN apt-get install -y libnvinfer${MAJOR}\n")

    def test_glob_package(self):
        self.assertRejected("RUN apt-get install -y 'libfoo*'\n")

    def test_xargs(self):
        self.assertRejected("RUN xargs -a /tmp/pkgs apt-get install -y\n")

    def test_bash_c(self):
        self.assertRejected("RUN bash -c 'apt-get install -y foo'\n")

    def test_heredoc(self):
        self.assertRejected("RUN <<EOF\napt-get install -y foo\nEOF\n")

    def test_exec_form_with_apt(self):
        self.assertRejected('RUN ["apt-get", "install", "-y", "foo"]\n')

    def test_install_without_packages(self):
        self.assertRejected("RUN apt-get install -y\n")

    def test_escape_directive(self):
        self.assertRejected("# escape=`\nRUN apt-get install -y foo\n")


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return str(path)

    def run_main(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = ex.main(list(args))
        return code, err.getvalue()

    def test_end_to_end(self):
        ds = self.write("ds.Dockerfile", DATASCIENCE)
        ml = self.write("ml.Dockerfile", SCIPY_ML)
        extra = self.write("extra.txt", "# comment\nlocales   # trailing comment\n\nvim\n")
        more = self.write("more.txt", "gfortran\nvim\n")
        exclude = self.write("exclude.txt", "screen\ngone-upstream\n")
        apt_out, args_out = self.dir / "apt.txt", self.dir / "args.env"
        code, err = self.run_main(
            "--dockerfile", ds, "--dockerfile", ml, "--extra", extra, "--extra", more,
            "--exclude", exclude,
            "--apt-out", str(apt_out), "--args-out", str(args_out),
            "--arg", "JUPYTERHUB_VERSION", "--arg", "JUPYTERLAB_VERSION",
            "--check-arg", "PYTHON_VERSION=python-3.13.12",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(apt_out.read_text().split(),
                         ["build-essential", "gfortran", "git", "locales", "p7zip-full", "vim"])
        self.assertEqual(args_out.read_text(),
                         "JUPYTERHUB_VERSION=4.1.5\nJUPYTERLAB_VERSION=4.2.4\n")
        self.assertIn("also runs: chmod 1777 /var/run/screen", err)
        self.assertIn("WARNING: excluded package gone-upstream", err)
        self.assertIn("WARNING: upstream PYTHON_VERSION=python-3.13.13", err)

    def test_upstream_file_without_apt_fails(self):
        empty = self.write("empty.Dockerfile", "FROM scratch\nRUN echo hi\n")
        code, err = self.run_main("--dockerfile", empty)
        self.assertEqual(code, 2)
        self.assertIn("found no apt-get install", err)

    def test_missing_arg_fails(self):
        ml = self.write("ml.Dockerfile", SCIPY_ML)
        code, err = self.run_main("--dockerfile", ml, "--arg", "JUPYTERHUB_VERSION")
        self.assertEqual(code, 2)
        self.assertIn("no default value", err)

    def test_conflicting_arg_fails(self):
        ds = self.write("ds.Dockerfile", DATASCIENCE)
        other = self.write("other.Dockerfile",
                           "ARG JUPYTERHUB_VERSION=5.0.0\nRUN apt-get install -y jq\n")
        code, err = self.run_main("--dockerfile", ds, "--dockerfile", other,
                                  "--arg", "JUPYTERHUB_VERSION")
        self.assertEqual(code, 2)
        self.assertIn("conflicting defaults", err)

    def test_bad_name_in_list_file_fails(self):
        ds = self.write("ds.Dockerfile", DATASCIENCE)
        extra = self.write("extra.txt", "ok\nrm -rf /\n")
        code, err = self.run_main("--dockerfile", ds, "--extra", extra)
        self.assertEqual(code, 2)
        self.assertIn("not a package name", err)


if __name__ == "__main__":
    unittest.main()
