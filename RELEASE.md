# Reviewing an InferCaliper candidate

Run from a clean checkout in a dedicated Python 3.11+ environment. Use a fresh
output directory for each version. The default build creates the wheel from
the source archive. No model, inference backend or GPU is needed.

~~~sh
python -m pip install --upgrade pip build twine pipx
python -m build
python -m twine check --strict "dist/*.whl" "dist/*.tar.gz"
python scripts/check_artifacts.py
python scripts/check_install.py
python scripts/build_site.py
~~~

The inventory check compares package files against the checkout and writes
SHA-256 digests to `dist/SHA256SUMS`. Compare these to a trusted copy before
installation. They detect changed files but do not authenticate a publisher.
The install checks use separate temporary environments, paths containing spaces,
both archive formats and the real CLI. On Windows, use a short writable TEMP
and TMP path without braces if setuptools reports an invalid variable.

Open [the website](site/index.html) directly or preview the checked output with
`python -m http.server --bind 127.0.0.1 --directory build/site 8000`.
The directory works under a GitHub Pages project prefix. The report has inline
styles and can travel as one HTML file. Its source is the
[recorded CPU study](research/stage6.md). Reconcile both pages if results change.

## Release boundary

The candidate workflow tests Python 3.11 and 3.14 on Windows, Ubuntu and macOS.
The separate terminal workflow covers Linux regressions and shell integration.
A manual run on main can retain the Linux 3.11 candidate for seven days.
Review every matrix result before using it. An artifact alone does not imply
that the other jobs passed. No workflow creates a tag, deploys Pages, obtains
a publishing token or uploads to a registry. Package metadata retains the
private upload blocker.

Before any public release, confirm repository visibility and registry ownership,
review the final Stage 6 changes, rebuild from the integrated revision, complete
the separate release audit and obtain explicit release authorization. Any future
publishing change should be reviewed separately and require a protected
environment. Recheck the README links in the registry renderer before lifting
the upload block. Relative links currently target the checkout.
