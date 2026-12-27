# Configuration file for the Sphinx documentation builder, modelled on tequilahub/unitaria.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import glob
import inspect
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.abspath("../src"))

# -- Project information -----------------------------------------------------

project = "sunrise"
copyright = "2024, Fco. Javier del Arco Santos"
author = "Sunrise Developers"

# the commit the docs are built from: shown as version and used in the links to GitHub
commit = (
    subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
)
# DOCS_VERSION is set by the docs workflow for a release (e.g. "v0.3"), otherwise the docs are the devel version
release_tag = os.environ.get("DOCS_VERSION")
version = release_tag or f"git-{commit}"
release = version

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.imgmath",
    "myst_parser",
]

napoleon_google_docstring = False
napoleon_use_param = False
napoleon_use_ivar = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_readme.md", "_main_api.rst"]
# document each object once, in the module that defines it (not again where it is re-exported)
autosummary_ignore_module_all = True
autosummary_generate = True
default_role = "py:obj"

# optional backends, not installed with sunrise: mocked so that their modules can be documented
autodoc_mock_imports = ["psi4", "fqe", "ffsim", "MEAO", "frayedends"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    # local copy of tequila's inventory (from unitaria), so the build needs no network for it
    "tequila": (
        "https://tequilahub.github.io/tequila-tutorials/docs/sphinx",
        "tequila.inv",
    ),
}

# the module READMEs are the module pages
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath", "amsmath"]


def _readme_to_page(readme, page, api=None):
    """Write ``readme`` as the docs page ``page``, with links and images that work on the site.

    The READMEs are written for GitHub: links to other modules become links to their pages,
    links to examples and tests point to GitHub at the commit the docs are built from, and
    the centered HTML images become image directives.
    """
    base, docs = os.path.dirname(readme), os.path.dirname(page) or "."
    with open(readme) as f:
        text = f.read()

    def link(m):
        path = os.path.normpath(os.path.join(base, m.group(2)))
        if os.path.exists(os.path.join(path, "README.md")) and "src/sunrise/" in path:
            target = f"modules/{os.path.basename(path)}.md"
            return f"[{m.group(1)}]({os.path.relpath(target, docs)})"
        kind = "tree" if os.path.isdir(path) else "blob"
        return f"[{m.group(1)}](https://github.com/tequilahub/sunrise/{kind}/{commit}/{os.path.relpath(path, '..')})"

    def image(m):
        src, width, alt = m.groups()
        path = os.path.relpath(os.path.join(base, src), docs)
        return (
            f"```{{image}} {path}\n:width: {width}px\n:align: center\n:alt: {alt}\n```"
        )

    text = re.sub(r"(?<!!)\[([^\]]*)\]\((?!https?:|#)([^)\s]+)\)", link, text)
    text = re.sub(
        r'<p align="center"><img src="([^"]+)" width="(\d+)" alt="([^"]*)"/></p>',
        image,
        text,
    )
    if api:
        text += f"\n**API reference:** {{py:mod}}`{api}`\n"
    os.makedirs(docs, exist_ok=True)
    with open(page, "w") as f:
        f.write(text)


for _readme in sorted(glob.glob("../src/sunrise/*/README.md")):
    _module = os.path.basename(os.path.dirname(_readme))
    _readme_to_page(_readme, f"modules/{_module}.md", api=f"sunrise.{_module}")

# the introduction of the README (after the logo and badges, before the module table, if there is one)
# is included in the index page
_readme_to_page("../README.md", "_readme.md")
with open("_readme.md") as _f:
    _intro = "".join(_f.readlines()[6:]).split("\n# Modules")[0]
with open("_readme.md", "w") as _f:
    _f.write(_intro)

imgmath_image_format = "svg"
imgmath_use_preview = True
imgmath_font_size = 16

language = "en"

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"
html_title = "sunrise"
html_logo = "../sunrise_logo.png"
# the banner says which version this is and links to the other one (stable/ and devel/ next to each other)
if release_tag:
    _announcement = (
        f"Documentation of the release {release_tag}. "
        '<a href="https://tequilahub.github.io/sunrise/devel/">Development version</a>'
    )
else:
    _announcement = (
        f"Development version (devel, commit {commit}): some features are not in the PyPI "
        'release yet. <a href="https://tequilahub.github.io/sunrise/stable/">Stable version</a>'
    )
html_theme_options = {"announcement": _announcement}
pygments_style = "sphinx"
pygments_dark_style = "github-dark"
html_static_path = ["_static"]
html_css_files = ["css/imgmath_furo.css"]

# the objects users get from ``sun.`` (sunrise.__all__ without the subpackages), listed at the top of the API
# page with links to where they are documented: the module that defines them
from sphinx.ext.autodoc.mock import mock

with mock(autodoc_mock_imports):
    import sunrise

_main = {}
# older releases have no __all__: their public names instead
for _name in getattr(
    sunrise, "__all__", [n for n in dir(sunrise) if not n.startswith("_")]
):
    _obj = getattr(sunrise, _name)
    if (
        inspect.isclass(_obj) or inspect.isfunction(_obj)
    ) and _obj.__module__.startswith("sunrise"):
        _main[_obj.__name__] = f"{_obj.__module__}.{_obj.__name__}"
with open("_main_api.rst", "w") as _f:
    _f.write(".. autosummary::\n\n")
    _f.writelines(f"   ~{_main[_n]}\n" for _n in sorted(_main, key=str.lower))
