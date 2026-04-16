# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'Vein Segmentation'
copyright = '2026, Eva Pohlen, Marco Spengler'
author = 'Eva Pohlen, Marco Spengler'
release = '1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinxcontrib.mermaid',
]

# Mermaid (class diagrams, etc.): client-side render in HTML (no Node/puppeteer at build time).
mermaid_version = '11.4.0'
mermaid_use_subprocess = False

# Import PyQt-based modules during autodoc without a working Qt runtime (e.g. headless CI).
autodoc_mock_imports = ['PyQt5']

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_title = 'ConceptHacK: Vein Segmentation'
html_static_path = ['_static']
html_css_files = ['mermaid-sphinxawesome.css']
html_permalinks_icon = '<span>#</span>'
html_theme = 'sphinxawesome_theme'
html_logo = "_static/logo.jpg"
html_sidebars = {
   '**': ['globaltoc.html']
}

# -- Paths to source code-----------------------------------------------------
import sys
from pathlib import Path
sys.path.insert(0, str(Path("..", "src").resolve()))
sys.path.insert(1, str(Path("..", "tests").resolve()))
sys.path.insert(2, str(Path("..", "..", "vein-segmentation").resolve()))
