# SPDX-License-Identifier: MIT OR Apache-2.0
"""MkDocs hooks for the deblais site.

- The home page (docs/index.md) is README.md, with its links rewritten:
  ``docs/x.md`` and ``https://keckj.github.io/deblais/x/`` become ``x.md``, and ``docs/images/`` becomes ``images/``; the
  light and dark logos of the README follow the color scheme of the site.
- Links to files outside docs/ (licenses, sources) point to GitHub.
"""

import re
from pathlib import Path

BLOB = "https://github.com/keckj/deblais/blob/main/"
TREE = "https://github.com/keckj/deblais/tree/main/"
_ROOT_FILES = ("LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY.md", "CHANGELOG.md")
_ROOT_DIRS = ("include", "examples", "python", "tests", "tools")


def on_page_markdown(markdown, page, config, **kwargs):
    prefix = ""
    if page.file.src_uri == "index.md":
        markdown = (Path(config.config_file_path).parent / "README.md").read_text()
        markdown = re.sub(r"\((?:\./)?docs/", "(", markdown).replace('src="docs/', 'src="')
        # links to the site from the README stay inside the site, checked by --strict
        markdown = re.sub(
            r"\(https://keckj\.github\.io/deblais/([a-z-]+)/(#[^)]*)?\)",
            lambda m: f"({m.group(1)}.md{m.group(2) or ''})",
            markdown,
        )
        # Keep each figure's description when mapping its sources to the site themes.
        markdown = re.sub(
            r'<picture>\s*<source\b[^>]*\bsrcset="docs/([^"]+)"[^>]*>\s*'
            r'<img\b([^>]*?)\bsrc="([^"]+)"([^>]*)>\s*</picture>',
            lambda m: (f'<img{m[2]}src="{m[3]}#only-light"{m[4]}>' f'<img{m[2]}src="{m[1]}#only-dark"{m[4]}>'),
            markdown,
            flags=re.S,
        )
    else:
        prefix = r"\.\./"
    for name in _ROOT_FILES:
        markdown = re.sub(rf"\({prefix}{re.escape(name)}\)", f"({BLOB}{name})", markdown)
    dirs = "|".join(_ROOT_DIRS)
    markdown = re.sub(rf"\({prefix}((?:{dirs})/[^)]*/)\)", lambda m: f"({TREE}{m.group(1)})", markdown)
    markdown = re.sub(rf"\({prefix}((?:{dirs})/[^)]*)\)", lambda m: f"({BLOB}{m.group(1)})", markdown)
    return markdown
