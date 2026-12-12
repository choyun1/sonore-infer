# Project website

The website is built from the repository's own Markdown, so it never holds
a copy that can fall behind. `build.py` gathers the pages, rewrites their
links, adds the navigation and runs [MkDocs](https://www.mkdocs.org/):

| On the site | From |
|---|---|
| Overview (home page) | `docs/overview.md` |
| Methods | `docs/methods.md` |
| Results | `results/README.md` and every page in `results/`, with `results/plots/` and `results/data/` |
| Design | `docs/README.md` and every document in `docs/design/` |
| Code | the main `README.md` |

A new results page or design document appears on the site with no change
here. The menu groups the pages by direction:

- **Results**: first the pages that gather the experiments of one
  phenomenon, in the order of the first ID each holds, each titled with
  the IDs it holds (for example "Two notes (B01–B04, C01)"); then the
  pages of one experiment each, grouped by the letter of the ID
  (`RESULT_GROUPS` in `build.py`: A mistuned harmonic, B two notes, and so
  on), in ID order. An experiment's old page, once gathered, carries a
  line `<!-- moved: page.md#id -->`; it stays on the site for old links
  but leaves the menu, and its ID goes into the gathering page's title.
- **Design** by the group each document names, in the order of the table
  in `docs/README.md`.

Each page's menu title comes from a line under its first heading that
GitHub and the site do not show, an HTML comment:

    <!-- nav: Gammatone cochleagram -->                   results page: shown as "A01 Gammatone cochleagram"
    <!-- nav: Listener noise; group: Relative pitch -->   design document: its short name and its group

A page without the line is titled by its first heading; a design document
without a group goes under "Other". Links to files that are not on the site (code, tools,
tests) go to the file on GitHub. Mathematics is written as `$...$` and
`$$...$$`, which GitHub renders too; on the site MathJax renders it.
The build fails if a page has more than one top-level heading: a line
that starts with `#` and a number, such as `#64` wrapped onto a new line,
is read as a heading and hides the rest of the page's sections from the
menu. Keep `PR #64` on one line.
Two things that GitHub accepts break a formula on the site, where it then
shows as raw TeX:

- A line of a formula that begins with `+` or `-` followed by a space,
  inside a list item, starts a new list item instead. Put the sign at the
  end of the line before.
- A `$$` block inside a list item needs a blank line before and after it,
  also before the next item. (`website/indented_math.py` lets the block be
  indented as the list item's text is.)

After building, `build.py` looks through every page for a `$`, `\(` or
`\[` that is outside a typeset formula and outside code, and fails the
build if it finds one, naming the page and the text.

## Build it

    pip install -r website/requirements.txt
    python website/build.py            # writes website/_build/site; fails on a broken link or raw TeX
    python website/build.py --serve    # the same, at http://localhost:8000

The workflow `.github/workflows/website.yml` builds the site on every pull
request and push to main, and keeps it as a download (the run's "website"
artifact).

## Publishing

The site is published at https://choyun1.github.io/sonore-infer/ when
both of these are set: in the repository's Settings,
Pages, set the source to "GitHub Actions"; then in Settings, Secrets and
variables, Actions, Variables, add `PUBLISH_WEBSITE` with the value `true`.
The next push to main deploys. Removing the variable stops further deploys;
unpublishing the site is done in the Pages settings.
