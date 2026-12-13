"""Build a standalone, offline view of the repository. No scripts from the repo run."""

import re
from base64 import b64encode
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Keyword, Literal, Name, String
from pygments.util import ClassNotFound

root = Path(__file__).resolve().parents[1]
output = root / 'build' / 'preview.html'
icons = {
    'book': '<path d="M12 6Q8 3 2 5v14q5-2 10 1 5-3 10-1V5Q16 3 12 6v14"/>',
    'layers': '<path d="M2 7 12 2l10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    'usage': '<rect x="2" y="4" width="20" height="16" rx="2.5"/><path d="m6 9 3 3-3 3m6 0h5"/>',
    'db': '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    'scale': '<path d="M12 3v17M6 21h12M3 6h18M6 6l-4 9c1 4 7 4 8 0L6 6m12 0-4 9c1 4 7 4 8 0L18 6m-16 9h8m4 0h8"/>',
    'moon': '<path d="M20 15A9 9 0 0 1 9 3a9.5 9.5 0 1 0 11 12Z"/>',
    'sun': '<circle cx="12" cy="12" r="4.8"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12l2 2M4 20l2-2M18 6l2-2"/>',
    'x': '<path d="M5 5l14 14M19 5 5 19"/>',
    'top': '<path d="M12 20V4M5 11l7-7 7 7"/>',
    'file': '<path d="M5 2h9l5 5v15H5zM14 2v6h5M9 12h6M9 16h6"/>',
    'code': '<path d="m7 6-6 6 6 6m10-12 6 6-6 6M14 3l-4 18"/>',
    'search': '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
    'copy': '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2"/>',
    'menu': '<path d="M4 6h16M4 12h16M4 18h16"/>',
    'down': '<path d="m6 9 6 6 6-6"/>',
}


def icon(name):
    return ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{icons[name]}</svg>')


nav = {
    'overview': ('Overview', 'book', 'README.md'),
    'usage': ('Usage', 'usage', 'docs/usage.md'),
    'design': ('Design', 'layers', 'docs/design.md'),
    'memory': ('Memory', 'db', 'docs/memory.md'),
    'source': ('Source', 'code', 'examples/offline.py'),
    'licenses': ('Licenses', 'scale', 'NOTICE.md'),
}
files = {path: (slug, slug) for slug, (_, _, path) in nav.items()}
for pattern in ['src/pa_harness/*.py', 'tests/*.py', 'tools/build_preview.py', 'tools/view.html', 'pyproject.toml']:
    for file in sorted(root.glob(pattern)):
        path = file.relative_to(root).as_posix()
        files[path] = ('source', path.replace('/', '-').replace('.', '-'))
files.update({
    'LICENSE': ('licenses', 'license'),
    'LICENSES/CC-BY-4.0.txt': ('licenses', 'cc-by-4-0'),
    'LICENSES/nanobot-MIT.txt': ('licenses', 'nanobot-mit'),
})
license_names = {
    'NOTICE.md': 'Licensing and attribution',
    'LICENSE': 'MIT License',
    'LICENSES/CC-BY-4.0.txt': 'CC BY 4.0',
    'LICENSES/nanobot-MIT.txt': 'nanobot MIT notice',
}


def highlight(text, language, numbered=False):
    """Keep all source text, including exact indentation and trailing newlines."""
    try:
        lexer = get_lexer_by_name(language)
    except ClassNotFound:
        return escape(text, quote=False)
    categories = [(Comment, 'comment'), (Keyword, 'keyword'), (String, 'string'),
                  (Literal, 'literal'), (Name.Function, 'function'), (Name.Class, 'function'),
                  (Name.Builtin, 'literal'), (Name.Decorator, 'function')]
    parts = []
    for _, kind, raw in lexer.get_tokens_unprocessed(text):
        tag = next((name for token, name in categories if kind in token), '')
        for i, value in enumerate(raw.split('\n')):
            if i:
                parts.append('\n')
            if value:
                safe = escape(value, quote=False)
                parts.append(f'<span class="{tag}">{safe}</span>' if tag else safe)
    colored = ''.join(parts)
    if not numbered:
        return colored
    lines = colored.split('\n')
    if lines[-1] == '':
        lines.pop()
    result = '\n'.join(
        f'<span class="line" data-number="{i}">{line}</span>' for i, line in enumerate(lines, 1)
    )
    return result + ('\n' if text.endswith('\n') else '')


md = MarkdownIt('commonmark', {'html': False, 'highlight': lambda text, lang, _: highlight(text, lang)}).enable('table')
documents = {}
headings = {}
tables = defaultdict(list)
for path, (tab, slug) in files.items():
    if not re.fullmatch(r'[A-Za-z0-9_/.-]+', path) or not (root / path).resolve().is_relative_to(root):
        raise ValueError(f'Unexpected file path: {path}')
    if not path.endswith('.md'):
        continue
    tokens = md.parse((root / path).read_text(encoding='utf-8'))
    documents[path] = tokens
    for index, node in enumerate(tokens):
        if node.type != 'heading_open':
            continue
        title = ''.join(t.content for t in tokens[index + 1].children if t.type in {'code_inline', 'text'})
        orig = re.sub(r'[^\w\s-]', '', title.lower()).replace(' ', '-')
        anchor, count = orig, 0
        while (path, anchor) in headings:
            count += 1
            anchor = f'{orig}-{count}'
        heading_id = f'{slug}--{anchor}'
        node.attrSet('id', heading_id)
        headings[(path, anchor)] = heading_id
        if node.tag == 'h2':
            tables[slug].append(f'<a href="#{heading_id}">{escape(title)}</a>')


def local_link(filename, url):
    parsed = urlsplit(url)
    if parsed.netloc or parsed.scheme:
        raise ValueError(f'Unexpected external URL: {url}')
    path = (root / filename).parent / unquote(parsed.path) if parsed.path else root / filename
    dest = path.resolve().relative_to(root).as_posix()
    if dest in {'assets/cover.svg', 'assets/architecture.svg'}:
        return '#asset-' + path.stem
    if path.is_dir():
        dest = next(name for name in files if (root / name).is_relative_to(path.resolve()))
    fragment = unquote(parsed.fragment)
    if fragment and (dest, fragment) in headings:
        return '#' + headings[dest, fragment]
    if fragment and re.fullmatch(r'L\d+(?:-L\d+)?', fragment) and files[dest][0] == 'source':
        return '#' + files[dest][1] + '--' + fragment.split('-')[0]
    if fragment:
        raise ValueError(f'Unknown anchor in {filename}: {url}')
    return '#' + files[dest][1]


def article_content(filename, tab):
    if filename not in documents:
        raw = (root / filename).read_text(encoding='utf-8')
        if tab == 'licenses':
            return f'<h1>{license_names[filename]}</h1><pre class="legal">{escape(raw)}</pre>'
        language = {'.py': 'python', '.toml': 'toml', '.html': 'html'}[Path(filename).suffix]
        highlighted = highlight(raw, language, numbered=True)
        return ('<template><pre class="source" tabindex="0" aria-label="Source code"><code>'
                + highlighted + '</code></pre></template>')
    for node in documents[filename]:
        for child in node.children or []:
            if child.type == 'image':
                url = child.attrGet('src')
                dest = ((root / filename).parent / unquote(url)).resolve()
                if not dest.is_relative_to(root / 'assets') or dest.suffix != '.svg':
                    raise ValueError(f'Unexpected image: {url}')
                data = b64encode(dest.read_bytes()).decode()
                child.attrSet('src', 'data:image/svg+xml;base64,' + data)
                child.attrSet('class', 'cover' if dest.stem == 'cover' else 'diagram')
                child.attrSet('data-asset', dest.stem)
            if child.type != 'link_open':
                continue
            url = child.attrGet('href')
            if url.startswith(('https://', 'http://')):
                child.attrSet('target', '_blank')
                child.attrSet('rel', 'noopener noreferrer')
            else:
                child.attrSet('href', local_link(filename, url))
    html = md.renderer.render(documents[filename], md.options, {})
    html = html.replace('<table>', '<div class="table-wrap"><table>').replace('</table>', '</table></div>')
    return html


tabs = []
pages = []
contents = []
groups = defaultdict(list)
for section, (label, glyph, _) in nav.items():
    tabs.append(f'<a href="#{section}" id="nav-{section}">{icon(glyph)}{label}</a>')
for filename, (tab, slug) in files.items():
    category = 'Documents' if tab not in ('source', 'licenses') else nav[tab][0]
    if category == 'Source':
        category = str(Path(filename).parent) if '/' in filename else 'Project'
    groups[category].append((filename, slug))
    visible = '' if slug == 'overview' else ' hidden'
    content = article_content(filename, tab)
    pages.append(f'<article id="{slug}" data-tab="{tab}" data-file="{escape(filename)}"{visible}>{content}</article>')
    if tables[slug]:
        contents.append(f'<div class="toc" id="toc-{slug}"{visible}>' + ''.join(tables[slug]) + '</div>')

options, indexes, finder = [], [], []
for category, entries in groups.items():
    glyph = 'file' if category in ('Licenses', 'Documents') else 'code'
    entries_html, finder_items = [], []
    if category != 'Documents':
        options.append(f'<optgroup label="{category}" data-type="{files[entries[0][0]][0]}">')
    for filename, slug in entries:
        label = license_names.get(filename, Path(filename).name)
        if category != 'Documents':
            options.append(f'<option value="{slug}">{escape(filename)}</option>')
        entries_html.append(f'<a href="#{slug}">{icon(glyph)}{escape(label)}</a>')
        finder_items.append(f'<a href="#{slug}">{icon(glyph)}<span>{escape(filename)}</span></a>')
    if category != 'Documents':
        options.append('</optgroup>')
        css = 'license-list' if category == 'Licenses' else 'source-list'
        indexes.append(f'<div class="{css}"><h4>{category}</h4>' + ''.join(entries_html) + '</div>')
    finder.append(f'<div><h4>{category}</h4>' + ''.join(finder_items) + '</div>')

parts = {name: icon(name) for name in icons}
parts.update(tabs=''.join(tabs), pages='\n'.join(pages), contents='\n'.join(contents),
             finder=''.join(finder), options=''.join(options), indexes=''.join(indexes))
template = Path(__file__).with_name('view.html').read_text(encoding='utf-8')
preview = re.sub(r'@@(\w+)@@', lambda match: parts[match[1]], template)
output.parent.mkdir(exist_ok=True)
output.write_text(preview, encoding='utf-8')
print(f'Built {output.relative_to(root)} with {len(files)} files ({output.stat().st_size:,} bytes).')
