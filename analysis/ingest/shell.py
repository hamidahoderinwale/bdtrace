"""Multi-label classification of a shell command (ported from context-engine-evals, shell.py, 2026-12-07): which files it reads, writes, searches, and whether it runs code.

Replaces the first-word regex. Heredoc bodies are removed first (a heredoc feeding `cat > f` is a write of f;
feeding `python -` is a run). The command is split into segments on ; && || | and newlines; each segment's
redirections and leading command decide its labels:
  writes   > f, >> f (not /dev/null), sed -i / perl -i files, tee files, cp/mv destination, rm, mkdir, touch
  reads    < f, cat/head/tail/less/nl/wc/sed -n/awk/jq/diff file arguments, git show/log/diff/blame
  search   grep/rg/ag/find/ls/tree/fd, git grep/ls-files/status
  run      anything else (python, node, uv, pytest, npm, make, git commit, tmux, modal, ...)
A command can carry several labels. primary(): write > run > read > search (what the call mainly did).
"""
import re
import shlex

READERS = {'cat', 'head', 'tail', 'less', 'more', 'nl', 'wc', 'awk', 'jq', 'diff', 'bat', 'cut', 'sort', 'uniq', 'strings', 'file', 'stat', 'md5', 'shasum', 'xxd'}
SEARCHERS = {'grep', 'rg', 'ag', 'find', 'ls', 'tree', 'fd', 'locate', 'which'}
GIT_READ = {'show', 'log', 'diff', 'blame'}
GIT_SEARCH = {'grep', 'ls-files', 'status', 'branch', 'remote'}
SPLIT = re.compile(r'\s*(?:&&|\|\||;|\||\n)\s*')
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n.*?\n\s*\1\b", re.S)
FILEISH = re.compile(r'[\w.~/-]*[\w-]\.\w+$|^[\w.~-]*/[\w./-]+$')
ENV = re.compile(r'^\w+=')


def _tokens(seg):
    try:
        return shlex.split(seg, posix=True)
    except ValueError:
        return seg.split()


def classify(cmd):
    out = {'reads': [], 'writes': [], 'searches': [], 'run': False}
    cmd = HEREDOC.sub('<< HEREDOC', cmd)
    for seg in SPLIT.split(cmd.strip()):
        toks = _tokens(seg)
        while toks and (ENV.match(toks[0]) or toks[0] in ('cd', 'sudo', 'time', 'env', 'command', 'exec', 'nohup', '(', '{')):
            toks = toks[2:] if toks[0] == 'cd' else toks[1:]
        if not toks:
            continue
        args, i = [], 0
        while i < len(toks):                       # pull redirections out
            t = toks[i]
            m = re.match(r'^(\d?)(>>|>|<)(.*)$', t)
            if m and m.group(2) in ('>', '>>', '<') and not t.startswith('<<'):
                target = m.group(3) or (toks[i + 1] if i + 1 < len(toks) else '')
                i += 1 if m.group(3) else 2
                if target.startswith('&') or target in ('/dev/null', ''):
                    continue
                (out['reads'] if m.group(2) == '<' else out['writes']).append(target)
                continue
            if t.startswith('<<'):
                i += 1 if t != '<<' else 2
                continue
            args.append(t); i += 1
        if not args:
            continue
        head, rest = args[0].rsplit('/', 1)[-1], args[1:]
        files = [a for a in rest if not a.startswith('-') and FILEISH.search(a)]
        if head in ('sed', 'perl') and any(a.startswith('-i') for a in rest):
            out['writes'] += files
        elif head == 'tee':
            out['writes'] += files
        elif head in ('cp', 'mv') and len(files) >= 2:
            out['reads'] += files[:-1]; out['writes'].append(files[-1])
        elif head in ('rm', 'mkdir', 'touch'):
            out['writes'] += files
        elif head == 'sed' or head in READERS:
            out['reads'] += files
        elif head in SEARCHERS:
            out['searches'] += files or ['.']
        elif head == 'git' and rest:
            sub = rest[0]
            if sub in GIT_READ:
                out['reads'] += files or ['.']
            elif sub in GIT_SEARCH:
                out['searches'] += files or ['.']
            else:
                out['run'] = True
        elif head in ('echo', 'printf', 'true', 'false', 'test', '[', 'export', 'set', 'pwd', 'sleep', 'date', 'for', 'do', 'done', 'if', 'then', 'fi', 'else', 'while'):
            continue
        else:
            out['run'] = True
    return out


def primary(c):
    if c['writes']:
        return 'write'
    if c['run']:
        return 'run'
    if c['reads']:
        return 'read'
    if c['searches']:
        return 'search'
    return 'run'


EVENT_OF_PRIMARY = {'write': 'edit', 'run': 'run', 'read': 'read', 'search': 'search'}


def event_type(cmd):
    """Single trace event type for a shell command (spec EVENT_TYPES), plus the full label set and touched paths."""
    c = classify(cmd)
    labels = sorted(k for k in ('reads', 'writes', 'searches') if c[k]) + (['run'] if c['run'] else [])
    return EVENT_OF_PRIMARY[primary(c)], dict(labels=labels, reads=c['reads'][:20], writes=c['writes'][:20])
