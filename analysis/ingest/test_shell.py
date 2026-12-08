"""Checks for the multi-label shell classifier on known command shapes."""
import unittest

from analysis.ingest.shell import classify, event_type, primary


class Shell(unittest.TestCase):
    def check(self, cmd, prim, reads=(), writes=(), run=None):
        c = classify(cmd)
        self.assertEqual(primary(c), prim, (cmd, c))
        for r in reads:
            self.assertIn(r, c['reads'], (cmd, c))
        for w in writes:
            self.assertIn(w, c['writes'], (cmd, c))
        if run is not None:
            self.assertEqual(c['run'], run, (cmd, c))

    def test_cases(self):
        self.check('cat src/a.py', 'read', reads=['src/a.py'])
        self.check('cat > notes/x.md <<\'EOF\'\nhello > world\nEOF', 'write', writes=['notes/x.md'])
        self.check('echo hi >> log.txt', 'write', writes=['log.txt'])
        self.check("sed -i '' 's/a/b/' app.css", 'write', writes=['app.css'])
        self.check("sed -n '1,20p' app.py", 'read', reads=['app.py'])
        self.check('cd repo && python3 - <<\'EOF\'\nopen("x.py")\nEOF', 'run', run=True)
        self.check('uv run python analysis/x.py 2>&1 | tail -5', 'run', run=True)
        self.check('git add -A && git commit -m "x"', 'run', run=True)
        self.check('git diff HEAD -- a.py', 'read', reads=['a.py'])
        self.check('grep -rn foo src | head', 'search')
        self.check('ls figures/', 'search')
        self.check('cp a.json b.json', 'write', reads=['a.json'], writes=['b.json'])
        self.check('python3 x.py > out.json 2>/dev/null', 'write', writes=['out.json'], run=True)
        self.check('tail -f /tmp/run.log', 'read', reads=['/tmp/run.log'])


if __name__ == '__main__':
    unittest.main()


class EventType(unittest.TestCase):
    def test_maps_to_spec_types(self):
        self.assertEqual(event_type('cat a.py')[0], 'read')
        self.assertEqual(event_type("sed -i '' 's/a/b/' a.py")[0], 'edit')
        self.assertEqual(event_type('grep -rn x src')[0], 'search')
        t, info = event_type('cd repo && cat a.py | grep x && python run.py')
        self.assertEqual(t, 'run')
        self.assertEqual(info['labels'], ['reads', 'searches', 'run'])
        self.assertIn('a.py', info['reads'])
