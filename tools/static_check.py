"""Coarse static check: unbound names + intra-package imports that do not exist. No dependencies."""
import ast, builtins, sys
from pathlib import Path

pkg = Path(sys.argv[1] if len(sys.argv) > 1 else "c2c")
mods = {p.stem: p for p in pkg.glob("*.py")}


def top_level_names(tree):
    out = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in ast.walk(n):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    out.add(t.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.If, ast.Try)):
            for t in ast.walk(n):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    out.add(t.id)
                if isinstance(t, (ast.FunctionDef, ast.ClassDef)):
                    out.add(t.name)
                if isinstance(t, (ast.Import, ast.ImportFrom)):
                    for a in t.names:
                        out.add((a.asname or a.name).split(".")[0])
    return out


trees = {m: ast.parse(p.read_text(), str(p)) for m, p in mods.items()}
tops = {m: top_level_names(t) for m, t in trees.items()}
problems = 0
for m, tree in trees.items():
    bound = set(dir(builtins)) | {"__file__", "__name__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            if not isinstance(n, ast.ClassDef):
                a = n.args
                for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]:
                    if x is not None:
                        bound.add(x.arg)
        elif isinstance(n, ast.Lambda):
            a = n.args
            for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]:
                if x is not None:
                    bound.add(x.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
            print(f"{m}.py:{n.lineno}: undefined name '{n.id}'"); problems += 1
        if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module in mods and n.module != m:
            for a in n.names:
                if a.name not in tops[n.module]:
                    print(f"{m}.py:{n.lineno}: '{a.name}' is not defined in c2c/{n.module}.py"); problems += 1
        if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module is None:
            for a in n.names:
                if a.name not in mods:
                    print(f"{m}.py:{n.lineno}: no module c2c/{a.name}.py"); problems += 1
print("static check:", "OK" if not problems else f"{problems} problem(s)")
sys.exit(1 if problems else 0)
