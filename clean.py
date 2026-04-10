import ast

def clean_source(code):
    cleaned_lines = []
    for line in code.splitlines():
        if line.strip().startswith("!"):   # ignore shell commands
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)

with open("benchmarks(relight+facehallucination).py", "r") as f:
    raw = f.read()

cleaned = clean_source(raw)
tree = ast.parse(cleaned)