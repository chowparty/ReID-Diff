import ast

with open("benchmarks(relight+facehallucination).py", "r") as f:
    tree = ast.parse(f.read())

for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef):
        print(f"Class: {node.name}")
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                print(f"  Method: {item.name}")
    elif isinstance(node, ast.FunctionDef):
        print(f"Function: {node.name}")