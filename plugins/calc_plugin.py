"""Calculator plugin for KILLER."""
import ast
import operator

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        result = _BIN_OPS[type(node.op)](left, right)
        if abs(result) > 10**100:
            raise ValueError("result too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


class PLUGIN:
    name = "calc"
    description = "Calculator: 'calc <expression>'"
    patterns = ["calc", "calculate", "compute", "math", "+", "-", "*", "/"]

    def run(self, args, executor, session):
        if not args:
            return print("[!] usage: calc <expression>")
        expression = " ".join(args).replace("^", "**")
        if len(expression) > 200:
            return print("[!] expression too long")
        try:
            result = _eval_node(ast.parse(expression, mode="eval"))
            print(f"[+] {expression} = {result}")
        except Exception as e:
            print(f"[!] Error: {e}")
