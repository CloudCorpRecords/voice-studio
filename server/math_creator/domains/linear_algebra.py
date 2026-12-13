from __future__ import annotations

import sympy as sp

from server.math_creator.common import matrix_phrase, nz, pack_number, pack_text
from server.math_creator.types import Generator, Step


def _matrix(rows: list[list[int]]) -> sp.Matrix:
    return sp.Matrix(rows)


def sample_det2(rng, difficulty: int) -> dict:
    limit = 3 + difficulty
    return {"matrix": [[nz(rng, difficulty, limit=limit), nz(rng, difficulty, limit=limit)] for _ in range(2)]}


def solve_det2(params: dict):
    matrix = _matrix(params["matrix"])
    det = matrix.det()
    steps = [
        Step("Matrix", sp.latex(matrix), "For a 2 by 2 matrix, the determinant is ad minus bc."),
        Step("Determinant", sp.latex(det), "Subtract the products of the diagonals."),
    ]
    return pack_number(
        det,
        prompt=f"Compute the determinant of the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        steps=steps,
    )


def sample_det3(rng, difficulty: int) -> dict:
    limit = 2 + difficulty // 2
    return {
        "matrix": [[rng.randint(-limit, limit) for _ in range(3)] for _ in range(3)],
    }


def solve_det3(params: dict):
    matrix = _matrix(params["matrix"])
    det = sp.simplify(matrix.det())
    steps = [
        Step("Matrix", sp.latex(matrix), "Expand the 3 by 3 determinant along the first row."),
        Step("Determinant", sp.latex(det), "Sum the signed 2 by 2 minors."),
    ]
    return pack_number(
        det,
        prompt=f"Compute the determinant of the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        steps=steps,
    )


def sample_trace(rng, difficulty: int) -> dict:
    size = 2 if difficulty < 3 else 3
    limit = 4 + difficulty
    return {"matrix": [[rng.randint(-limit, limit) for _ in range(size)] for _ in range(size)]}


def solve_trace(params: dict):
    matrix = _matrix(params["matrix"])
    trace = sp.simplify(matrix.trace())
    steps = [
        Step("Diagonal", sp.latex(matrix), "The trace is the sum of the diagonal entries."),
        Step("Trace", sp.latex(trace), "Add those diagonal entries."),
    ]
    return pack_number(
        trace,
        prompt=f"Compute the trace of the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        steps=steps,
    )


def sample_frobenius(rng, difficulty: int) -> dict:
    rows = 2 if difficulty < 4 else 3
    cols = 2 if difficulty < 3 else 3
    limit = 3 + difficulty // 2
    return {"matrix": [[rng.randint(-limit, limit) for _ in range(cols)] for _ in range(rows)]}


def solve_frobenius(params: dict):
    matrix = _matrix(params["matrix"])
    value = sp.simplify(sum(entry**2 for entry in matrix))
    steps = [
        Step("Entries", sp.latex(matrix), "The squared Frobenius norm is the sum of the squares of the entries."),
        Step("Sum of squares", sp.latex(value), "Square every entry and add."),
    ]
    return pack_number(
        value,
        prompt=f"Compute the squared Frobenius norm of the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        steps=steps,
    )


def sample_matvec(rng, difficulty: int) -> dict:
    rows = 2 if difficulty < 4 else 3
    cols = 2 if difficulty < 3 else 3
    limit = 3 + difficulty // 2
    return {
        "matrix": [[rng.randint(-limit, limit) for _ in range(cols)] for _ in range(rows)],
        "vector": [nz(rng, difficulty, limit=limit) for _ in range(cols)],
    }


def solve_matvec(params: dict):
    matrix = _matrix(params["matrix"])
    vector = sp.Matrix(params["vector"])
    product = sp.simplify(matrix * vector)
    answer = sp.sstr(product)
    steps = [
        Step("Product", sp.latex(matrix) + sp.latex(vector), "Multiply the matrix by the column vector."),
        Step("Result", sp.latex(product), "Each row is the dot product of that row with the vector."),
    ]
    return pack_text(
        prompt=(
            f"Compute the product of the matrix with {matrix_phrase(params['matrix'])} "
            f"and the column vector ({', '.join(str(v) for v in params['vector'])})."
        ),
        latex=sp.latex(matrix) + sp.latex(vector),
        answer=answer,
        answer_latex=sp.latex(product),
        steps=steps,
        value=None,
    )


def sample_quadratic_form(rng, difficulty: int) -> dict:
    limit = 2 + difficulty // 2
    a = rng.randint(-limit, limit)
    c = rng.randint(-limit, limit)
    b = rng.randint(-limit, limit)
    return {
        "a": a,
        "b": b,
        "c": c,
        "x": nz(rng, difficulty, limit=limit + 1),
        "y": nz(rng, difficulty, limit=limit + 1),
    }


def solve_quadratic_form(params: dict):
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    c = sp.Integer(params["c"])
    x = sp.Integer(params["x"])
    y = sp.Integer(params["y"])
    matrix = sp.Matrix([[a, b], [b, c]])
    vector = sp.Matrix([x, y])
    value = sp.simplify((vector.T * matrix * vector)[0])
    steps = [
        Step("Symmetric matrix", sp.latex(matrix), "The quadratic form is x transpose A x."),
        Step("Vector", sp.latex(vector), "Substitute the given vector."),
        Step("Value", sp.latex(value), "Expand a x squared + 2b xy + c y squared."),
    ]
    return pack_number(
        value,
        prompt=(
            "Compute x transpose A x for the symmetric matrix with "
            f"{matrix_phrase([[params['a'], params['b']], [params['b'], params['c']]])} "
            f"and vector ({params['x']}, {params['y']})."
        ),
        latex=sp.latex(matrix) + sp.latex(vector),
        steps=steps,
    )


def sample_rank(rng, difficulty: int) -> dict:
    if difficulty <= 2:
        u = nz(rng, difficulty, limit=4)
        v = nz(rng, difficulty, limit=4)
        s = rng.randint(-3, 3)
        t = rng.randint(-3, 3)
        return {"matrix": [[u * s, u * t], [v * s, v * t]]}
    r1 = [nz(rng, difficulty, limit=3), nz(rng, difficulty, limit=3), rng.randint(-2, 2)]
    r2 = [rng.randint(-2, 2), nz(rng, difficulty, limit=3), nz(rng, difficulty, limit=3)]
    scale = rng.randint(-2, 2)
    r3 = [scale * r1[j] + r2[j] for j in range(3)]
    return {"matrix": [r1, r2, r3]}


def solve_rank(params: dict):
    matrix = _matrix(params["matrix"])
    rank = sp.Integer(matrix.rank())
    steps = [
        Step("Matrix", sp.latex(matrix), "Row-reduce and count the nonzero rows."),
        Step("Rank", sp.latex(rank), "The rank is the dimension of the row space."),
    ]
    return pack_number(
        rank,
        prompt=f"Find the rank of the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        steps=steps,
    )


def sample_inverse2(rng, difficulty: int) -> dict:
    limit = 2 + difficulty // 2
    for _ in range(40):
        matrix = [[nz(rng, difficulty, limit=limit), nz(rng, difficulty, limit=limit)] for _ in range(2)]
        if sp.Matrix(matrix).det() in (-1, 1):
            return {"matrix": matrix}
    return {"matrix": [[1, 0], [0, 1]]}


def solve_inverse2(params: dict):
    matrix = _matrix(params["matrix"])
    det = matrix.det()
    if det == 0:
        raise ValueError("singular")
    inverse = sp.simplify(matrix.inv())
    steps = [
        Step("Determinant", sp.latex(det), "Require a nonzero determinant."),
        Step("Inverse", sp.latex(inverse), "Swap diagonals, negate off-diagonals, and divide by the determinant."),
    ]
    return pack_text(
        prompt=f"Invert the matrix with {matrix_phrase(params['matrix'])}.",
        latex=sp.latex(matrix),
        answer=sp.sstr(inverse),
        answer_latex=sp.latex(inverse),
        steps=steps,
        value=None,
    )


GENERATORS = [
    Generator("linear_algebra", "det2", "2×2 determinant", "ad − bc.", sample_det2, solve_det2),
    Generator("linear_algebra", "det3", "3×3 determinant", "Expansion by minors.", sample_det3, solve_det3),
    Generator("linear_algebra", "trace", "Trace", "Sum of the diagonal.", sample_trace, solve_trace),
    Generator("linear_algebra", "frobenius_sq", "Squared Frobenius norm", "Sum of squares of entries.", sample_frobenius, solve_frobenius),
    Generator("linear_algebra", "matvec", "Matrix-vector product", "Exact integer matrix times a vector.", sample_matvec, solve_matvec),
    Generator("linear_algebra", "quadratic_form", "Quadratic form", "x transpose A x for a symmetric 2×2 matrix.", sample_quadratic_form, solve_quadratic_form),
    Generator("linear_algebra", "rank", "Matrix rank", "Rank of a small integer matrix, including constructed dependencies.", sample_rank, solve_rank),
    Generator("linear_algebra", "inverse2", "2×2 inverse", "Exact inverse of a unimodular integer matrix.", sample_inverse2, solve_inverse2),
]
