from __future__ import annotations

import sympy as sp

from server.math_creator.common import nz, pack_number, pack_text, pos
from server.math_creator.types import Generator, Step


def sample_distance(rng, difficulty: int) -> dict:
    span = 2 + difficulty * 2
    for _ in range(20):
        x1, y1 = rng.randint(-span, span), rng.randint(-span, span)
        x2, y2 = rng.randint(-span, span), rng.randint(-span, span)
        if (x1, y1) != (x2, y2):
            return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return {"x1": 0, "y1": 0, "x2": 3, "y2": 4}


def solve_distance(params: dict):
    dx = sp.Integer(params["x2"] - params["x1"])
    dy = sp.Integer(params["y2"] - params["y1"])
    dist = sp.sqrt(sp.simplify(dx**2 + dy**2))
    steps = [
        Step("Differences", sp.latex(sp.Matrix([dx, dy])), "Subtract the coordinates."),
        Step("Distance", sp.latex(dist), "Take the square root of the sum of squares."),
    ]
    return pack_number(
        dist,
        prompt=(
            f"Find the exact distance between ({params['x1']}, {params['y1']}) "
            f"and ({params['x2']}, {params['y2']})."
        ),
        latex=sp.latex(dist),
        steps=steps,
    )


def sample_area(rng, difficulty: int) -> dict:
    span = 2 + difficulty
    for _ in range(40):
        pts = [(rng.randint(-span, span), rng.randint(-span, span)) for _ in range(3)]
        if len(set(pts)) < 3:
            continue
        if _shoelace(pts) != 0:
            return {"points": [list(p) for p in pts]}
    return {"points": [[0, 0], [4, 0], [0, 3]]}


def _shoelace(points: list[tuple[int, int]]) -> sp.Expr:
    total = sp.Integer(0)
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += sp.Integer(x1) * sp.Integer(y2) - sp.Integer(x2) * sp.Integer(y1)
    return sp.simplify(sp.Abs(total) / 2)


def solve_area(params: dict):
    points = [(int(x), int(y)) for x, y in params["points"]]
    area = _shoelace(points)
    pretty = ", ".join(f"({x},{y})" for x, y in points)
    steps = [
        Step("Vertices", pretty, "List the vertices in order around the polygon."),
        Step("Shoelace", sp.latex(area), "Half the absolute value of the shoelace sum is the area."),
    ]
    return pack_number(
        area,
        prompt=f"Find the area of the polygon with vertices {pretty}.",
        latex=sp.latex(area),
        steps=steps,
    )


def sample_circle(rng, difficulty: int) -> dict:
    return {"r": pos(rng, difficulty, lo=1, hi=3 + difficulty), "which": rng.choice(["area", "circumference"])}


def solve_circle(params: dict):
    r = sp.Integer(params["r"])
    if params["which"] == "area":
        value = sp.pi * r**2
        prompt = f"Find the exact area of a circle of radius {r}."
        speak = "The area is pi r squared."
    elif params["which"] == "circumference":
        value = 2 * sp.pi * r
        prompt = f"Find the exact circumference of a circle of radius {r}."
        speak = "The circumference is 2 pi r."
    else:
        raise ValueError(params["which"])
    steps = [Step("Formula", sp.latex(sp.simplify(value)), speak)]
    return pack_number(value, prompt=prompt, latex=sp.latex(sp.simplify(value)), steps=steps)


def sample_midpoint(rng, difficulty: int) -> dict:
    span = 3 + difficulty * 2
    return {
        "x1": rng.randint(-span, span),
        "y1": rng.randint(-span, span),
        "x2": nz(rng, difficulty, limit=span),
        "y2": rng.randint(-span, span),
    }


def solve_midpoint(params: dict):
    mx = sp.Rational(params["x1"] + params["x2"], 2)
    my = sp.Rational(params["y1"] + params["y2"], 2)
    answer = f"({sp.sstr(mx)}, {sp.sstr(my)})"
    answer_latex = rf"\left({sp.latex(mx)}, {sp.latex(my)}\right)"
    steps = [
        Step("Average", answer_latex, "The midpoint averages each coordinate."),
    ]
    return pack_text(
        prompt=(
            f"Find the midpoint of ({params['x1']}, {params['y1']}) "
            f"and ({params['x2']}, {params['y2']})."
        ),
        latex=answer_latex,
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        value=None,
    )


GENERATORS = [
    Generator("geometry", "distance", "Distance", "Exact Euclidean distance.", sample_distance, solve_distance),
    Generator("geometry", "polygon_area", "Polygon area", "Shoelace area of an integer polygon.", sample_area, solve_area),
    Generator("geometry", "circle", "Circle measure", "Exact area or circumference.", sample_circle, solve_circle),
    Generator("geometry", "midpoint", "Midpoint", "Coordinate midpoint.", sample_midpoint, solve_midpoint),
]
