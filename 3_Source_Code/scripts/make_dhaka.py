"""Draw the Dhaka-cloth patterns as small SVG tiles. Each motif is a quarter that is mirrored, like a woven one."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "website" / "assets"
MOTIF = """
R...........
RR.........Y
.RR.......YY
..RR.....YYG
...RR...YYGG
....RR.YYGGW
....RRYYGGWW
...RR.YGGWWP
..RR.YYGWWPP
.RR.YYGGWPPK
RR.YYGGWPPKK
R.YYGGWWPKKK
""".split()


def tile(name, ground, colours):
    rows = [r + r[::-1] for r in MOTIF]
    rows += rows[::-1]
    cells = []
    for y, row in enumerate(rows):
        x = 0
        while x < len(row):
            end = x
            while end < len(row) and row[end] == row[x]:
                end += 1
            if row[x] != ".":
                cells.append(f'<path fill="{colours[row[x]]}" d="M{x} {y}h{end - x}v1H{x}z"/>')
            x = end
    size = len(rows)
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="96" height="96" '
        f'shape-rendering="crispEdges"><path fill="{ground}" d="M0 0h{size}v{size}H0z"/>{"".join(cells)}</svg>')


tile("dhaka-red.svg", "#C8102E", dict(R="#16121F", Y="#FFB800", G="#00897B", W="#FFFFFF", P="#FF2E93", K="#16121F"))
tile("dhaka-dark.svg", "#16121F", dict(R="#E3122D", Y="#FF7A00", G="#FFFFFF", W="#00A99D", P="#FFB800", K="#E3122D"))
tile("dhaka-pink.svg", "#FF2E93", dict(R="#FFB800", Y="#1B2A8A", G="#FFFFFF", W="#E3122D", P="#FFB800", K="#16121F"))
