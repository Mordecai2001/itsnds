"""Figure 1: a metapopulation on a real map.

Five neighbouring counties of eastern Iowa (the Cedar Rapids and Iowa City commuting
cluster) are the patches. They are drawn as their real shapes, the roads are the real
county-to-county commuting flows from the FRED mobility file the real-network
experiment uses, and the houses and people in each county are coloured by its
susceptible, infected and recovered shares after running the metapopulation SIR model of
Section 3 on those populations and flows. Counties are shaded by their infected share. A
locator inset places the cluster within Iowa.

The model treats flux as people moving between patches, so it would drain a county
whose commuters mostly leave it (Benton sends 5,217 workers to Linn and receives 921).
The SIR run therefore uses the symmetric part of the flow matrix, which keeps every
county's population fixed, scaled by FLOW_SCALE (see below). The arrows show the
directed flows as recorded.

    python metapop_map.py                 # writes metapop.pdf next to this file
    python metapop_map.py OUT.pdf

Inputs: data/ia_counties.json (Iowa county shapes from the US Census Bureau cartographic
boundary file, with 2019 population estimates) and data/ia_fred_mobility.csv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D
from scipy.integrate import solve_ivp
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402

fs.use()

DATA = HERE.parent / "data"
PATCHES = ["Linn", "Johnson", "Benton", "Jones", "Cedar"]   # v1 .. v5
SEED_COUNTY = "Johnson"
BETA, GAMMA = 0.30, 0.10          # as in the synthetic experiment
T_SHOW = 50.0                     # day at which the pies are drawn
# The model moves people between patches, but commuters spend only part of each day
# away and return home. Treating every recorded commuter as a mover couples these
# counties so tightly that their epidemics coincide and the pies are identical. The
# SIR run scales the flux to an effective 2% mixing rate, which keeps the counties at
# visibly different stages of one outbreak.
FLOW_SCALE = 0.02
MIN_FLOW = 1000                   # directed flows below this (commuters a day) are not drawn
LAT0 = 42.0                       # for the equirectangular projection


def project(lon, lat):
    return np.asarray(lon) * np.cos(np.radians(LAT0)), np.asarray(lat)


def polygons(geom):
    """Exterior rings of a GeoJSON Polygon or MultiPolygon, projected."""
    rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
    out = []
    for r in rings:
        a = np.array(r)
        x, y = project(a[:, 0], a[:, 1])
        out.append(np.column_stack([x, y]))
    return out


def run_sir(F, N, seed_idx):
    """Metapopulation SIR of Eqs. (1)-(3), on fractions of each county's population."""
    K = len(N)
    out_rate = F.sum(axis=1) / N

    def rhs(_, y):
        S, I, R = y[:K], y[K:2 * K], y[2 * K:]
        inf = BETA * S * I / N
        mov = lambda X: F.T @ (X / N) - out_rate * X
        return np.concatenate([-inf + mov(S), inf - GAMMA * I + mov(I), GAMMA * I + mov(R)])

    I0 = np.zeros(K); I0[seed_idx] = 50.0
    y0 = np.concatenate([N - I0, I0, np.zeros(K)])
    sol = solve_ivp(rhs, (0, T_SHOW), y0, rtol=1e-8, atol=1e-6)
    y = sol.y[:, -1]
    return y[:K] / N, y[K:2 * K] / N, y[2 * K:] / N


# A restrained map: the only strong colours in the figure are the three SIR colours on
# the houses. The five patches share one warm paper tone, the surrounding counties a
# lighter grey, and every county has a visible border.
PATCH_FILL, CONTEXT_FILL = "#ECE7DC", "#F6F6F4"
# The five patches are shaded by their infected share, in one warm hue from the paper
# tone to a muted coral. The darkest shade stays lighter than the vermillion of an
# infected house, so infected houses remain visible on the hottest county.
SHADE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "infected_share", ["#F4EFE6", "#F2C9B4", "#E79A7C"])
SHADE_MAX = 0.30
PATCH_EDGE, CONTEXT_EDGE = "#4A4A4A", "#A8A8A8"
INK = "#3A3A3A"          # roads' casing, vehicles, labels
HOUSE = 0.040            # house width in map units


def largest_remainder(shares, n):
    """Split n items in proportion to shares, rounding so the counts sum to n."""
    raw = np.array(shares, dtype=float) / np.sum(shares) * n
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: n - base.sum()]:
        base[i] += 1
    return base.tolist()


def house_outline(x, y, s):
    """One house silhouette: a square body under a pitched roof with small eaves."""
    return [(x - 0.42 * s, y - 0.5 * s), (x + 0.42 * s, y - 0.5 * s), (x + 0.42 * s, y + 0.08 * s),
            (x + 0.55 * s, y + 0.08 * s), (x, y + 0.55 * s), (x - 0.55 * s, y + 0.08 * s),
            (x - 0.42 * s, y + 0.08 * s)]


def draw_house(ax, x, y, colour, s=HOUSE):
    """A filled house in one SIR colour, with a white door so it reads as a house."""
    ax.add_patch(Polygon(house_outline(x, y, s), closed=True, facecolor=colour,
                         edgecolor="white", linewidth=0.6, joinstyle="miter", zorder=6))
    ax.add_patch(Rectangle((x - 0.09 * s, y - 0.5 * s), 0.18 * s, 0.30 * s, facecolor="white",
                           edgecolor="none", zorder=6.1))


PERSON = 0.046           # person icon height in map units


def draw_person(ax, x, y, colour, h=PERSON, alpha=0.55):
    """A person icon: round head over a half-disc of shoulders, in one SIR colour.
    Semi-transparent, so the people sit behind the houses and roads visually."""
    ax.add_patch(Wedge((x, y - 0.42 * h), 0.36 * h, 0, 180, facecolor=colour,
                       edgecolor="none", alpha=alpha, zorder=5))
    ax.add_patch(Circle((x, y + 0.18 * h), 0.2 * h, facecolor=colour, edgecolor="none",
                        alpha=alpha, zorder=5))


def place_people(poly, n, avoid, rng, gap=0.075, tries=4000):
    """Spread n points over open ground in a county, clear of the shapes in `avoid`."""
    from shapely.geometry import Point
    inner = poly.buffer(-0.03)
    (bx0, by0, bx1, by1) = inner.bounds
    pts = []
    for _ in range(tries):
        if len(pts) == n:
            break
        p = Point(rng.uniform(bx0, bx1), rng.uniform(by0, by1))
        if not inner.contains(p):
            continue
        if any(g.distance(p) < 0.022 for g in avoid):
            continue
        if any(p.distance(q) < gap for q in pts):
            continue
        pts.append(p)
    return [(p.x, p.y) for p in pts]


def draw_town(ax, centre, colours):
    """Houses in staggered rows of three, centred on the town centre, like a village."""
    n = len(colours)
    rows = int(np.ceil(n / 3))
    dx, dy = 1.18 * HOUSE, 1.02 * HOUSE
    k = 0
    for r in range(rows):
        in_row = min(3, n - k)
        y = centre[1] + (rows - 1) / 2 * dy - r * dy
        shift = 0.25 * dx if r % 2 else -0.25 * dx
        for j in range(in_row):
            x = centre[0] + (j - (in_row - 1) / 2) * dx + shift
            draw_house(ax, x, y, colours[k])
            k += 1


def draw_vehicle(ax, pos, direction, kind):
    """A side-view car or bus at pos, nose pointing along direction, wheels down."""
    L = 0.072 if kind == "bus" else 0.052

    def box(x0, y0, w, h, c):
        """A rectangle with chamfered corners, as a plain polygon (rounded-box patches
        do not survive a rotated transform)."""
        k = 0.18 * min(w, h)
        return [(x0 + k, y0), (x0 + w - k, y0), (x0 + w, y0 + k), (x0 + w, y0 + h - k),
                (x0 + w - k, y0 + h), (x0 + k, y0 + h), (x0, y0 + h - k), (x0, y0 + k)]

    # A yellow bus and light cars with blue windows (the user liked these colours).
    if kind == "bus":
        parts = [Polygon(box(-L / 2, 0.06 * L, L, 0.42 * L, None), closed=True,
                         facecolor="#F2B701", edgecolor="#5A4A00", linewidth=0.4)]
        for i in range(4):
            parts.append(Rectangle((-0.40 * L + i * 0.2 * L, 0.27 * L), 0.14 * L, 0.13 * L,
                                   facecolor="#DDEEFF", edgecolor="none"))
        wheels = (-0.3 * L, 0.3 * L)
    else:
        parts = [Polygon(box(-L / 2, 0.08 * L, L, 0.24 * L, None), closed=True,
                         facecolor="#E8EDF2", edgecolor="#2B2B2B", linewidth=0.45),
                 Polygon([(-0.32 * L, 0.32 * L), (0.12 * L, 0.32 * L), (0.0, 0.52 * L), (-0.22 * L, 0.52 * L)],
                         closed=True, facecolor="#E8EDF2", edgecolor="#2B2B2B", linewidth=0.45),
                 Polygon([(-0.26 * L, 0.34 * L), (0.07 * L, 0.34 * L), (-0.02 * L, 0.47 * L), (-0.18 * L, 0.47 * L)],
                         closed=True, facecolor="#9FC3E0", edgecolor="none")]
        wheels = (-0.27 * L, 0.27 * L)
    for wx in wheels:
        parts.append(Circle((wx, 0.08 * L), 0.1 * L, facecolor="#2B2B2B", edgecolor="none"))
    # Icons stay upright, as on a road map, and face the way they travel.
    t = Affine2D()
    if direction[0] < -1e-9 or (abs(direction[0]) <= 1e-9 and direction[1] < 0):
        t = t.scale(-1, 1)
    t = t.translate(pos[0], pos[1] - 0.012) + ax.transData
    for prt in parts:
        prt.set_transform(t)
        prt.set_zorder(7)
        ax.add_patch(prt)


def draw(path):
    geo = json.loads((DATA / "ia_counties.json").read_text())
    feats = {f["properties"]["name"]: f for f in geo["features"]}
    mob = pd.read_csv(DATA / "ia_fred_mobility.csv", index_col=0)
    flows = mob.loc[PATCHES, PATCHES].to_numpy(dtype=float)   # row: home, column: work
    np.fill_diagonal(flows, 0.0)
    N = np.array([feats[c]["properties"]["population_2019"] for c in PATCHES], dtype=float)
    F_sym = 0.5 * (flows + flows.T) * FLOW_SCALE
    S, I, R = run_sir(F_sym, N, PATCHES.index(SEED_COUNTY))
    for c, s, i, r in zip(PATCHES, S, I, R):
        print(f"  {c:<8} N={int(N[PATCHES.index(c)]):>7}  S={s:.2f} I={i:.2f} R={r:.2f}")

    centre = {}
    for c in PATCHES:
        g = shape(feats[c]["geometry"])
        p = g.representative_point()
        x, y = project(p.x, p.y)
        centre[c] = np.array([float(x), float(y)])

    # Heights in inches, bottom to top: the colour bar strip, the legend row, the map.
    BOT, LEG_H, MAP_H = 0.223, 0.19, 2.397
    MAP0 = BOT + LEG_H
    H = MAP0 + MAP_H
    fy = lambda inch: inch / H
    fig = plt.figure(figsize=(fs.COL, H))
    ax = fig.add_axes([0.0, fy(MAP0), 1.0, fy(MAP_H)])
    ax.set_aspect("equal"); ax.axis("off")
    shade_norm = matplotlib.colors.Normalize(vmin=0.0, vmax=SHADE_MAX)

    # View: the five counties plus a margin of their neighbours.
    pts = np.vstack([np.vstack(polygons(feats[c]["geometry"])) for c in PATCHES])
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    mx, my = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    ax.set_xlim(x0 - mx, x1 + mx); ax.set_ylim(y0 - my, y1 + my)
    for name, f in feats.items():
        inside = name in PATCHES
        fill = SHADE(shade_norm(I[PATCHES.index(name)])) if inside else CONTEXT_FILL
        for ring in polygons(f["geometry"]):
            ax.add_patch(Polygon(ring, closed=True,
                                 facecolor=fill,
                                 edgecolor=PATCH_EDGE if inside else CONTEXT_EDGE,
                                 linewidth=1.1 if inside else 0.6, joinstyle="round",
                                 zorder=2 if inside else 1))

    # ── roads ────────────────────────────────────────────────────────────────
    # One two-way road per pair of counties with heavy commuting, between town centres,
    # width growing with the total flow. Each road carries vehicles in both directions.
    pairs = []
    for a in range(len(PATCHES)):
        for b in range(a + 1, len(PATCHES)):
            if max(flows[a, b], flows[b, a]) >= MIN_FLOW:
                pairs.append((a, b, flows[a, b] + flows[b, a]))
    tmax = max(t for _, _, t in pairs)
    for a, b, tot in pairs:
        p, q = centre[PATCHES[a]], centre[PATCHES[b]]
        w = 2.4 + 3.6 * np.sqrt(tot / tmax)
        ax.plot(*zip(p, q), color="#8C8C8C", lw=w + 1.2, solid_capstyle="round", zorder=3)
        ax.plot(*zip(p, q), color="#D2D2D2", lw=w, solid_capstyle="round", zorder=3.1)
        ax.plot(*zip(p, q), color="white", lw=0.6, ls=(0, (3, 2.5)), zorder=3.2)
        d = (q - p) / np.linalg.norm(q - p)
        right = np.array([d[1], -d[0]])          # right-hand side of travel p -> q
        # Few vehicles: a bus and a car on the busiest road, one car on each other road
        # pointing in its heavier direction.
        if tot >= 0.5 * tmax:
            draw_vehicle(ax, p + (q - p) * 0.40 + right * 0.02, d, "bus")
            draw_vehicle(ax, p + (q - p) * 0.62 - right * 0.02, -d, "car")
        else:
            fwd = flows[a, b] >= flows[b, a]
            draw_vehicle(ax, p + (q - p) * 0.5 + right * (0.02 if fwd else -0.02),
                         d if fwd else -d, "car")

    # Notation on the busiest road: f_12 runs Linn to Johnson, f_21 back.
    a, b = PATCHES.index("Linn"), PATCHES.index("Johnson")
    p, q = centre["Linn"], centre["Johnson"]
    d = (q - p) / np.linalg.norm(q - p); right = np.array([d[1], -d[0]])
    mid = p + (q - p) * 0.5
    for sgn, (s, e), lab in ((+1, (a, b), rf"$f_{{{a+1}{b+1}}}$"), (-1, (b, a), rf"$f_{{{b+1}{a+1}}}$")):
        base = mid + right * sgn * 0.075
        dirn = d * sgn
        ax.add_patch(FancyArrowPatch(base - dirn * 0.05, base + dirn * 0.05, arrowstyle="-|>",
                                     mutation_scale=7, lw=1.1, color=INK, zorder=6,
                                     shrinkA=0, shrinkB=0))
        ax.text(*(base + right * sgn * 0.045), lab, fontsize=8, color=INK,
                ha="center", va="center", zorder=6)

    # ── towns ────────────────────────────────────────────────────────────────
    # Each county's town is a cluster of houses, more of them where more people live.
    # Every house takes the colour of one SIR state, in proportion to the county's
    # susceptible, infected and recovered shares.
    from shapely.geometry import LineString, box as sbox
    from shapely.geometry import Polygon as SPolygon

    rng = np.random.default_rng(3)
    blocked = [LineString([centre[PATCHES[a]], centre[PATCHES[b]]]).buffer(0.02) for a, b, _ in pairs]
    # The f12 / f21 arrows and labels beside the Linn-Johnson road.
    for sgn in (+1, -1):
        bx, by = mid + right * sgn * 0.095
        blocked.append(sbox(bx - 0.045, by - 0.06, bx + 0.045, by + 0.06))
    dy = 1.02 * HOUSE
    for k, c in enumerate(PATCHES):
        n = int(round(3 + 6 * np.sqrt(N[k] / N.max())))
        counts = largest_remainder([S[k], I[k], R[k]], n)
        colours = [fs.S_COLOR] * counts[0] + [fs.I_COLOR] * counts[1] + [fs.R_COLOR] * counts[2]
        rng.shuffle(colours)
        draw_town(ax, centre[c], colours)
        rows = int(np.ceil(n / 3))
        half_h = (rows - 1) / 2 * dy
        cx, cy = centre[c]
        blocked.append(sbox(cx - 0.09, cy - half_h - 0.025, cx + 0.09, cy + half_h + 0.03))
        # Label just clear of the roofs (Linn, whose road to Johnson runs south) or of
        # the doors (the others).
        above = c == "Linn"
        ly = cy + half_h + 0.55 * HOUSE + 0.012 if above else cy - half_h - 0.5 * HOUSE - 0.025
        ax.text(cx, ly, rf"{c} ($v_{k+1}$)", fontsize=7.2, ha="center",
                va="bottom" if above else "top", color=INK, zorder=8)
        blocked.append(sbox(cx - 0.12, ly - (0 if above else 0.045), cx + 0.12, ly + (0.045 if above else 0)))

    # ── people ───────────────────────────────────────────────────────────────
    # People stand in the open ground of each county, more where more people live, each
    # in one SIR state in proportion to the county's shares. They keep clear of roads,
    # towns, labels and the inset.
    ax.apply_aspect()
    to_data = lambda u, v: ax.transData.inverted().transform(fig.transFigure.transform((u, v)))
    (dx0, dy0), (dx1, dy1) = to_data(0.0, fy(MAP0)), to_data(0.33, fy(MAP0 + 0.746))
    blocked.append(sbox(dx0, dy0, dx1, dy1))
    for k, c in enumerate(PATCHES):
        ring = max(polygons(feats[c]["geometry"]), key=len)
        n = int(round(3 + 2 * np.sqrt(N[k] / N.max())))
        counts = largest_remainder([S[k], I[k], R[k]], n)
        colours = [fs.S_COLOR] * counts[0] + [fs.I_COLOR] * counts[1] + [fs.R_COLOR] * counts[2]
        rng.shuffle(colours)
        spots = place_people(SPolygon(ring), n, blocked, rng, gap=0.065, tries=20000)
        if len(spots) < n:
            print(f"  note: {c} has room for {len(spots)} of {n} people")
        for (px, py), col in zip(spots, colours):
            draw_person(ax, px, py, col)

    # Colour bar for the county shading, under the map.
    cax = fig.add_axes([0.32, fy(0.092), 0.36, fy(0.058)])     # centred: 0.32 + 0.36 / 2 = 0.5
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=shade_norm, cmap=SHADE), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([0.0, 0.1, 0.2, 0.3])
    cb.set_ticklabels(["0%", "10%", "20%", "30%"])
    cb.ax.tick_params(length=2.0, width=0.6, pad=1.2, labelsize=6.8)
    cb.outline.set_linewidth(0.6); cb.outline.set_edgecolor("#8C8C8C")
    fig.text(0.305, fy(0.121), "infected share", ha="right", va="center", fontsize=7.0, color=INK)

    # Locator inset in the empty lower-left corner: where the cluster sits in Iowa. It is
    # pinned to the map's lower-left corner, inside the map's left edge (so the cropped
    # figure stays symmetric about the centred colour bar) and clear of Johnson County.
    # Iowa is shaded, so it reads against the map.
    mpos = ax.get_position()
    pad = 0.015 / fs.COL
    ins = fig.add_axes([mpos.x0 + pad, fy(MAP0 + 0.015), 0.31, fy(0.707)])
    ins.set_anchor("SW")
    ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
    ins.set_facecolor("white")
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color("#7A7A7A"); sp.set_linewidth(0.8)
    for name, f in feats.items():
        for ring in polygons(f["geometry"]):
            ins.add_patch(Polygon(ring, closed=True,
                                  facecolor=INK if name in PATCHES else "#CFC7B8",
                                  edgecolor="white", linewidth=0.3))
    allp = np.vstack([np.vstack(polygons(f["geometry"])) for f in feats.values()])
    (ax0, ay0), (ax1, ay1) = allp.min(axis=0), allp.max(axis=0)
    ins.set_xlim(ax0 - 0.15, ax1 + 0.15); ins.set_ylim(ay0 - 0.15, ay1 + 0.78)
    ins.text(ax0 + 0.12, ay1 + 0.2, "Iowa", fontsize=7.0, ha="left", va="bottom", color=INK)

    # Legend: one row under the map, above the colour bar. The state keys are the house silhouette the map
    # uses, and the commuting key is a short stretch of the same road.
    from matplotlib.legend_handler import HandlerBase, HandlerPatch

    def house_key(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
        s = 1.25 * height
        return Polygon(house_outline(width / 2 - xdescent, height / 2 - ydescent, s), closed=True)

    class RoadKey(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                           fontsize, trans):
            y = height / 2 - ydescent
            xs = [-xdescent + 1.5, width - xdescent - 1.5]
            return [Line2D(xs, [y, y], color=c, lw=lw, ls=ls, solid_capstyle="round",
                           transform=trans)
                    for c, lw, ls in (("#8C8C8C", 4.6, "-"), ("#D2D2D2", 3.4, "-"),
                                      ("white", 0.5, (0, (2.2, 1.8))))]

    handles = [Patch(facecolor=fs.S_COLOR, edgecolor="white", label="susceptible"),
               Patch(facecolor=fs.I_COLOR, edgecolor="white", label="infected"),
               Patch(facecolor=fs.R_COLOR, edgecolor="white", label="recovered"),
               Line2D([0], [0], label=r"commuting $f_{ij}$")]
    leg = fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, fy(BOT + 0.5 * LEG_H)), ncol=4,
                     frameon=False, handlelength=1.0, handleheight=0.8, handletextpad=0.4,
                     columnspacing=0.8, borderpad=0.15, borderaxespad=0.0, fontsize=6.9,
                     handler_map={Patch: HandlerPatch(patch_func=house_key), Line2D: RoadKey()})
    for t in leg.get_texts():
        t.set_color(INK)
    fs.save(fig, path)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "metapop.pdf")
    draw(out)
