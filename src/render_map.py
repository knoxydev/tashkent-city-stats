"""Рисует карту города из .osm.pbf и отмечает точки (по умолчанию — станции метро).

Зависимости:  pip install osmium shapely matplotlib numpy

Примеры:
  python render_map.py tashkent.osm.pbf -o tashkent.png --boundary tashkent-boundary.geojson
  python render_map.py tashkent.osm.pbf -o center.png --bbox 69.22,41.27,69.34,41.35
  python render_map.py tashkent.osm.pbf -o hospitals.png --no-metro --mark amenity=hospital
  python render_map.py tashkent.osm.pbf -o my.png --points my_points.csv      # CSV: lat,lon,label
  python render_map.py tashkent.osm.pbf -o tashkent.svg                       # векторный вывод

--mark принимает KEY=VALUE[,KEY=VALUE...] (все пары должны совпасть, VALUE '*' = любое значение);
флаг можно повторять — каждый слой получит свой цвет.
"""
import argparse, csv, json, math, time
import numpy as np
import osmium
import shapely
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

# ---------------------------------------------------------------- стиль ----
STYLE = {
    "outside":  "#e4e0d6",   # фон за пределами города
    "land":     "#f6f3ec",   # фон города
    "green":    "#cfe3bf",
    "water":    "#a9cde4",
    "waterway": "#86b8db",
    "building": "#dcd5c8",
    "boundary": "#8c7f6a",
    "rail":     "#9a948a",
    "label_halo": "#f6f3ec",
    "text":     "#2b2b2b",
}
# класс дороги: (цвет, толщина в pt для вида на весь город)
ROADS = {
    "major":     ("#e39b4b", 1.1),   # motorway, trunk, primary
    "secondary": ("#a59c8c", 0.65),  # secondary, tertiary
    "minor":     ("#c6bfb1", 0.3),   # residential, unclassified, living_street
    "service":   ("#d3cdc1", 0.18),  # service, pedestrian
    "path":      ("#d8cfc0", 0.12),  # footway, path, cycleway (только при приближении)
}
HW = {}
for k in ("motorway", "trunk", "primary"):
    HW[k] = HW[k + "_link"] = "major"
for k in ("secondary", "tertiary"):
    HW[k] = HW[k + "_link"] = "secondary"
for k in ("residential", "unclassified", "living_street", "road"):
    HW[k] = "minor"
for k in ("service", "pedestrian"):
    HW[k] = "service"
for k in ("footway", "path", "cycleway", "steps", "track", "bridleway"):
    HW[k] = "path"
MARK_COLORS = ["#d6336c", "#1c7ed6", "#2f9e44", "#f08c00", "#7048e8", "#0c8599"]
# заливка районов: соседние районы получают разные цвета
DISTRICT_FILLS = ["#f4a259", "#5b8e7d", "#bc4b51", "#8cb369", "#6c8ead", "#b07bac", "#e9c46a"]
DISTRICT_LINE = "#3b3456"
METRO_COLOR_FALLBACK = "#555555"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pbf")
    p.add_argument("-o", "--out", default="map.png", help=".png / .svg / .pdf")
    p.add_argument("--boundary", help="GeoJSON с границей города (затемняет всё снаружи)")
    p.add_argument("--bbox", help="minlon,minlat,maxlon,maxlat — нарисовать только этот прямоугольник")
    p.add_argument("--lang", default="ru", choices=["ru", "uz", "en"], help="язык подписей")
    p.add_argument("--width", type=float, default=16, help="ширина в дюймах (по умолчанию 16)")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--title", default=None)
    p.add_argument("--no-metro", action="store_true", help="не рисовать метро")
    p.add_argument("--no-buildings", action="store_true")
    p.add_argument("--districts", nargs="?", const="6", metavar="ADMIN_LEVEL",
                   help="подсветить административные районы (по умолчанию admin_level=6). "
                        "С --boundary берутся только районы, лежащие внутри города")
    p.add_argument("--mark", action="append", default=[], help="KEY=VALUE[,KEY=VALUE] — слой точек по тегам")
    p.add_argument("--points", help="CSV со своими точками: lat,lon,label")
    p.add_argument("--max-labels", type=int, default=80, help="не подписывать слой, если в нём больше точек")
    return p.parse_args()


def name_of(tags, lang):
    key = {"ru": "name:ru", "en": "name:en", "uz": "name:uz"}[lang]
    return tags.get(key) or tags.get("name") or ""


def parse_mark(s):
    out = []
    for pair in s.split(","):
        k, _, v = pair.partition("=")
        out.append((k.strip(), v.strip() or "*"))
    return out


def tags_match(tags, cond):
    return all(k in tags and (v == "*" or tags[k] == v) for k, v in cond)


def classify_area(t):
    if "building" in t and t["building"] != "no":
        return "building"
    if (t.get("natural") == "water" or "water" in t or t.get("waterway") == "riverbank"
            or t.get("landuse") in ("reservoir", "basin")):
        return "water"
    if (t.get("leisure") in ("park", "garden", "nature_reserve")
            or t.get("landuse") in ("grass", "forest", "recreation_ground", "meadow",
                                    "orchard", "vineyard", "allotments", "village_green", "cemetery")
            or t.get("natural") in ("wood", "scrub", "grassland")):
        return "green"
    return None


# ------------------------------------------------------------ загрузка ----
def load(args):
    t0 = time.time()
    wkb = osmium.geom.WKBFactory()
    polys = {"building": [], "water": [], "green": []}
    lines = {k: [] for k in ROADS} | {"rail": [], "waterway": []}
    rail_ways = {}                       # id -> LineString (для линий метро)
    subway_main = {}                     # id -> node ids (для достройки разрывов в маршрутах)
    routes, masters = {}, {}             # route=subway / route_master=subway
    marks = [{"cond": parse_mark(m), "label": m, "pts": []} for m in args.mark]
    metro_cond = [("railway", "station"), ("station", "subway")]
    stations = []
    districts = []                       # (геометрия, имя)

    fp = (osmium.FileProcessor(args.pbf)
          .with_locations()
          .with_areas(osmium.filter.KeyFilter("building", "natural", "water", "waterway",
                                               "landuse", "leisure", "boundary")))

    def add_point(tags, geom):
        if not args.no_metro and tags_match(tags, metro_cond):
            stations.append((geom, name_of(tags, args.lang)))
        for m in marks:
            if tags_match(tags, m["cond"]):
                m["pts"].append((geom, name_of(tags, args.lang)))

    for o in fp:
        t = o.tags
        if o.is_area():
            if (args.districts and not o.from_way() and t.get("boundary") == "administrative"
                    and t.get("admin_level") == args.districts):
                try:
                    districts.append((shapely.from_wkb(wkb.create_multipolygon(o)), name_of(dict(t), args.lang)))
                except Exception:
                    pass
                continue
            cls = classify_area(t)
            if cls and not (cls == "building" and args.no_buildings):
                try:
                    polys[cls].append(shapely.from_wkb(wkb.create_multipolygon(o)))
                except Exception:
                    pass
            continue
        if o.is_node():
            if len(t):
                td = dict(t)
                if (not args.no_metro and t.get("railway") == "station") or marks:
                    add_point(td, (o.location.lon, o.location.lat))
            continue
        if o.is_way():
            hw, rw, ww = t.get("highway"), t.get("railway"), t.get("waterway")
            want_point = (not args.no_metro and rw == "station") or marks
            if not (hw in HW or rw in ("rail", "subway", "light_rail")
                    or ww in ("river", "canal", "stream") or want_point):
                continue
            try:
                ls = shapely.from_wkb(wkb.create_linestring(o))
            except Exception:
                continue
            if hw in HW and t.get("area") != "yes":
                lines[HW[hw]].append(np.asarray(ls.coords))
            elif rw == "rail":
                lines["rail"].append(np.asarray(ls.coords))
            elif ww in ("river", "canal", "stream"):
                lines["waterway"].append(np.asarray(ls.coords))
            if rw in ("subway", "light_rail", "rail"):
                rail_ways[o.id] = ls
            if rw == "subway" and "service" not in t:   # основные пути метро (без депо/съездов)
                subway_main[o.id] = [n.ref for n in o.nodes]
            if want_point:
                c = ls.centroid
                add_point(dict(t), (c.x, c.y))
            continue
        if o.is_relation():
            if t.get("route") == "subway":
                routes[o.id] = {"colour": t.get("colour"), "ref": t.get("ref"),
                                "ways": [m.ref for m in o.members if m.type == "w" and m.role == ""]}
            elif t.get("type") == "route_master" and t.get("route_master") == "subway":
                masters[o.id] = {"name": name_of(dict(t), args.lang), "colour": t.get("colour"),
                                 "routes": [m.ref for m in o.members if m.type == "r"]}
    print(f"загружено за {time.time()-t0:.0f} с: "
          + ", ".join(f"{k} {len(v):,}" for k, v in polys.items())
          + f", станций метро {len(stations)}")

    # линии метро: цвет -> геометрии, имя для легенды
    metro, way_col = {}, {}
    for rid, r in routes.items():
        col = r["colour"] or METRO_COLOR_FALLBACK
        metro.setdefault(col, {"geoms": {}, "name": None, "ref": r["ref"]})
        for wid in r["ways"]:
            way_col[wid] = col
    # в OSM маршруты иногда не содержат отдельных перегонов: красим такие пути
    # в цвет соседнего (общий узел) пути той же линии
    node_ways = {}
    for wid, refs in subway_main.items():
        for n in refs:
            node_ways.setdefault(n, []).append(wid)
    queue = [w for w in way_col if w in subway_main]
    while queue:
        w = queue.pop()
        for n in subway_main[w]:
            for nb in node_ways.get(n, ()):
                if nb not in way_col:
                    way_col[nb] = way_col[w]; queue.append(nb)
    for wid, col in way_col.items():
        if wid in rail_ways:
            metro[col]["geoms"][wid] = rail_ways[wid]
    metro["_other"] = {"geoms": {w: rail_ways[w] for w in subway_main if w not in way_col and w in rail_ways},
                       "name": None, "ref": None}
    for m in masters.values():
        col = m["colour"] or next((routes[r]["colour"] for r in m["routes"] if r in routes), None)
        if col in metro:
            metro[col]["name"] = m["name"]
    return polys, lines, metro, stations, marks, districts


def color_districts(geoms):
    """Жадная раскраска: районы с общей границей получают разные цвета."""
    cols = []
    for i, g in enumerate(geoms):
        used = {cols[j] for j in range(i) if g.buffer(1e-6).intersects(geoms[j])}
        cols.append(next(c for c in DISTRICT_FILLS + DISTRICT_FILLS if c not in used)
                    if len(used) < len(DISTRICT_FILLS) else DISTRICT_FILLS[i % len(DISTRICT_FILLS)])
    return cols


def label_point(g):
    """Точка внутри полигона, максимально удалённая от краёв (лучше центроида для вытянутых районов)."""
    from shapely.ops import polylabel
    poly = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
    try:
        return polylabel(poly, tolerance=0.0005)
    except Exception:
        return poly.representative_point()


# ------------------------------------------------------------- рисунок ----
def compound_path(geoms):
    """Все полигоны слоя -> один Path (с дырками), это в разы быстрее отдельных патчей."""
    verts, codes = [], []
    for g in geoms:
        g = shapely.orient_polygons(g)
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            for ring in [poly.exterior, *poly.interiors]:
                c = np.asarray(ring.coords)
                if len(c) < 4:
                    continue
                verts.append(c)
                cd = np.full(len(c), Path.LINETO, dtype=np.uint8)
                cd[0], cd[-1] = Path.MOVETO, Path.CLOSEPOLY
                codes.append(cd)
    if not verts:
        return None
    return Path(np.concatenate(verts), np.concatenate(codes))


def draw_polys(ax, geoms, color, z):
    path = compound_path(geoms)
    if path is not None:
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", zorder=z, antialiased=True))


def main():
    args = parse_args()
    polys, lines, metro, stations, marks, districts = load(args)
    if args.no_metro:
        metro = {}

    boundary = None
    if args.boundary:
        with open(args.boundary, encoding="utf-8") as f:
            boundary = shape(json.load(f)["geometry"])
    if districts and boundary is not None:
        # соседние районы области тоже попадают в выгрузку — оставляем только те, что внутри города
        districts = [(g, n) for g, n in districts if g.intersection(boundary).area / g.area > 0.9]
    if args.districts:
        print(f"районов: {len(districts)}" + (" — " + ", ".join(n for _, n in districts) if districts else
              " (не найдено: проверьте --districts ADMIN_LEVEL)"))

    # область рисования
    if args.bbox:
        minx, miny, maxx, maxy = map(float, args.bbox.split(","))
    elif boundary is not None:
        minx, miny, maxx, maxy = boundary.bounds
    else:
        allc = np.concatenate([c for v in lines.values() for c in v])
        minx, miny = allc.min(0); maxx, maxy = allc.max(0)
    padx, pady = (maxx - minx) * 0.02, (maxy - miny) * 0.02
    minx, maxx, miny, maxy = minx - padx, maxx + padx, miny - pady, maxy + pady
    lat0 = (miny + maxy) / 2
    kx = math.cos(math.radians(lat0))
    span_km = (maxx - minx) * 111.32 * kx
    zoom = min(max((34 / span_km) ** 0.75, 1.0), 8.0)      # толщины растут при приближении
    fs = 5.5 * min(zoom, 2.2) ** 0.6 * args.width / 16

    h = args.width * (maxy - miny) / ((maxx - minx) * kx)
    fig = plt.figure(figsize=(args.width, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
    ax.set_aspect(1 / kx)
    ax.axis("off")
    fig.patch.set_facecolor(STYLE["outside"] if boundary is not None else STYLE["land"])

    if boundary is not None:
        draw_polys(ax, [boundary], STYLE["land"], 0)
    draw_polys(ax, polys["green"], STYLE["green"], 1)
    draw_polys(ax, polys["water"], STYLE["water"], 2)
    ax.add_collection(LineCollection(lines["waterway"], colors=STYLE["waterway"],
                                     linewidths=0.5 * zoom, zorder=2))
    if not args.no_buildings:
        draw_polys(ax, polys["building"], STYLE["building"], 3)

    for cls in ("path", "service", "minor", "secondary", "major"):
        if cls == "path" and span_km > 12:
            continue
        col, w = ROADS[cls]
        ax.add_collection(LineCollection(lines[cls], colors=col, linewidths=w * zoom,
                                         capstyle="round", zorder=4 + list(ROADS).index(cls) * 0.01))
    ax.add_collection(LineCollection(lines["rail"], colors=STYLE["rail"],
                                     linewidths=0.45 * zoom, linestyles=(0, (4, 2)), zorder=4.1))
    if boundary is not None:
        for poly in getattr(boundary, "geoms", [boundary]):
            x, y = poly.exterior.xy
            ax.plot(x, y, color=STYLE["boundary"], lw=0.9, ls=(0, (6, 3)), zorder=5)

    # районы: полупрозрачная заливка поверх зданий + контур с белой подложкой
    if districts:
        cols = color_districts([g for g, _ in districts])
        for (g, _), col in zip(districts, cols):
            path = compound_path([g])
            if path is not None:
                ax.add_patch(PathPatch(path, facecolor=col, alpha=0.22, edgecolor="none", zorder=3.5))
        rings = [np.asarray(r.coords) for g, _ in districts for p in getattr(g, "geoms", [g])
                 for r in [p.exterior, *p.interiors]]
        lw = 1.5 * min(zoom, 2.5)
        ax.add_collection(LineCollection(rings, colors="white", linewidths=lw * 2.6, alpha=0.85,
                                         capstyle="round", joinstyle="round", zorder=5.4))
        ax.add_collection(LineCollection(rings, colors=DISTRICT_LINE, linewidths=lw,
                                         capstyle="round", joinstyle="round", zorder=5.5))

    halo = [pe.withStroke(linewidth=2.2, foreground=STYLE["label_halo"])]
    legend = []
    renderer = fig.canvas.get_renderer()
    placed = []
    OFFSETS = [(4, 2, "left", "bottom"), (-4, 2, "right", "bottom"), (4, -2, "left", "top"),
               (-4, -2, "right", "top"), (0, 6, "center", "bottom"), (0, -6, "center", "top")]

    def label(x, y, text, size, color):
        """Ставит подпись в первую позицию вокруг точки, где она ни с чем не пересекается."""
        first = None
        for dx, dy, ha, va in OFFSETS:
            a = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=size, color=color, path_effects=halo, zorder=8)
            bb = a.get_window_extent(renderer).expanded(1.05, 1.1)
            if not any(bb.overlaps(p) for p in placed):
                if first is not None:
                    first[0].remove()
                placed.append(bb); return
            if first is None:
                first = (a, bb)
            else:
                a.remove()
        placed.append(first[1])          # места нет — оставляем позицию по умолчанию

    # подписи районов ставим первыми, чтобы подписи станций их обходили
    for g, name in districts:
        pt = label_point(g)
        if not (minx <= pt.x <= maxx and miny <= pt.y <= maxy) or not name:
            continue
        text = name.replace(" район", "\nрайон").replace(" Tumani", "\ntumani").replace(" tumani", "\ntumani") \
                   .replace(" District", "\nDistrict").replace(" district", "\ndistrict")
        a = ax.text(pt.x, pt.y, text, ha="center", va="center", fontsize=fs * 1.9, weight="bold",
                    color=DISTRICT_LINE, linespacing=1.0, path_effects=[pe.withStroke(linewidth=3, foreground="white")],
                    zorder=8.5)
        placed.append(a.get_window_extent(renderer).expanded(1.05, 1.1))

    # метро: линии + станции, станция красится в цвет ближайшей линии
    other = metro.pop("_other", None)
    if other and other["geoms"]:          # пути метро без маршрута (стройка, ответвления)
        ax.add_collection(LineCollection([np.asarray(g.coords) for g in other["geoms"].values()],
                                         colors="#9a9a9a", linewidths=1.2 * min(zoom, 2.5), zorder=5.9))
    if metro:
        tree_geoms, tree_cols = [], []
        for col, m in sorted(metro.items(), key=lambda kv: str(kv[1]["ref"])):
            segs = [np.asarray(g.coords) for g in m["geoms"].values()]
            ax.add_collection(LineCollection(segs, colors=col, linewidths=2.2 * min(zoom, 2.5),
                                             capstyle="round", zorder=6))
            tree_geoms += list(m["geoms"].values()); tree_cols += [col] * len(m["geoms"])
            name = m["name"] or "линия"
            legend.append(Line2D([], [], color=col, lw=3,
                                 label=f"{m['ref']} · {name}" if m["ref"] else name))
        tree = STRtree(tree_geoms) if tree_geoms else None
        seen = []
        # дубли в данных ("Новза" и "Новза (Хамза)" в 100 м друг от друга) — оставляем короткое имя
        for (x, y), name in sorted(stations, key=lambda s: len(s[1])):
            if not (minx <= x <= maxx and miny <= y <= maxy):
                continue
            if any(abs(x - sx) < 0.004 and abs(y - sy) < 0.003 and (name.startswith(sn) or sn.startswith(name))
                   for sx, sy, sn in seen):
                continue
            seen.append((x, y, name))
            col = METRO_COLOR_FALLBACK
            if tree is not None:
                i = tree.nearest(Point(x, y))
                if tree_geoms[i].distance(Point(x, y)) < 0.004:   # ~300–400 м
                    col = tree_cols[i]
            ax.scatter([x], [y], s=(14 * min(zoom, 3)), c="white", edgecolors=col,
                       linewidths=1.2 * min(zoom, 2), zorder=7)
            if name:
                label(x, y, name, fs, STYLE["text"])

    # произвольные слои по тегам + свои точки из CSV
    layers = [(m["label"], m["pts"]) for m in marks]
    if args.points:
        with open(args.points, encoding="utf-8") as f:
            pts = [((float(r["lon"]), float(r["lat"])), r.get("label", "")) for r in csv.DictReader(f)]
        layers.append((args.points, pts))
    for i, (label, pts) in enumerate(layers):
        col = MARK_COLORS[i % len(MARK_COLORS)]
        pts = [p for p in pts if minx <= p[0][0] <= maxx and miny <= p[0][1] <= maxy]
        if not pts:
            print(f"слой {label}: нет точек в области"); continue
        xy = np.array([p[0] for p in pts])
        ax.scatter(xy[:, 0], xy[:, 1], s=10 * min(zoom, 3), c=col, edgecolors="white",
                   linewidths=0.6, zorder=7)
        if len(pts) <= args.max_labels:
            for (x, y), name in pts:
                if name:
                    label(x, y, name, fs * 0.9, col)
        legend.append(Line2D([], [], marker="o", ls="", color=col, label=f"{label} ({len(pts)})"))
        print(f"слой {label}: {len(pts)} точек")

    if legend:
        ax.legend(handles=legend, loc="lower right", fontsize=fs * 1.4, frameon=True,
                  facecolor="white", edgecolor="#cccccc", framealpha=0.9)
    if args.title:
        ax.text(0.015, 0.985, args.title, transform=ax.transAxes, ha="left", va="top",
                fontsize=fs * 4, weight="bold", color=STYLE["text"], path_effects=halo, zorder=9)
    ax.text(0.995, 0.003, "© OpenStreetMap contributors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=fs * 0.9, color="#777777", zorder=9)

    t0 = time.time()
    fig.savefig(args.out, dpi=args.dpi, facecolor=fig.get_facecolor())
    print(f"сохранено {args.out} за {time.time()-t0:.0f} с")


if __name__ == "__main__":
    main()
