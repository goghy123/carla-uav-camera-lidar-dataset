"""Sample CARLA OpenDRIVE reference lines, lane edges and elevation profiles."""
import bisect
import cmath
import math
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

Pose = tuple[float, complex, complex]


def numbers(node: ET.Element, keys: str) -> list[float]:
    return [float(node.attrib[k]) for k in keys.split()]


def plan(road: ET.Element) -> list[Pose]:
    """Sample in plan view. Use chord lengths for normalized cubic stationing."""
    points = []
    for g in road.findall("planView/geometry"):
        s, x, y, h, length = numbers(g, "s x y hdg length")
        if length <= 0:
            continue
        origin, axis = complex(x, y), cmath.exp(1j*h)
        curve = g[0]
        if curve.tag == "line":
            nodes = [(0., origin, axis), (length, origin + length*axis, axis)]
        elif curve.tag == "paramPoly3":
            a, b, c, d = (complex(*numbers(curve, k+"U "+k+"V")) for k in "abcd")
            count = max(32, math.ceil(length/2))
            nodes = []
            distance = 0.
            for i in range(count+1):
                t = i/count * (length if curve.get("pRange") == "arcLength" else 1)
                p = origin + axis*(a+t*(b+t*(c+t*d)))
                tangent = axis*(b+t*(2*c+3*d*t))
                if nodes:
                    distance += abs(p-nodes[-1][1])
                nodes.append((distance, p, tangent/abs(tangent)))
        elif curve.tag in ("spiral", "arc"):
            if curve.tag == "spiral":
                start, end = numbers(curve, "curvStart curvEnd")
            else:
                start = end = float(curve.attrib["curvature"])
            def direction(u: float) -> complex:
                return axis*cmath.exp(1j*u*(start+(end-start)*u/(2*length)))
            count = math.ceil(length/.5)
            step, p = length/count, origin
            nodes = [(0., p, axis)]
            for i in range(1, count+1):
                p += direction((i-.5)*step)*step
                nodes.append((i*step, p, direction(i*step)))
        else:
            raise ValueError(f"未支持的道路几何 {curve.tag}")
        if points:
            points.pop()
        points.extend((s+u*length/nodes[-1][0], p, v) for u, p, v in nodes)
    return points


def pose(points: list[Pose], s: float) -> tuple[complex, complex]:
    i = min(max(1, bisect.bisect_left(points, s, key=lambda p: p[0])), len(points)-1)
    a, p, v = points[i-1]
    b, q, w = points[i]
    t = (s-a)/(b-a)
    direction = v+t*(w-v)
    return p+t*(q-p), direction/abs(direction)


def records(nodes, start="s", origin=0.):
    return [(origin + float(n.attrib[start]), *numbers(n, "a b c d")) for n in nodes]


def value(profile, s):
    i = bisect.bisect_right(profile, s, key=lambda item: item[0]) - 1
    if i < 0:
        return 0.
    start, a, b, c, d = profile[i]
    t = s - start
    return a + t*(b + t*(c + t*d))


def read_road(road, parts):
    points = plan(road)
    length = float(road.attrib["length"])
    if length <= 0:
        return
    sections = road.findall("lanes/laneSection")
    if len(points) < 2 or not sections:
        raise ValueError(f"道路 {road.get('id')} 缺少几何或车道段")
    offsets = records(road.findall("lanes/laneOffset"))
    profile = records(road.findall("elevationProfile/elevation"))
    if not profile or profile[0][0] > 0:
        profile.insert(0, (0., 0., 0., 0., 0.))
    # Classify the full elevation record before splitting it at lane boundaries.
    profiles = []
    for i, (s, a, b, c, d) in enumerate(profile):
        end = profile[i+1][0] if i+1 < len(profile) else length
        levels = [a+t*(b+t*(c+t*d)) for t in ((end-s)*j/4 for j in range(5))]
        kind = ("slope" if max(levels)-min(levels) >= .05 else
                "high" if a >= 3 else "low" if a <= -1 else "flat")
        profiles.append((s, end, a, b, c, d, kind))

    for i, section in enumerate(sections):
        start = float(section.attrib["s"])
        stop = float(sections[i+1].attrib["s"]) if i+1 < len(sections) else length
        lanes = []
        for lane in section.findall("*/lane"):
            idx = int(lane.attrib["id"])
            if not idx:
                continue
            widths = records(lane.findall("width"), "sOffset", start)
            if not widths:
                raise ValueError(f"道路 {road.get('id')} 的车道 {idx} 缺少 width")
            lanes.append((idx, lane.attrib["type"], widths))
        if not lanes:
            continue
        lanes.sort()
        split = sum(idx < 0 for idx, _, _ in lanes)
        curves = [offsets] + [w for _, _, w in lanes]
        breaks = {r[0] for curve in curves for r in curve}
        variable = any(any(r[2:]) for curve in curves for r in curve)
        for s, end, a, b, c, d, kind in profiles:
            lo, hi = max(start, s), min(stop, end)
            if hi <= lo:
                continue
            stations = {lo, hi}
            stations.update(u for u in breaks if lo < u < hi)
            stations.update(u for u, _, _ in points if lo < u < hi)
            if variable or kind == "slope":
                stations.update(lo+j*5 for j in range(1, math.ceil((hi-lo)/5)))
            rows = []
            for u in sorted(stations):
                p, v = pose(points, u)
                widths = [max(0., value(w, u)) for _, _, w in lanes]
                edges = [value(offsets, u)-sum(widths[:split])]
                for w in widths:
                    edges.append(edges[-1]+w)
                t = u-s
                rows.append([round(p.real, 4), round(p.imag, 4), round(cmath.phase(v), 7),
                             round(a+t*(b+t*(c+t*d)), 4), round(100*(b+t*(2*c+3*d*t)), 4),
                             *[round(edge, 4) for edge in edges]])
            parts.append(dict(id=road.attrib["id"], kind=kind,
                              junction=road.get("junction", "-1") != "-1", length=hi-lo,
                              lanes=[k for _, k, _ in lanes], rows=rows))


def generate(path: Path):
    before = path.stat()
    parts = []
    roads = junctions = links = 0
    for _, node in ET.iterparse(path):
        if node.tag == "road":
            read_road(node, parts)
            roads += 1
            node.clear()
        elif node.tag == "junction":
            junctions += 1
            links += len(node.findall("connection/laneLink"))
            node.clear()
    if path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError("文件正在更新，请稍后重新读取")
    if not parts:
        raise ValueError("未找到可显示的 OpenDRIVE 道路")
    return dict(parts=parts, roads=roads, junctions=junctions, links=links,
                read=datetime.now().strftime("%H:%M:%S"),
                modified=datetime.fromtimestamp(before.st_mtime).strftime("%Y-%m-%d %H:%M:%S"))
