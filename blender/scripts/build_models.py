"""Procedural Blender model builder for the 3D grid placement game.

Run:  python3 build_models.py <out_dir>
Produces <out_dir>/blend/*.blend and <out_dir>/glb/*.glb

Conventions
- 1 grid cell = 1 Blender unit.
- A footprint W x D occupies Blender x in [0, W], y in [-D, 0]  (=> three.js x in [0,W], z in [0,D]).
- Each size variant is an Empty named "<kind>_<W>x<D>" whose children are meshes.
  Every child has a custom property "cells" = "i,j;i,j" listing the footprint cells
  it stands on. The game hides a child when any of its cells is taken by an older object.
- Lake is a tile kit (quarter-cell pieces) that the game auto-tiles around obstacles.
"""
import bpy, bmesh, math, random, sys, os
from mathutils import Vector, noise, Matrix

OUT = sys.argv[-1] if len(sys.argv) > 1 and not sys.argv[-1].endswith('.py') else '/tmp/out'
os.makedirs(os.path.join(OUT, 'blend'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'glb'), exist_ok=True)

SIZES = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4)]


# ---------------------------------------------------------------- helpers
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def srgb(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return Vector(lin)


def jitter(col, rnd, amt=0.08):
    f = 1 + (rnd.random() - 0.5) * 2 * amt
    return Vector((col[0] * f, col[1] * f, col[2] * f))


_mats = {}


def mat(name, rough=0.9):
    if name in _mats and _mats[name].name in bpy.data.materials:
        return _mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    vc = nt.nodes.new('ShaderNodeVertexColor')
    vc.layer_name = 'Col'
    nt.links.new(vc.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = rough
    if name == 'Water':
        bsdf.inputs['Alpha'].default_value = 0.82
        bsdf.inputs['Roughness'].default_value = 0.15
    _mats[name] = m
    return m


class Builder:
    """Accumulates geometry into one bmesh with per-corner colors."""

    def __init__(self):
        self.bm = bmesh.new()
        self.col = self.bm.loops.layers.float_color.new('Col')

    def add(self, other_bm, matrix=None, color_fn=None):
        """Append other_bm (consumed). color_fn(face)->Vector rgb."""
        if matrix is not None:
            bmesh.ops.transform(other_bm, matrix=matrix, verts=other_bm.verts)
        other_bm.normal_update()
        vmap = {}
        for v in other_bm.verts:
            vmap[v] = self.bm.verts.new(v.co)
        for f in other_bm.faces:
            try:
                nf = self.bm.faces.new([vmap[v] for v in f.verts])
            except ValueError:
                continue
            c = color_fn(f) if color_fn else Vector((0.5, 0.5, 0.5))
            for lp in nf.loops:
                lp[self.col] = (c[0], c[1], c[2], 1.0)
        other_bm.free()

    def to_object(self, name, material='Matte', collection=None, smooth=False):
        me = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(me)
        self.bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        me.materials.append(mat(material))
        ob = bpy.data.objects.new(name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob


def empty(name, loc=(0, 0, 0), collection=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = 'PLAIN_AXES'
    e.location = loc
    (collection or bpy.context.scene.collection).objects.link(e)
    return e


def new_coll(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def cells_for_circle(x, y, r, W, D):
    """footprint coords (x right, y = depth >= 0). Return sorted cell list hit by circle."""
    out = []
    for i in range(W):
        for j in range(D):
            cx = min(max(x, i), i + 1)
            cy = min(max(y, j), j + 1)
            if (cx - x) ** 2 + (cy - y) ** 2 < (r * r):
                out.append((i, j))
    if not out:
        out.append((min(W - 1, int(x)), min(D - 1, int(y))))
    return tuple(sorted(out))


def scatter(W, D, tiers, rnd, margin=0.08, spacing=0.9):
    """Dart throwing. tiers = [(radius, count), ...] big first.
    returns list of (x, y, r) in footprint coords."""
    placed = []
    for (r, n) in tiers:
        for _ in range(n):
            for _try in range(400):
                rr = r * (0.8 + rnd.random() * 0.4)
                m = min(rr * 0.75 + margin, min(W, D) / 2 - 0.01)
                x = m + rnd.random() * (W - 2 * m)
                y = m + rnd.random() * (D - 2 * m)
                if all((x - px) ** 2 + (y - py) ** 2 >= ((rr + pr) * spacing) ** 2 for px, py, pr in placed):
                    placed.append((x, y, rr))
                    break
    return placed


def group_by_cells(items, W, D, big_threshold):
    """items: list of (x,y,r,payload). Big items keep their own multi-cell set,
    small items are bucketed into the single cell holding their centre."""
    groups = {}
    for it in items:
        x, y, r = it[0], it[1], it[2]
        if r >= big_threshold:
            key = cells_for_circle(x, y, r * 0.75, W, D)
        else:
            key = ((min(W - 1, int(x)), min(D - 1, int(y))),)
        groups.setdefault(key, []).append(it)
    return groups


def cells_str(cells):
    return ';'.join(f'{i},{j}' for i, j in cells)


def export(name, objs):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'blend', name + '.blend'))
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(OUT, 'glb', name + '.glb'),
        export_format='GLB', use_selection=True, export_extras=True,
        export_apply=True, export_yup=True, export_vertex_color='MATERIAL',
        export_normals=True, export_texcoords=True, export_cameras=False,
        export_lights=False)


def lay_out_variants(roots):
    x = 0
    for r in roots:
        r.location.x = x
        x += r['w'] + 1.5


def collect_tree(roots):
    out = []
    for r in roots:
        out.append(r)
        out.extend(r.children_recursive)
    return out


# ---------------------------------------------------------------- rocks
ROCK_COLS = {
    'boulder': ['#8b8a84', '#9a958c', '#7d7c78', '#a29d93'],
    'crag': ['#7f7b77', '#8c8782', '#96918a', '#726e6b'],
    'stones': ['#b3ab9c', '#a59e91', '#c2b9a8', '#9c968c'],
}
MOSS = srgb('#6f8f3e')


def rock_bm(rnd, kind, r):
    bm = bmesh.new()
    sub = {'boulder': 2, 'crag': 1, 'stones': 1}[kind]
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    off = Vector((rnd.random() * 50, rnd.random() * 50, rnd.random() * 50))
    amp = {'boulder': 0.22, 'crag': 0.35, 'stones': 0.15}[kind]
    for v in bm.verts:
        n = noise.noise(v.co * 1.4 + off)
        v.co *= 1 + amp * n + (rnd.random() - 0.5) * 0.08
    if kind == 'boulder':
        s = Vector((1.0, 0.8 + rnd.random() * 0.25, 0.62 + rnd.random() * 0.2))
    elif kind == 'crag':
        s = Vector((0.65 + rnd.random() * 0.2, 0.55 + rnd.random() * 0.2, 1.1 + rnd.random() * 0.6))
    else:
        s = Vector((1.0, 0.75 + rnd.random() * 0.3, 0.22 + rnd.random() * 0.1))
    for v in bm.verts:
        v.co = Vector((v.co.x * s.x, v.co.y * s.y, v.co.z * s.z))
        if v.co.z < -0.25 * s.z:      # flatten bottom so it sits on the ground
            v.co.z = -0.25 * s.z
    zmin = min(v.co.z for v in bm.verts)
    for v in bm.verts:
        v.co.z -= zmin + 0.03 * s.z
        v.co *= r
    return bm


def build_rocks(kind):
    reset(); _mats.clear()
    rnd = random.Random(hash(kind) & 0xffff)
    pal = [srgb(c) for c in ROCK_COLS[kind]]
    roots = []
    for (W, D) in SIZES:
        A = W * D
        mn = min(W, D)
        if kind == 'boulder':
            big = 0.36 + 0.16 * (mn - 1)
            tiers = [(big, max(1, A // 5)), (0.27, A // 2 + 1), (0.14, A + 1), (0.07, A + 2)]
        elif kind == 'crag':
            big = 0.32 + 0.12 * (mn - 1)
            tiers = [(big, max(1, A // 4)), (0.24, A // 2 + 1), (0.14, A), (0.07, A + 1)]
        else:
            tiers = [(0.27, A), (0.17, A + 1), (0.09, 2 * A + 1)]
        if A == 1:
            tiers = {'boulder': [(0.38, 1), (0.12, 1), (0.07, 2)],
                     'crag': [(0.34, 1), (0.15, 1), (0.07, 1)],
                     'stones': [(0.28, 1), (0.17, 2), (0.09, 2)]}[kind]
        pts = scatter(W, D, tiers, rnd, spacing=0.95 if kind != 'stones' else 1.05)
        items = [(x, y, r, None) for x, y, r in pts]
        root = empty(f'{kind}_{W}x{D}')
        root['w'], root['d'], root['kind'] = W, D, kind
        for key, its in group_by_cells(items, W, D, big_threshold=0.2).items():
            b = Builder()
            for (x, y, r, _) in its:
                base = rnd.choice(pal)
                mossy = kind == 'boulder' and r > 0.2 and rnd.random() < 0.6
                def cf(f, base=base, mossy=mossy):
                    c = jitter(base, rnd, 0.1)
                    if f.normal.z > 0.55:
                        c = c * 1.12
                        if mossy and f.normal.z > 0.75:
                            c = c.lerp(MOSS, 0.7)
                    elif f.normal.z < -0.2:
                        c = c * 0.75
                    return c
                m = Matrix.Translation((x, -y, 0)) @ Matrix.Rotation(rnd.random() * 6.283, 4, 'Z')
                b.add(rock_bm(rnd, kind, r), m, cf)
            ob = b.to_object(f'{kind}_{W}x{D}_c{cells_str(key).replace(";", "_").replace(",", "-")}')
            ob['cells'] = cells_str(key)
            ob.parent = root
        roots.append(root)
    lay_out_variants(roots)
    export(f'rock_{kind}', collect_tree(roots))


# ---------------------------------------------------------------- bushes
LEAF = [srgb(c) for c in ('#3f6f2f', '#4b7d35', '#36612a', '#5a8a3a', '#2f5a28')]
BERRY = [srgb(c) for c in ('#d8434a', '#f2efe6', '#f1a7c0')]


def bush_bm(rnd, r, b, pos):
    """add one bush (several noisy blobs) to builder b at pos(x,y)."""
    x0, y0 = pos
    n = 3 + int(r * 8)
    base = rnd.choice(LEAF)
    for k in range(n):
        a = rnd.random() * 6.283
        d = r * 0.55 * math.sqrt(rnd.random())
        br = r * (0.45 + rnd.random() * 0.3)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1)
        off = Vector((rnd.random() * 40, rnd.random() * 40, 0))
        for v in bm.verts:
            v.co *= 1 + 0.18 * noise.noise(v.co * 2 + off)
        z = br * 0.75 + rnd.random() * r * 0.35
        m = (Matrix.Translation((x0 + math.cos(a) * d, -(y0 + math.sin(a) * d), z))
             @ Matrix.Diagonal((br, br, br * 0.85, 1)))
        col = jitter(base, rnd, 0.12)
        def cf(f, col=col):
            c = col * (1.18 if f.normal.z > 0.5 else (0.72 if f.normal.z < -0.1 else 1.0))
            return c
        b.add(bm, m, cf)
    if rnd.random() < 0.45:   # flowers / berries
        bc = rnd.choice(BERRY)
        for k in range(int(4 + r * 10)):
            a = rnd.random() * 6.283
            d = r * 0.75 * rnd.random()
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=0, radius=0.025 + r * 0.02)
            z = r * (0.7 + rnd.random() * 0.5)
            b.add(bm, Matrix.Translation((x0 + math.cos(a) * d, -(y0 + math.sin(a) * d), z)),
                  lambda f, bc=bc: jitter(bc, rnd, 0.05))


def build_bushes():
    reset(); _mats.clear()
    rnd = random.Random(7)
    roots = []
    for (W, D) in SIZES:
        A = W * D
        mn = min(W, D)
        if A == 1:
            tiers = [(0.36, 1), (0.14, 1)]
        else:
            tiers = [(0.35 + 0.1 * (mn - 1), max(1, A // 4)), (0.3, A // 2), (0.18, A // 2 + 1), (0.12, A // 2)]
        pts = scatter(W, D, tiers, rnd, spacing=0.75)
        items = [(x, y, r, None) for x, y, r in pts]
        root = empty(f'bush_{W}x{D}')
        root['w'], root['d'], root['kind'] = W, D, 'bush'
        for key, its in group_by_cells(items, W, D, big_threshold=0.4).items():
            b = Builder()
            for (x, y, r, _) in its:
                bush_bm(rnd, r, b, (x, y))
            ob = b.to_object(f'bush_{W}x{D}_c{cells_str(key).replace(";", "_").replace(",", "-")}')
            ob['cells'] = cells_str(key)
            ob.parent = root
        roots.append(root)
    lay_out_variants(roots)
    export('bush', collect_tree(roots))


# ---------------------------------------------------------------- flowers
PETALS = {
    'pink': '#f29bb8', 'white': '#f4f1ea', 'yellow': '#f3cd3c', 'red': '#d9443f',
    'purple': '#8c6bc8', 'blue': '#6f9be0', 'orange': '#f0904a'}
STEM = srgb('#4f7f33')
CENTER = srgb('#f0c23a')


def add_stem(b, x, y, h, rnd):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=4, radius1=0.012, radius2=0.008, depth=h)
    b.add(bm, Matrix.Translation((x, -y, h / 2)), lambda f: jitter(STEM, rnd, 0.1))


def add_leaves(b, x, y, rnd, n=3, size=0.09):
    for k in range(n):
        a = rnd.random() * 6.283
        bm = bmesh.new()
        v0 = bm.verts.new((0, -0.02, 0)); v1 = bm.verts.new((size, 0, size * 0.55))
        v2 = bm.verts.new((size * 0.4, 0.035, size * 0.25)); v3 = bm.verts.new((0, 0.02, 0))
        bm.faces.new((v0, v1, v2, v3))
        b.add(bm, Matrix.Translation((x, -y, 0)) @ Matrix.Rotation(a, 4, 'Z'),
              lambda f: jitter(STEM * 0.9, rnd, 0.15))


def add_daisy(b, x, y, col, rnd):
    h = 0.16 + rnd.random() * 0.14
    add_stem(b, x, y, h, rnd)
    tilt = Matrix.Rotation((rnd.random() - 0.5) * 0.6, 4, 'X')
    head = Matrix.Translation((x, -y, h)) @ tilt
    for k in range(5):
        bm = bmesh.new()
        L, w = 0.1, 0.028
        vs = [bm.verts.new(c) for c in ((0, 0, 0), (L * 0.45, w, 0.008), (L, 0, 0.02), (L * 0.45, -w, 0.008))]
        bm.faces.new(vs)
        a = k * 6.283 / 5
        m = head @ Matrix.Rotation(a, 4, 'Z')
        b.add(bm, m, lambda f: jitter(col, rnd, 0.06))
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=0, radius=0.025)
    b.add(bm, head @ Matrix.Translation((0, 0, 0.006)), lambda f: CENTER)


def add_tulip(b, x, y, col, rnd):
    h = 0.2 + rnd.random() * 0.14
    add_stem(b, x, y, h, rnd)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.03, radius2=0.055, depth=0.09)
    for v in bm.verts:
        if v.co.z > 0 and (round(math.degrees(math.atan2(v.co.y, v.co.x))) // 60) % 2 == 0:
            v.co.z += 0.022
    b.add(bm, Matrix.Translation((x, -y, h + 0.025)), lambda f: jitter(col, rnd, 0.06) * (0.8 if f.normal.z < 0 else 1))


def add_spike(b, x, y, col, rnd):   # lavender-like spike
    h = 0.24 + rnd.random() * 0.14
    add_stem(b, x, y, h, rnd)
    for k in range(5):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=0, radius=0.028 - k * 0.003)
        b.add(bm, Matrix.Translation((x + (rnd.random() - .5) * 0.015, -y, h - 0.1 + k * 0.034)),
              lambda f: jitter(col, rnd, 0.1))


def build_flowers():
    reset(); _mats.clear()
    rnd = random.Random(11)
    roots = []
    names = list(PETALS)
    for (W, D) in SIZES:
        A = W * D
        root = empty(f'flowers_{W}x{D}')
        root['w'], root['d'], root['kind'] = W, D, 'flowers'
        # colour drifts: a few colour "seeds" spread over the footprint
        seeds = [(rnd.random() * W, rnd.random() * D, srgb(PETALS[rnd.choice(names)]),
                  rnd.choice(['daisy', 'daisy', 'tulip', 'spike'])) for _ in range(max(2, A // 2 + 1))]
        per_cell = 9 if A <= 2 else 8
        for i in range(W):
            for j in range(D):
                b = Builder()
                pts = scatter(1, 1, [(0.07, per_cell + rnd.randint(0, 3))], rnd, margin=0.03, spacing=1.3)
                for (px, py, _) in pts:
                    x, y = i + px, j + py
                    s = min(seeds, key=lambda s: (s[0] - x) ** 2 + (s[1] - y) ** 2)
                    col, shape = s[2], s[3]
                    if rnd.random() < 0.15:
                        col = srgb(PETALS[rnd.choice(names)])
                    add_leaves(b, x, y, rnd, n=3, size=0.11)
                    {'daisy': add_daisy, 'tulip': add_tulip, 'spike': add_spike}[shape](b, x, y, col, rnd)
                for k in range(3):   # low leafy tufts
                    add_leaves(b, i + 0.1 + rnd.random() * 0.8, j + 0.1 + rnd.random() * 0.8, rnd, n=4, size=0.07)
                ob = b.to_object(f'flowers_{W}x{D}_c{i}-{j}')
                ob['cells'] = f'{i},{j}'
                ob.parent = root
        roots.append(root)
    lay_out_variants(roots)
    export('flowers', collect_tree(roots))


# ---------------------------------------------------------------- grass ground
GRASS = srgb('#5e9140')
GRASS_D = srgb('#4d7d32')
DIRT = srgb('#6b4f35')
DIRT_D = srgb('#4e3826')


def tuft_bm(rnd, blades=5, h=0.14):
    bm = bmesh.new()
    for k in range(blades):
        a = rnd.random() * 6.283
        lean = 0.02 + rnd.random() * 0.04
        hh = h * (0.6 + rnd.random() * 0.6)
        ox, oy = (rnd.random() - .5) * 0.06, (rnd.random() - .5) * 0.06
        ca, sa = math.cos(a), math.sin(a)
        w = 0.012
        v0 = bm.verts.new((ox - sa * w, oy + ca * w, 0))
        v1 = bm.verts.new((ox + sa * w, oy - ca * w, 0))
        v2 = bm.verts.new((ox + ca * lean, oy + sa * lean, hh))
        bm.faces.new((v0, v1, v2))
    return bm


def build_grass():
    reset(); _mats.clear()
    rnd = random.Random(3)
    N = 32
    # top surface (grid of N x N cells), the game punches holes where lakes are
    b = Builder()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=N, y_segments=N, size=N / 2)
    b.add(bm, Matrix.Translation((N / 2, -N / 2, 0)), lambda f: jitter(GRASS, rnd, 0.0))
    top = b.to_object('ground_top', material='Ground')
    # soil sides (the land block)
    b = Builder()
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for f in list(bm.faces):
        if abs(f.normal.z) > 0.5:
            bm.faces.remove(f)
    def scf(f):
        return jitter(DIRT, rnd, 0.06) if f.calc_center_median().z > -0.25 else jitter(DIRT_D, rnd, 0.06)
    b.add(bm, Matrix.Translation((N / 2, -N / 2, -0.4)) @ Matrix.Diagonal((N, N, 0.8, 1)), scf)
    # grass lip around the top edge
    sides = b.to_object('ground_sides')
    # grass tufts prototypes
    tufts = []
    for k, (cnt, h, col) in enumerate([(5, 0.14, GRASS_D), (7, 0.2, srgb('#6a9c42')), (4, 0.1, srgb('#78a84a'))]):
        b = Builder()
        b.add(tuft_bm(rnd, cnt, h), None, lambda f, col=col: jitter(col, rnd, 0.08))
        t = b.to_object(f'tuft_{k}')
        t.location = (-2 - k, 1, 0)
        tufts.append(t)
    export_objs = [top, sides] + tufts
    # preview scatter (Blender file only, not exported)
    prev = new_coll('Preview_Tufts')
    for n in range(900):
        src = rnd.choice(tufts)
        o = bpy.data.objects.new(f'tuft_inst_{n}', src.data)
        o.location = (rnd.random() * N, -rnd.random() * N, 0)
        o.rotation_euler.z = rnd.random() * 6.283
        prev.objects.link(o)
    export('grass_ground', export_objs)


# ---------------------------------------------------------------- lake tile kit
WATER = srgb('#3fa3b5')
SAND = srgb('#c7b285')
MUD = srgb('#2f6f73')
R_SHORE = 0.36
R_IN = 0.1


def sdf_piece(kind, a, b):
    """water negative. quadrant local coords a,b in [0,0.5] from cell centre."""
    if kind == 'full':
        return -1.0
    if kind == 'outer':
        return math.hypot(a, b) - R_SHORE
    if kind == 'edgeA':   # neighbour along +a exists, shore runs along b=R
        return b - R_SHORE
    if kind == 'edgeB':
        return a - R_SHORE
    if kind == 'inner':
        c = R_SHORE + R_IN
        d = math.hypot(max(c - a, 0), max(c - b, 0))
        return R_IN - d
    raise ValueError(kind)


def smooth(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0), 1)
    return t * t * (3 - 2 * t)


def height(s):
    return -0.22 * (1 - smooth(-0.1, 0.03, s))


def lake_color(h, s):
    if h > -0.004:
        return GRASS
    if h > -0.09:
        return SAND.lerp(GRASS, smooth(-0.09, -0.004, h) ** 3)
    return MUD.lerp(SAND, smooth(-0.22, -0.09, h))


def build_lake_piece(kind, res=14):
    bm = bmesh.new()
    col = bm.loops.layers.float_color.new('Col')
    grid = {}
    for i in range(res + 1):
        for j in range(res + 1):
            a, bb = 0.5 * i / res, 0.5 * j / res
            s = sdf_piece(kind, a, bb)
            grid[i, j] = bm.verts.new((a, -bb, height(s)))
    for i in range(res):
        for j in range(res):
            vs = [grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]]
            f = bm.faces.new(vs)
            for lp in f.loops:
                c = lake_color(lp.vert.co.z, 0)
                lp[col] = (c[0], c[1], c[2], 1)
    bm.normal_update()
    me = bpy.data.meshes.new(f'lake_{kind}')
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat('Ground'))
    ob = bpy.data.objects.new(f'lake_{kind}', me)
    bpy.context.scene.collection.objects.link(ob)
    ob['piece'] = kind
    return ob


def build_lake():
    reset(); _mats.clear()
    rnd = random.Random(5)
    kit = []
    for k in ['full', 'outer', 'edgeA', 'edgeB', 'inner']:
        kit.append(build_lake_piece(k))
    # water surface for one cell (centred)
    b = Builder()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    b.add(bm, Matrix.Translation((0, 0, -0.075)), lambda f: WATER)
    kit.append(b.to_object('lake_water', material='Water'))
    # lily pad
    b = Builder()
    for k in range(2):
        bm = bmesh.new()
        bmesh.ops.create_circle(bm, cap_ends=True, segments=10, radius=0.09 - k * 0.03)
        # notch
        for v in bm.verts:
            if abs(math.atan2(v.co.y, v.co.x)) < 0.35 and v.co.length > 0.01:
                v.co *= 0.35
        ang = rnd.random() * 6.28
        b.add(bm, Matrix.Translation((k * 0.11, k * 0.07, 0.002)) @ Matrix.Rotation(ang, 4, 'Z'),
              lambda f: jitter(srgb('#5c9a3c'), rnd, 0.1))
    bm = bmesh.new()  # small pink flower on the pad
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.02, radius2=0.035, depth=0.03)
    b.add(bm, Matrix.Translation((0.0, 0.0, 0.02)), lambda f: srgb('#f3a6c4'))
    lily = b.to_object('lake_lily')
    kit.append(lily)
    # reeds / cattails
    b = Builder()
    for k in range(7):
        x, y = (rnd.random() - .5) * 0.16, (rnd.random() - .5) * 0.16
        h = 0.2 + rnd.random() * 0.2
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=False, segments=3, radius1=0.012, radius2=0.002, depth=h)
        b.add(bm, Matrix.Translation((x, y, h / 2)) @ Matrix.Rotation((rnd.random() - .5) * 0.3, 4, 'X'),
              lambda f: jitter(srgb('#6c8f3a'), rnd, 0.12))
        if k % 3 == 0:
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=5, radius1=0.016, radius2=0.016, depth=0.06)
            b.add(bm, Matrix.Translation((x, y, h * 0.85)), lambda f: srgb('#6b4a2e'))
    reed = b.to_object('lake_reed')
    kit.append(reed)
    for i, o in enumerate(kit):
        o.location.x += -3 - i * 1.2
    # preview lakes in the .blend, auto-tiled the same way the game does it
    prev = new_coll('Preview_Lakes')
    x0 = 0
    for (W, D) in SIZES:
        cells = {(i, j) for i in range(W) for j in range(D)}
        if W >= 3 and D >= 3:
            cells.discard((W // 2, D // 2))     # demo: a rock sitting in the middle
        root = empty(f'lake_preview_{W}x{D}', (x0, 0, 0), prev)
        for (i, j) in cells:
            for (ax, ay, bx, by) in [(1, 0, 0, 1), (0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0)]:
                A = (i + ax, j + ay) in cells
                B = (i + bx, j + by) in cells
                AB = (i + ax + bx, j + ay + by) in cells
                k = 'full' if (A and B and AB) else 'inner' if (A and B) else 'edgeA' if A else 'edgeB' if B else 'outer'
                src = bpy.data.objects[f'lake_{k}']
                o = bpy.data.objects.new(f'pv_{W}x{D}_{i}_{j}_{ax}{ay}', src.data)
                # three (x,z) basis -> blender (x,-y)
                m = Matrix(((ax, bx, 0, x0 + i + 0.5), (-ay, -by, 0, -(j + 0.5)), (0, 0, 1, 0), (0, 0, 0, 1)))
                o.matrix_world = m
                prev.objects.link(o)
            w = bpy.data.objects.new(f'pvw_{W}x{D}_{i}_{j}', bpy.data.objects['lake_water'].data)
            w.location = (x0 + i + 0.5, -(j + 0.5), 0)
            prev.objects.link(w)
        x0 += W + 1.5
    export('lake', kit)


if __name__ == '__main__':
    for k in ['boulder', 'crag', 'stones']:
        build_rocks(k)
    build_bushes()
    build_flowers()
    build_grass()
    build_lake()
    print('DONE')
