"""v2: more realistic procedural Blender models for the 3D grid placement game.

Run:  python3 build_models_v2.py <out_dir>
Produces <out_dir>/blend/*.blend, <out_dir>/glb/*.glb, <out_dir>/tex/leaf_atlas.png

v2 approach
- Each .blend holds a *piece library* (several rocks / bushes / flower clumps, normalised size)
  plus a "Preview" collection that shows how the pieces are arranged for sample footprints.
- The game arranges the pieces per footprint (any W x D), so the count and layout change
  with size, deterministically (same size + pattern number = same layout).
- 1 grid cell = 1 m. Blender x -> three x, Blender -y -> three z.
"""
import bpy, bmesh, math, random, sys, os
from mathutils import Vector, noise, Matrix

OUT = sys.argv[-1] if len(sys.argv) > 1 and not sys.argv[-1].endswith('.py') else '/tmp/out2'
for d in ('blend', 'glb', 'tex'):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


# ------------------------------------------------------------ basics
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _mats.clear()


def lin(h):
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return Vector([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c])


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def sstep(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def fbm(p, octaves=4):
    s, a, f = 0.0, 1.0, 1.0
    for _ in range(octaves):
        s += a * noise.noise(p * f)
        a *= 0.5
        f *= 2.03
    return s


_mats = {}


def mat(name, rough=0.85, image=None):
    if name in _mats:
        return _mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    vc = nt.nodes.new('ShaderNodeVertexColor')
    vc.layer_name = 'Col'
    bsdf.inputs['Roughness'].default_value = rough
    if image is not None:
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.image = image
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        nt.links.new(tex.outputs['Color'], mix.inputs['A'])
        nt.links.new(vc.outputs['Color'], mix.inputs['B'])
        nt.links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
        nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
    else:
        nt.links.new(vc.outputs['Color'], bsdf.inputs['Base Color'])
    _mats[name] = m
    return m


class Mesh:
    """Tiny mesh accumulator: verts, faces, per-vertex colours, optional uvs / custom normals."""

    def __init__(self):
        self.v, self.f, self.c, self.uv, self.n = [], [], [], [], []

    def add_vert(self, co, col, uv=(0, 0), n=None):
        self.v.append(Vector(co)); self.c.append(Vector(col)); self.uv.append(uv); self.n.append(n)
        return len(self.v) - 1

    def add_bm(self, bm, matrix=None, col_fn=None):
        """append a bmesh (consumed). col_fn(world_co, world_normal) -> rgb"""
        if matrix is not None:
            bmesh.ops.transform(bm, matrix=matrix, verts=bm.verts)
        bm.normal_update()
        base = len(self.v)
        idx = {}
        for i, v in enumerate(bm.verts):
            idx[v] = base + i
            c = col_fn(v.co, v.normal) if col_fn else Vector((0.5, 0.5, 0.5))
            self.add_vert(v.co.copy(), c)
        for f in bm.faces:
            self.f.append([idx[v] for v in f.verts])
        bm.free()

    def build(self, name, material, smooth=True, collection=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in self.v], [], self.f)
        me.validate(clean_customdata=False)
        col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        for i, c in enumerate(self.c):
            col.data[i].color = (c[0], c[1], c[2], 1.0)
        me.color_attributes.active_color = col
        if any(u != (0, 0) for u in self.uv):
            uvl = me.uv_layers.new(name='UVMap')
            for lp in me.loops:
                uvl.data[lp.index].uv = self.uv[lp.vertex_index]
        for p in me.polygons:
            p.use_smooth = smooth
        if any(n is not None for n in self.n):
            me.normals_split_custom_set_from_vertices([tuple(n) if n is not None else (0, 0, 1) for n in self.n])
        me.materials.append(material)
        ob = bpy.data.objects.new(name, me)
        (collection or bpy.context.scene.collection).objects.link(ob)
        return ob


def new_coll(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def export(name, objs):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'blend', name + '.blend'))
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(OUT, 'glb', name + '.glb'), export_format='GLB',
        use_selection=True, export_extras=True, export_apply=True, export_yup=True,
        export_vertex_color='ACTIVE', export_normals=True, export_texcoords=True,
        export_cameras=False, export_lights=False, export_image_format='WEBP')


def place_lib(objs, row=0, gap=2.6):
    for i, o in enumerate(objs):
        o.location = (i * gap, 4 + row * gap, 0)


def preview(pieces_fn, sizes, coll_name='Preview_sizes'):
    """Lay out sample footprints with linked duplicates so the .blend shows size variants."""
    coll = new_coll(coll_name)
    x0 = 0
    for (W, D) in sizes:
        rnd = random.Random(W * 31 + D)
        for (src, x, y, rot, s) in pieces_fn(W, D, rnd):
            o = bpy.data.objects.new(f'pv_{W}x{D}_{src.name}', src.data)
            o.location = (x0 + x, -y, 0)
            o.rotation_euler.z = rot
            o.scale = (s, s, s)
            coll.objects.link(o)
        # footprint frame
        fr = bpy.data.objects.new(f'frame_{W}x{D}', None)
        fr.empty_display_type = 'CUBE'
        fr.location = (x0 + W / 2, -D / 2, 0)
        fr.scale = (W / 2, D / 2, 0.01)
        coll.objects.link(fr)
        x0 += W + 1.5


def scatter(W, D, tiers, rnd, spacing=0.9, margin=0.05):
    placed = []
    for (r, n) in tiers:
        for _ in range(n):
            for _t in range(300):
                rr = r * (0.8 + rnd.random() * 0.4)
                m = min(rr * 0.7 + margin, min(W, D) / 2 - 0.01)
                x = m + rnd.random() * (W - 2 * m)
                y = m + rnd.random() * (D - 2 * m)
                if all((x - px) ** 2 + (y - py) ** 2 >= ((rr + pr) * spacing) ** 2 for px, py, pr in placed):
                    placed.append((x, y, rr)); break
    return placed


# ------------------------------------------------------------ rocks
ROCK = {
    'boulder': dict(cols=['#8e8b84', '#9d978d', '#837f78', '#a7a196'], moss=0.55, cuts=3, amp=0.18, sq=(1.0, 0.85, 0.66)),
    'crag': dict(cols=['#77736e', '#86807a', '#6d6a67', '#8f8981'], moss=0.15, cuts=5, amp=0.26, sq=(0.72, 0.62, 1.35)),
    'stones': dict(cols=['#b4ab9b', '#a89f90', '#c1b8a6', '#9e978a'], moss=0.0, cuts=2, amp=0.12, sq=(1.0, 0.8, 0.26)),
}
MOSS = lin('#5d7a2e')
DIRT = lin('#5a4632')


def rock_piece(rnd, kind, sub):
    P = ROCK[kind]
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    off = Vector((rnd.random() * 90, rnd.random() * 90, rnd.random() * 90))
    sq = Vector(P['sq']) * (0.9 + rnd.random() * 0.2)
    for v in bm.verts:
        p = v.co.normalized()
        d = 1 + P['amp'] * fbm(p * 1.6 + off, 4) + 0.03 * noise.noise(p * 9 + off)
        v.co = p * d
    # chipped facets: flatten everything beyond random planes
    for _ in range(P['cuts'] + rnd.randint(0, 2)):
        n = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.2, 1))).normalized()
        dist = rnd.uniform(0.68, 0.86)
        for v in bm.verts:
            s = v.co.dot(n) - dist
            if s > 0:
                v.co -= n * s * 0.92
    if kind == 'crag':   # vertical strata ridges
        for v in bm.verts:
            v.co.x += 0.05 * math.sin(v.co.z * 9 + off.x)
    for v in bm.verts:
        v.co = Vector((v.co.x * sq.x, v.co.y * sq.y, v.co.z * sq.z))
        if v.co.z < -0.22 * sq.z:
            v.co.z = -0.22 * sq.z + (v.co.z + 0.22 * sq.z) * 0.1
    zmin = min(v.co.z for v in bm.verts)
    rad = max(math.hypot(v.co.x, v.co.y) for v in bm.verts)
    for v in bm.verts:
        v.co.z -= zmin + 0.04 * sq.z
        v.co /= rad                     # footprint radius = 1
    bm.normal_update()
    # cavity (concave darkening)
    cav = {}
    for v in bm.verts:
        nb = [e.other_vert(v).co for e in v.link_edges]
        avg = sum(nb, Vector()) / len(nb)
        cav[v] = (avg - v.co).dot(v.normal)
    cs = sorted(cav.values()); lo, hi = cs[int(len(cs) * .05)], cs[int(len(cs) * .95)]
    base = lin(rnd.choice(P['cols']))
    mossy = rnd.random() < P['moss']
    m = Mesh()
    idx = {}
    for v in bm.verts:
        p = v.co
        n1 = noise.noise(p * 3.1 + off)
        n2 = noise.noise(p * 11 + off)
        c = base * (0.86 + 0.18 * n1 + 0.07 * n2)
        if kind == 'crag':
            c *= 0.92 + 0.1 * math.sin(p.z * 22 + 3 * n1)
        c *= 1.0 + 0.12 * sstep(0.2, 0.9, v.normal.z)                 # sky-lit tops
        k = (cav[v] - lo) / max(hi - lo, 1e-6)
        c *= 1.05 - 0.4 * sstep(0.45, 1.0, k)                          # cavities darker
        c = c.lerp(DIRT, 0.55 * (1 - sstep(0.0, 0.12, p.z)))           # dirt at the base
        if mossy and v.normal.z > 0.45:
            c = c.lerp(MOSS * (0.8 + 0.4 * n2), sstep(0.45, 0.85, v.normal.z) * sstep(-0.2, 0.3, n1) * 0.85)
        idx[v] = m.add_vert(p.copy(), c)
    for f in bm.faces:
        m.f.append([idx[v] for v in f.verts])
    bm.free()
    return m


ROCK_TIERS = {
    'boulder': lambda W, D: ([(0.42, 1), (0.13, 1), (0.07, 2)] if W * D == 1 else
                             [(0.4 + 0.17 * (min(W, D) - 1), max(1, W * D // 5)), (0.28, W * D // 2 + 1), (0.14, W * D + 1), (0.07, W * D + 2)]),
    'crag': lambda W, D: ([(0.38, 1), (0.16, 1), (0.07, 1)] if W * D == 1 else
                          [(0.34 + 0.13 * (min(W, D) - 1), max(1, W * D // 4)), (0.25, W * D // 2 + 1), (0.14, W * D), (0.07, W * D + 1)]),
    'stones': lambda W, D: ([(0.3, 1), (0.17, 2), (0.09, 2)] if W * D == 1 else
                            [(0.29, W * D), (0.18, W * D + 1), (0.09, 2 * W * D + 1)]),
}


def build_rocks(kind):
    reset()
    rnd = random.Random({'boulder': 1, 'crag': 2, 'stones': 3}[kind])
    mt = mat('Rock', 0.9)
    objs = []
    for cls, sub, n in (('L', 5, 4), ('M', 4, 4), ('S', 3, 4)):
        for i in range(n):
            o = rock_piece(rnd, kind, sub).build(f'{kind}_{cls}{i}', mt)
            o['cls'] = cls
            objs.append(o)
    place_lib(objs)

    def pieces(W, D, r):
        out = []
        for (x, y, rr) in scatter(W, D, ROCK_TIERS[kind](W, D), r, spacing=0.95 if kind != 'stones' else 1.05):
            cls = 'L' if rr > 0.33 else 'M' if rr > 0.15 else 'S'
            src = r.choice([o for o in objs if o['cls'] == cls])
            out.append((src, x, y, r.random() * 6.28, rr))
        return out
    preview(pieces, [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (4, 4)])
    export(f'rock_{kind}', objs)


# ------------------------------------------------------------ leaf atlas texture (PIL)
def make_leaf_atlas(path):
    from PIL import Image, ImageDraw, ImageFilter
    S = 512
    img = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    rnd = random.Random(42)
    for cell in range(4):
        ox, oy = (cell % 2) * S // 2, (cell // 2) * S // 2
        lay = Image.new('RGBA', (S // 2, S // 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        cx, cy = S // 4, S // 4
        n = 5 + cell
        for k in range(n):
            a = -math.pi / 2 + (k - (n - 1) / 2) * (2.4 / n) + rnd.uniform(-.15, .15)
            L = rnd.uniform(70, 110) if cell < 3 else rnd.uniform(50, 80)
            Wd = L * (0.34 if cell < 3 else 0.5)
            bx, by = cx - math.cos(a) * 18, cy + 40 - math.sin(a) * 18 + 30
            pts = []
            for t in [i / 20 for i in range(21)]:
                w = Wd * math.sin(math.pi * t) ** 0.8 * (1 - 0.25 * t)
                px, py = bx + math.cos(a) * L * t, by + math.sin(a) * L * t
                pts.append((px - math.sin(a) * w / 2, py + math.cos(a) * w / 2))
            for t in [i / 20 for i in range(20, -1, -1)]:
                w = Wd * math.sin(math.pi * t) ** 0.8 * (1 - 0.25 * t)
                px, py = bx + math.cos(a) * L * t, by + math.sin(a) * L * t
                pts.append((px + math.sin(a) * w / 2, py - math.cos(a) * w / 2))
            g = rnd.randint(150, 215)
            d.polygon(pts, fill=(int(g * 0.62), g, int(g * 0.42), 255))
            # lighter half for a fold, plus midrib
            d.polygon(pts[:21] + [(bx + math.cos(a) * L, by + math.sin(a) * L)], fill=(int(g * 0.7), min(255, g + 22), int(g * 0.5), 255))
            d.line([(bx, by), (bx + math.cos(a) * L * 0.95, by + math.sin(a) * L * 0.95)], fill=(int(g * .8), min(255, g + 35), int(g * .55), 255), width=2)
            d.line([(cx, S // 4 + 110), (bx, by)], fill=(90, 110, 60, 255), width=3)
        lay = lay.filter(ImageFilter.SMOOTH)
        img.alpha_composite(lay, (ox, oy))
    img.save(path)
    return path


# ------------------------------------------------------------ bushes
LEAF_G = [lin(c) for c in ('#6f9a3e', '#7da846', '#5f8b37', '#88b14f', '#6a923a')]
BLOSSOM = [lin(c) for c in ('#f2a3bd', '#f6f2ea', '#e45d7a')]


def bush_piece(rnd, atlas_mat, core_mat, blossom=None):
    m = Mesh()
    off = Vector((rnd.random() * 50, rnd.random() * 50, 0))
    sq = Vector((1.0, 0.85 + rnd.random() * 0.2, 0.78 + rnd.random() * 0.25))
    ctr = Vector((0, 0, 0.55 * sq.z))
    tint = rnd.choice(LEAF_G)

    def surf(dirv):
        r = 0.9 + 0.22 * fbm(dirv * 1.8 + off, 3)
        return ctr + Vector((dirv.x * sq.x, dirv.y * sq.y, dirv.z * sq.z)) * r * 0.62

    N = 300
    for i in range(N):
        # stratified directions on a sphere, biased up
        z = 1 - 2 * (i + 0.5) / N
        z = z * 0.92 + 0.04
        rr = math.sqrt(max(0, 1 - z * z))
        a = i * 2.39996 + rnd.uniform(-.2, .2)
        dirv = Vector((rr * math.cos(a), rr * math.sin(a), z))
        if z < -0.55:
            continue
        p = surf(dirv) * rnd.uniform(0.82, 1.06)
        nrm = (p - ctr).normalized()
        nrm2 = (nrm + Vector((rnd.uniform(-.6, .6), rnd.uniform(-.6, .6), rnd.uniform(-.3, .6)))).normalized()
        size = rnd.uniform(0.24, 0.34)
        t1 = nrm2.orthogonal().normalized()
        t1 = Matrix.Rotation(rnd.random() * 6.28, 3, nrm2) @ t1
        t2 = nrm2.cross(t1)
        cell = rnd.randint(0, 3)
        u0, v0 = (cell % 2) * 0.5, 0.5 - (cell // 2) * 0.5   # blender uv origin bottom-left
        depth = clamp((p - ctr).length / 0.75)
        ao = 0.45 + 0.55 * sstep(0.0, 1.0, (p.z / (ctr.z * 2)) * 0.6 + depth * 0.5)
        col = tint * ao * (0.85 + 0.3 * rnd.random())
        smooth_n = (nrm * 0.75 + Vector((0, 0, 0.45))).normalized()
        q = [p - t1 * size / 2 - t2 * size / 2, p + t1 * size / 2 - t2 * size / 2,
             p + t1 * size / 2 + t2 * size / 2, p - t1 * size / 2 + t2 * size / 2]
        uvs = [(u0, v0), (u0 + .5, v0), (u0 + .5, v0 + .5), (u0, v0 + .5)]
        ids = [m.add_vert(q[k], col, uvs[k], smooth_n) for k in range(4)]
        m.f.append(ids)
    # normalise so footprint radius ~= 1
    rad = max(math.hypot(v.x, v.y) for v in m.v)
    m.v = [v / rad for v in m.v]
    leaves = m.build('tmp', atlas_mat)
    # dark inner core so you can't see through
    c = Mesh()
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1)
    for v in bm.verts:
        v.co = ctr / rad + Vector((v.co.x * sq.x, v.co.y * sq.y, v.co.z * sq.z)) * 0.5 / rad * (1 + 0.15 * noise.noise(v.co * 2 + off))
    c.add_bm(bm, None, lambda co, n: tint * 0.28)
    if blossom is not None:
        for k in range(46):
            d = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-0.1, 1))).normalized()
            p = surf(d) / rad * 1.04
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rnd.uniform(0.035, 0.05))
            for v in bm.verts:
                v.co.z *= 0.6
            col = blossom * rnd.uniform(0.9, 1.1)
            c.add_bm(bm, Matrix.Translation(p), lambda co, n, col=col: col * (0.8 + 0.25 * n.z))
    core = c.build('tmp_core', core_mat)
    # join core into leaves object as a second material slot
    bpy.ops.object.select_all(action='DESELECT')
    core.select_set(True); leaves.select_set(True)
    bpy.context.view_layer.objects.active = leaves
    bpy.ops.object.join()
    return leaves


def build_bushes(atlas_path):
    reset()
    img = bpy.data.images.load(atlas_path)
    img.pack()
    leaf_mat = mat('Leaf', 0.75, image=img)
    core_mat = mat('Matte', 0.9)
    rnd = random.Random(7)
    objs = []
    for i in range(6):
        o = bush_piece(rnd, leaf_mat, core_mat, blossom=BLOSSOM[i - 3] if i >= 3 else None)
        o.name = f'bush_{i}'
        o['blossom'] = 1 if i >= 3 else 0
        objs.append(o)
    place_lib(objs)

    def pieces(W, D, r):
        A, mn = W * D, min(W, D)
        tiers = [(0.4, 1), (0.16, 1)] if A == 1 else [(0.38 + 0.12 * (mn - 1), max(1, A // 4)), (0.32, A // 2), (0.2, A // 2 + 1)]
        return [(r.choice(objs), x, y, r.random() * 6.28, rr) for (x, y, rr) in scatter(W, D, tiers, r, spacing=0.78)]
    preview(pieces, [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (4, 4)])
    export('bush', objs)


# ------------------------------------------------------------ flowers
STEM = lin('#4f7a2c')


def tube(m, pts, r0, r1, col, sides=5):
    rings = []
    for k, p in enumerate(pts):
        t = k / (len(pts) - 1)
        d = (pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]).normalized()
        a = d.orthogonal().normalized(); b = d.cross(a)
        r = r0 + (r1 - r0) * t
        rings.append([m.add_vert(p + (a * math.cos(s * 6.283 / sides) + b * math.sin(s * 6.283 / sides)) * r, col * (0.85 + 0.25 * t))
                      for s in range(sides)])
    for k in range(len(rings) - 1):
        for s in range(sides):
            m.f.append([rings[k][s], rings[k][(s + 1) % sides], rings[k + 1][(s + 1) % sides], rings[k + 1][s]])


def strip(m, origin, dirv, up, length, width_fn, curl, col_fn, segs=4, fold=0.0):
    """a curved petal/leaf strip. dirv: growth dir, up: surface normal. curl: bend toward up per unit."""
    side = dirv.cross(up).normalized()
    rows = []
    p = origin.copy(); d = dirv.normalized(); u = up.normalized()
    for k in range(segs + 1):
        t = k / segs
        w = width_fn(t)
        c = col_fn(t)
        rows.append([m.add_vert(p - side * w + u * fold * w, c * 0.92), m.add_vert(p, c), m.add_vert(p + side * w + u * fold * w, c * 0.92)])
        # advance and bend
        rot = Matrix.Rotation(curl * length / segs, 3, side)
        d = (rot @ d).normalized(); u = (rot @ u).normalized()
        p = p + d * length / segs
    for k in range(segs):
        for j in range(2):
            m.f.append([rows[k][j], rows[k][j + 1], rows[k + 1][j + 1], rows[k + 1][j]])


def stem_path(rnd, h, base):
    lean = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), 0)) * rnd.uniform(0.02, 0.07)
    return [base + Vector((lean.x * (t ** 1.6), lean.y * (t ** 1.6), h * t)) for t in [i / 5 for i in range(6)]], base + Vector((lean.x, lean.y, h))


def leaves_base(m, rnd, base, n, L, Wd, col):
    for k in range(n):
        a = rnd.random() * 6.283
        d = Vector((math.cos(a), math.sin(a), rnd.uniform(1.2, 2.2))).normalized()
        up = Vector((0, 0, 1)).cross(d).cross(d).normalized() * -1
        strip(m, base, d, up, L * rnd.uniform(.8, 1.2), lambda t: Wd * math.sin(math.pi * min(1, t * 1.1)) ** 0.7, -2.2,
              lambda t: col * (0.7 + 0.45 * t), segs=4, fold=0.5)


def daisy_head(m, rnd, top, col, petals=16, L=0.05, Wd=0.008, center='#e9b521'):
    tilt = Vector((rnd.uniform(-.3, .3), rnd.uniform(-.3, .3), 1)).normalized()
    a0 = tilt.orthogonal().normalized(); b0 = tilt.cross(a0)
    for k in range(petals):
        a = k * 6.283 / petals + rnd.uniform(-.08, .08)
        d = (a0 * math.cos(a) + b0 * math.sin(a) + tilt * 0.12).normalized()
        strip(m, top + d * 0.008, d, tilt, L * rnd.uniform(.9, 1.08),
              lambda t: Wd * (0.5 + 0.5 * math.sin(math.pi * min(1, t * 0.9 + 0.1))), -1.8,
              lambda t: col * (0.82 + 0.2 * t), segs=3)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.014)
    for v in bm.verts:
        v.co.z *= 0.55
    cc = lin(center)
    m.add_bm(bm, Matrix.Translation(top + tilt * 0.004), lambda co, n: cc * (0.7 + 0.4 * max(0, n.z)))


def tulip_head(m, rnd, top, col):
    up = Vector((rnd.uniform(-.15, .15), rnd.uniform(-.15, .15), 1)).normalized()
    a0 = up.orthogonal().normalized(); b0 = up.cross(a0)
    for k in range(6):
        a = k * 6.283 / 6 + (0.5 if k >= 3 else 0)
        rr = 0.012 if k < 3 else 0.016
        d = (a0 * math.cos(a) + b0 * math.sin(a))
        base = top + d * rr * 0.6
        strip(m, base, (up * 1.0 + d * 0.35).normalized(), -d, 0.055 * (1 if k < 3 else 0.95),
              lambda t: 0.016 * math.sin(math.pi * (0.25 + 0.75 * t)) ** 0.6, 2.5 if k < 3 else 1.5,
              lambda t: col * (0.62 + 0.45 * t), segs=4, fold=0.8)


def lavender_spike(m, rnd, path, col):
    top = path[-1]
    for k in range(22):
        t = k / 21
        p = path[-2].lerp(top, 0.0) + (top - path[-2]) * 0 + Vector((0, 0, -0.08 + t * 0.09))
        p = top + Vector((0, 0, -0.085 + 0.09 * t))
        a = k * 2.4
        p += Vector((math.cos(a), math.sin(a), 0)) * 0.007 * (1 - t * 0.6)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.0075 * (1 - 0.4 * t))
        for v in bm.verts:
            v.co.z *= 1.4
        c = col * rnd.uniform(0.85, 1.15)
        m.add_bm(bm, Matrix.Translation(p), lambda co, n, c=c: c * (0.7 + 0.35 * max(0, n.z)))


FLOWER_SETS = [
    ('daisy', 'white', '#f5f3ec'), ('daisy', 'yellow', '#f3c93a'),
    ('cosmos', 'pink', '#ef8fb4'), ('cosmos', 'magenta', '#cf3e86'), ('cosmos', 'white', '#f6eef2'),
    ('tulip', 'red', '#d8322e'), ('tulip', 'yellow', '#f2c230'), ('tulip', 'pink', '#f08aa8'),
    ('lavender', 'purple', '#8466c4'), ('lavender', 'blue', '#6d7fd4'),
]


def flower_clump(rnd, species, colhex):
    m = Mesh()
    col = lin(colhex)
    n = {'daisy': 5, 'cosmos': 4, 'tulip': 4, 'lavender': 6}[species] + rnd.randint(0, 2)
    for k in range(n):
        a = rnd.random() * 6.283; r = 0.09 * math.sqrt(rnd.random())
        base = Vector((math.cos(a) * r, math.sin(a) * r, 0))
        h = {'daisy': (0.22, 0.34), 'cosmos': (0.3, 0.45), 'tulip': (0.24, 0.32), 'lavender': (0.3, 0.42)}[species]
        h = rnd.uniform(*h)
        path, top = stem_path(rnd, h, base)
        tube(m, path, 0.0035, 0.0025, STEM)
        c = col * rnd.uniform(0.92, 1.08)
        if species == 'daisy':
            daisy_head(m, rnd, top, c)
        elif species == 'cosmos':
            daisy_head(m, rnd, top, c, petals=8, L=0.045, Wd=0.016, center='#e1a91d')
        elif species == 'tulip':
            tulip_head(m, rnd, top, c)
        else:
            lavender_spike(m, rnd, path, c)
    # foliage at the base
    leafy = {'daisy': (7, 0.11, 0.012), 'cosmos': (8, 0.12, 0.006), 'tulip': (5, 0.17, 0.022), 'lavender': (10, 0.1, 0.004)}[species]
    leaves_base(m, rnd, Vector((0, 0, 0)), *leafy, col=lin('#5b8a34'))
    for k in range(3):
        a = rnd.random() * 6.283
        leaves_base(m, rnd, Vector((math.cos(a) * 0.07, math.sin(a) * 0.07, 0)), 3, leafy[1] * 0.8, leafy[2], lin('#4f7d2d'))
    return m


def build_flowers():
    reset()
    mt = mat('Petal', 0.7)
    rnd = random.Random(11)
    objs = []
    for (sp, cname, hx) in FLOWER_SETS:
        for v in range(2):
            o = flower_clump(rnd, sp, hx).build(f'flower_{sp}_{cname}_{v}', mt)
            o['species'] = sp; o['color'] = cname
            objs.append(o)
    # green filler clumps
    for v in range(3):
        m = Mesh()
        for k in range(4):
            a = rnd.random() * 6.283
            leaves_base(m, rnd, Vector((math.cos(a) * .06, math.sin(a) * .06, 0)), 5, 0.12, 0.014, lin('#5a8a33') * rnd.uniform(.85, 1.1))
        o = m.build(f'flower_leafy_{v}', mt)
        o['species'] = 'leafy'
        objs.append(o)
    place_lib(objs, gap=0.6)

    def pieces(W, D, r):
        seeds = [(r.random() * W, r.random() * D, r.choice(FLOWER_SETS)) for _ in range(max(2, W * D // 2 + 1))]
        out = []
        for i in range(W):
            for j in range(D):
                for (x, y, _) in scatter(1, 1, [(0.12, 7)], r, spacing=1.2, margin=0.02):
                    x += i; y += j
                    s = min(seeds, key=lambda s: (s[0] - x) ** 2 + (s[1] - y) ** 2)[2]
                    cands = [o for o in objs if o.get('species') == s[0] and o.get('color') == s[1]]
                    out.append((r.choice(cands), x, y, r.random() * 6.28, r.uniform(.85, 1.15)))
        return out
    preview(pieces, [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)])
    export('flowers', objs)


# ------------------------------------------------------------ ground
GRASS = lin('#4f7e33')


def build_ground():
    reset()
    N = 32
    m = Mesh()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=N, y_segments=N, size=N / 2)
    m.add_bm(bm, Matrix.Translation((N / 2, -N / 2, 0)), lambda co, n: GRASS)
    top = m.build('ground_top', mat('Ground', 1.0), smooth=True)
    # soil block with strata
    m = Mesh()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=N, y_segments=8, size=0.5)
    sides = []
    soil = [lin('#5b4430'), lin('#4a3727'), lin('#6a513a'), lin('#3e2f22')]
    for k in range(4):
        b2 = bmesh.new()
        bmesh.ops.create_grid(b2, x_segments=N * 2, y_segments=10, size=0.5)
        rot = Matrix.Rotation(k * math.pi / 2, 4, 'Z')
        mt = (Matrix.Translation((N / 2, -N / 2, 0)) @ rot @ Matrix.Translation((0, -N / 2, -0.45))
              @ Matrix.Rotation(math.pi / 2, 4, 'X') @ Matrix.Diagonal((N, 0.9, 1, 1)))

        def cf(co, n):
            z = co.z
            band = soil[int((z * 7 + 0.6 * noise.noise(co * 1.3)) % 4)]
            g = sstep(-0.12, 0.0, z)
            return band.lerp(GRASS * 0.8, g) * (0.85 + 0.2 * noise.noise(co * 4))
        m.add_bm(b2, mt, cf)
    bm.free()
    side = m.build('ground_sides', mat('Matte', 1.0), smooth=False)
    export('grass_ground', [top, side])


# ------------------------------------------------------------ lake kit
R_SHORE, R_IN = 0.36, 0.12
WET = lin('#5e5638'); SAND = lin('#a89a76'); BED = lin('#3b4a3a'); PEB = lin('#8d8a80')


def sdf_piece(kind, a, b):
    if kind == 'full':
        return -1.0
    if kind == 'outer':
        return math.hypot(a, b) - R_SHORE
    if kind == 'edgeA':
        return b - R_SHORE
    if kind == 'edgeB':
        return a - R_SHORE
    c = R_SHORE + R_IN
    return R_IN - math.hypot(max(c - a, 0), max(c - b, 0))


def lake_h(s):
    # gentle bank then deeper bed; water surface sits at -0.08
    return -0.26 * (1 - sstep(-0.22, 0.04, s)) - 0.015 * (1 - sstep(-0.02, 0.06, s))


def lake_col(h, wx, wy):
    n = noise.noise(Vector((wx * 7, wy * 7, 0)))
    if h > -0.004:
        return GRASS
    if h > -0.05:
        return GRASS.lerp(WET, sstep(-0.004, -0.04, h))
    if h > -0.13:
        return WET.lerp(SAND * (0.9 + 0.2 * n), sstep(-0.05, -0.11, h))
    return SAND.lerp(BED, sstep(-0.13, -0.3, h)) * (0.9 + 0.15 * n)


def build_lake():
    reset()
    gm = mat('Ground', 1.0)
    pm = mat('Matte', 0.85)
    objs = []
    res = 18
    for kind in ['full', 'outer', 'edgeA', 'edgeB', 'inner']:
        m = Mesh()
        grid = {}
        for i in range(res + 1):
            for j in range(res + 1):
                a, b = 0.5 * i / res, 0.5 * j / res
                h = lake_h(sdf_piece(kind, a, b))
                grid[i, j] = m.add_vert((a, -b, h), lake_col(h, a, b))
        for i in range(res):
            for j in range(res):
                m.f.append([grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]])
        o = m.build(f'lake_{kind}', gm)
        o['piece'] = kind
        objs.append(o)
    rnd = random.Random(5)
    # lily pads (with a slit, slightly cupped) and one with a water lily
    for v in range(3):
        m = Mesh()
        segs = 24
        c0 = m.add_vert((0, 0, 0.004), lin('#4f7f2f'))
        ring = []
        for k in range(segs + 1):
            a = 0.22 + (6.283 - 0.44) * k / segs
            r = 0.1 * (1 + 0.04 * math.sin(a * 7))
            col = lin('#5e9238') * (0.85 + 0.25 * rnd.random())
            ring.append(m.add_vert((math.cos(a) * r, math.sin(a) * r, 0.012), col))
        for k in range(segs):
            m.f.append([c0, ring[k], ring[k + 1]])
        if v == 2:
            for layer, (n, L, lift) in enumerate([(10, 0.045, 0.9), (8, 0.036, 1.4), (6, 0.026, 2.0)]):
                for k in range(n):
                    a = k * 6.283 / n + layer * 0.3
                    d = Vector((math.cos(a), math.sin(a), 0.35 * lift)).normalized()
                    strip(m, Vector((0, 0, 0.012)), d, Vector((0, 0, 1)), L,
                          lambda t: 0.012 * math.sin(math.pi * (0.2 + 0.8 * t)) ** 0.6, 1.5,
                          lambda t: lin('#f6eef0').lerp(lin('#f29bb8'), t * 0.8), segs=3, fold=0.4)
            bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.01)
            m.add_bm(bm, Matrix.Translation((0, 0, 0.022)), lambda co, n: lin('#f0c030'))
        o = m.build(f'lake_lily_{v}', pm)
        objs.append(o)
    # reeds / cattails clump
    for v in range(2):
        m = Mesh()
        for k in range(14):
            a = rnd.random() * 6.283; r = 0.07 * math.sqrt(rnd.random())
            base = Vector((math.cos(a) * r, math.sin(a) * r, -0.05))
            h = rnd.uniform(0.35, 0.65)
            d = Vector((rnd.uniform(-.25, .25), rnd.uniform(-.25, .25), 1)).normalized()
            up = d.orthogonal().normalized()
            strip(m, base, d, up, h, lambda t: 0.007 * (1 - t), rnd.uniform(-0.8, 0.8),
                  lambda t: lin('#6d8e3a').lerp(lin('#a7b46a'), t * 0.6), segs=5, fold=0.6)
            if k % 4 == 0:
                path, top = stem_path(rnd, h * 1.05, base)
                tube(m, path, 0.003, 0.002, lin('#6d8e3a'))
                tube(m, [top - Vector((0, 0, 0.09)), top - Vector((0, 0, 0.045)), top - Vector((0, 0, 0.005))], 0.011, 0.01, lin('#5b3b22'), sides=6)
        objs.append(m.build(f'lake_reed_{v}', pm))
    place_lib(objs, gap=1.2)
    # preview: auto-tiled lakes (rock hole in the middle of the 3x3)
    prev = new_coll('Preview_lakes')
    x0 = 0
    for (W, D) in [(1, 1), (2, 3), (3, 3), (4, 4)]:
        cells = {(i, j) for i in range(W) for j in range(D)}
        if W == 3 and D == 3:
            cells.discard((1, 1))
        for (i, j) in cells:
            for (ax, ay, bx, by) in [(1, 0, 0, 1), (0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0)]:
                A = (i + ax, j + ay) in cells; B = (i + bx, j + by) in cells; AB = (i + ax + bx, j + ay + by) in cells
                k = 'full' if (A and B and AB) else 'inner' if (A and B) else 'edgeA' if A else 'edgeB' if B else 'outer'
                o = bpy.data.objects.new(f'pv_{W}x{D}_{i}_{j}_{ax}{ay}', bpy.data.objects[f'lake_{k}'].data)
                o.matrix_world = Matrix(((ax, bx, 0, x0 + i + .5), (-ay, -by, 0, -(j + .5)), (0, 0, 1, 0), (0, 0, 0, 1)))
                prev.objects.link(o)
        bpy.ops.mesh.primitive_plane_add(size=1, location=(x0 + W / 2, -D / 2, -0.08))
        w = bpy.context.active_object; w.scale = (W, D, 1); w.name = f'pv_water_{W}x{D}'
        wm = bpy.data.materials.get('PreviewWater') or bpy.data.materials.new('PreviewWater')
        wm.use_nodes = True
        bs = wm.node_tree.nodes['Principled BSDF']
        bs.inputs['Base Color'].default_value = (0.05, 0.22, 0.26, 1); bs.inputs['Roughness'].default_value = 0.05
        bs.inputs['Alpha'].default_value = 0.8
        w.data.materials.append(wm)
        for c in w.users_collection:
            c.objects.unlink(w)
        prev.objects.link(w)
        x0 += W + 1.5
    export('lake', objs)


if __name__ == '__main__':
    atlas = make_leaf_atlas(os.path.join(OUT, 'tex', 'leaf_atlas.png'))
    for k in ('boulder', 'crag', 'stones'):
        build_rocks(k)
    build_bushes(atlas)
    build_flowers()
    build_ground()
    build_lake()
    print('DONE')
