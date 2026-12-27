"""Minimal binary FBX reader (versions 7100-7700): node tree, plus helpers to pull meshes, skin clusters, materials and the
scene graph out of it.  Only what the model importers need."""
import struct
import zlib

import numpy as np


class Node:
    __slots__ = ("name", "props", "children", "version")

    def __init__(self, name):
        self.name, self.props, self.children = name, [], []

    def find(self, name):
        return [c for c in self.children if c.name == name]

    def first(self, name):
        for c in self.children:
            if c.name == name:
                return c
        return None


def _prop(b, o):
    t = chr(b[o])
    o += 1
    if t in "YCFDIL":
        fmt, n = {"Y": ("<h", 2), "C": ("<?", 1), "F": ("<f", 4), "D": ("<d", 8), "I": ("<i", 4), "L": ("<q", 8)}[t]
        return struct.unpack_from(fmt, b, o)[0], o + n
    if t in "fdilb":
        cnt, enc, clen = struct.unpack_from("<III", b, o)
        o += 12
        raw = b[o:o + clen]
        if enc:
            raw = zlib.decompress(raw)
        dt = {"f": "<f4", "d": "<f8", "i": "<i4", "l": "<i8", "b": "u1"}[t]
        return np.frombuffer(raw, dt, cnt).copy(), o + clen
    if t in "SR":
        n = struct.unpack_from("<I", b, o)[0]
        raw = bytes(b[o + 4:o + 4 + n])
        return (raw.decode("utf8", "replace") if t == "S" else raw), o + 4 + n
    raise ValueError("bad FBX property type %r" % t)


def _node(b, o, ver):
    if ver >= 7500:
        end, np_, pl, nl = struct.unpack_from("<QQQB", b, o)
        o += 25
    else:
        end, np_, pl, nl = struct.unpack_from("<IIIB", b, o)
        o += 13
    if end == 0:
        return None, o
    nd = Node(bytes(b[o:o + nl]).decode("latin1"))
    o += nl
    for _ in range(np_):
        v, o = _prop(b, o)
        nd.props.append(v)
    sentinel = 25 if ver >= 7500 else 13
    while o < end:
        c, o = _node(b, o, ver)
        if c is None:
            break
        nd.children.append(c)
    return nd, end


def parse(data):
    if not data.startswith(b"Kaydara FBX Binary"):
        raise ValueError("not a binary FBX file (re-export as binary FBX)")
    ver = struct.unpack_from("<I", data, 23)[0]
    o = 27
    top = Node("")
    while o < len(data) - 32:
        n, o = _node(data, o, ver)
        if n is None:
            break
        top.children.append(n)
    top.version = ver
    return top


def _name(s):
    return s.split("\x00\x01")[0] if isinstance(s, str) else s


def dump(n, d=0, maxd=3, out=None):
    out = [] if out is None else out
    ps = []
    for p in n.props[:4]:
        ps.append(("<%s %d>" % (p.dtype, len(p))) if isinstance(p, np.ndarray) else repr(p)[:50])
    out.append("  " * d + n.name + " " + ", ".join(ps))
    if d < maxd:
        for c in n.children:
            dump(c, d + 1, maxd, out)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# scene helpers
def _p70(node, name):
    """Value of a Properties70 entry (first value) or None."""
    pr = node.first("Properties70")
    if pr is None:
        return None
    for p in pr.children:
        if p.props and p.props[0] == name:
            v = p.props[4:]
            return list(v) if len(v) > 1 else (v[0] if v else None)
    return None


def _euler_matrix(rx, ry, rz):
    """FBX default rotation order XYZ (degrees): R = Rz * Ry * Rx."""
    a, b, c = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def local_matrix(model):
    t = _p70(model, "Lcl Translation") or [0, 0, 0]
    r = _p70(model, "Lcl Rotation") or [0, 0, 0]
    s = _p70(model, "Lcl Scaling") or [1, 1, 1]
    pre = _p70(model, "PreRotation")
    M = np.eye(4)
    R = _euler_matrix(*r)
    if pre:
        R = _euler_matrix(*pre) @ R
    M[:3, :3] = R * np.array(s)[None, :]
    M[:3, 3] = t
    return M


class Scene:
    def __init__(self, data):
        self.root = parse(data)
        self.obj = {}
        for n in self.root.first("Objects").children:
            self.obj[int(n.props[0])] = n
        self.parent = {}
        self.conns = []
        for c in self.root.first("Connections").children:
            if c.name == "C":
                kind, a, b = c.props[0], int(c.props[1]), int(c.props[2])
                self.conns.append((kind, a, b, c.props[3] if len(c.props) > 3 else None))
                if kind == "OO" and a in self.obj and b in self.obj and self.obj[a].name == "Model":
                    self.parent[a] = b

    def children_of(self, oid, name=None):
        return [a for k, a, b, _ in self.conns if b == oid and k == "OO" and (name is None or self.obj[a].name == name)]

    def global_matrix(self, oid):
        M = np.eye(4)
        while oid in self.obj:
            M = local_matrix(self.obj[oid]) @ M
            oid = self.parent.get(oid)
            if oid is None:
                break
        return M

    def name(self, oid):
        return _name(self.obj[oid].props[1])

    def meshes(self):
        """-> list of dicts: name, pos (n,3) world space, tris (m,3) indices into pos (per-corner arrays below), normals/uv per corner,
        poly material index, material object ids."""
        out = []
        for mid, m in self.obj.items():
            if m.name != "Model" or m.props[2] != "Mesh":
                continue
            geo = next((a for a in self.children_of(mid, "Geometry")), None)
            if geo is None:
                continue
            g = self.obj[geo]
            V = g.first("Vertices").props[0].reshape(-1, 3)
            PI = g.first("PolygonVertexIndex").props[0]
            M = self.global_matrix(mid)
            W = (V @ M[:3, :3].T) + M[:3, 3]
            # polygons -> triangle fans; corners are positions in PI
            polys, cur = [], []
            for k, ix in enumerate(PI):
                if ix < 0:
                    cur.append(k)
                    polys.append(cur)
                    cur = []
                else:
                    cur.append(k)
            vidx = np.where(PI < 0, ~PI, PI)
            tris, tri_poly = [], []
            for pi_, pc in enumerate(polys):
                for j in range(1, len(pc) - 1):
                    tris.append((pc[0], pc[j], pc[j + 1]))
                    tri_poly.append(pi_)
            tris = np.array(tris, np.int64).reshape(-1, 3)
            tri_poly = np.array(tri_poly, np.int64)

            def layer(name, dname, iname):
                le = g.first(name)
                if le is None:
                    return None
                data = le.first(dname).props[0]
                mapping = le.first("MappingInformationType").props[0]
                ref = le.first("ReferenceInformationType").props[0]
                idx = le.first(iname).props[0] if le.first(iname) is not None else None
                return data, mapping, ref, idx

            def per_corner(L, comps):
                data, mapping, ref, idx = L
                data = data.reshape(-1, comps)
                if mapping == "ByPolygonVertex":
                    return data[idx] if ref == "IndexToDirect" else data[:len(PI)]
                if mapping == "ByVertice" or mapping == "ByVertex":
                    sel = idx[vidx] if ref == "IndexToDirect" else vidx
                    return data[sel] if ref == "IndexToDirect" else data[vidx]
                if mapping == "ByPolygon":
                    pol = np.zeros(len(PI), np.int64)
                    for pi_, pc in enumerate(polys):
                        pol[pc] = idx[pi_] if ref == "IndexToDirect" else pi_
                    return data[pol]
                raise ValueError("unsupported FBX mapping " + mapping)

            nrm = layer("LayerElementNormal", "Normals", "NormalsIndex")
            uvl = layer("LayerElementUV", "UV", "UVIndex")
            n_c = per_corner(nrm, 3) if nrm else None
            u_c = per_corner(uvl, 2) if uvl else None
            if n_c is not None:
                n_c = n_c @ np.linalg.inv(M[:3, :3]).T
                n_c /= np.maximum(np.linalg.norm(n_c, axis=1, keepdims=True), 1e-12)
            mat = g.first("LayerElementMaterial")
            polymat = np.zeros(len(polys), np.int64)
            if mat is not None:
                mp = mat.first("MappingInformationType").props[0]
                ids = mat.first("Materials").props[0] if mat.first("Materials") is not None else np.zeros(1, np.int64)
                polymat = ids if mp == "ByPolygon" else np.full(len(polys), ids[0], np.int64)
            mats = [a for a in self.children_of(mid, "Material")]
            out.append(dict(id=mid, name=self.name(mid), pos=W, vidx=vidx, tris=tris, tri_poly=tri_poly, normal=n_c, uv=u_c,
                            polymat=polymat, materials=mats, geo=geo))
        return out

    def material_textures(self, mat_id):
        """Texture file names attached to a material (by property name)."""
        out = {}
        for k, a, b, prop in self.conns:
            if b == mat_id and self.obj.get(a) is not None and self.obj[a].name == "Texture":
                t = self.obj[a]
                fn = t.first("RelativeFilename") or t.first("FileName")
                out[prop] = (fn.props[0] if fn is not None else _name(t.props[1])).replace("\\", "/").split("/")[-1]
        return out
