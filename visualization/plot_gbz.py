"""Build the GBZ display mesh and render interpolated GBZ surfaces.

This is the single plotting entry point for root-count GBZ data.
Only accepted branch-mesh vertices are used. Interpolation is restricted to
the convex hull and declared nearest-vertex support radii; periodic copies
identify equivalent phase-domain edges. No fitted values or new GBZ
calculations are introduced.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import time
import sys

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'implementations' / 'gbz'))
sys.path.insert(0,str(ROOT))
from example_models import MODEL_IDS_2D
from reproduction_paths import gbz_dir
from gbz_rootcount import Polynomial, coefficients


def plot_surface(output, phase, mu, stem="figure8a", coordinate="x", height_limits=None,
                 opacity=0.90, contour_lines=True, projection="persp",
                 boundary_outline=False, contour_count=5, contour_width=1.15):
    """Render the interpolated display grid with the established GBZ styling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    from matplotlib.transforms import Bbox
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    finite=mu[np.isfinite(mu)]
    if not len(finite):raise ValueError('No finite GBZ display heights')
    if height_limits is None:
        lower=float(np.floor(min(finite.min(),-.01)*20)/20)
        upper=float(np.ceil(max(finite.max(),0)*20)/20)
        height_limits=(lower,upper)
    lower,upper=height_limits
    height_span=upper-lower
    cmap = LinearSegmentedColormap.from_list("LakeColors", [
        (0.293416, 0.0574044, 0.529412), (0.563821, 0.527565, 0.909499),
        (0.762631, 0.846998, 0.914031), (0.941176, 0.906538, 0.834043)], N=4096)
    render_phase = phase
    render_mu = mu
    phase_view_margin = 0.5 * float(phase[1] - phase[0])
    kx, ky = np.meshgrid(render_phase, render_phase, indexing="xy")
    vertices = np.stack((kx, ky, render_mu), axis=-1).reshape(-1, 3)
    n = len(render_phase)
    index = np.arange(n*n).reshape(n, n)
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, 1:].ravel(), index[1:, :-1].ravel()
    faces = np.concatenate((np.c_[a, b, c], np.c_[a, c, d]))
    triangles = vertices[faces]
    scale = .4*(2*np.pi)/height_span
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    valid_height=np.isfinite(render_mu)
    nearest=distance_transform_edt(~valid_height,return_distances=False,return_indices=True)
    lighting_height=render_mu[tuple(nearest)]
    dy, dx = np.gradient(lighting_height, render_phase, render_phase)
    normals = np.stack((-scale*dx, -scale*dy, np.ones_like(render_mu)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    normals=gaussian_filter(normals,sigma=(2.8,2.8,0),mode='nearest')
    normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-30)
    elev, azim = np.deg2rad([38.6, -50.16])
    right = np.array([-np.sin(azim), np.cos(azim), 0.])
    up = np.array([-np.sin(elev)*np.cos(azim), -np.sin(elev)*np.sin(azim), np.cos(elev)])
    eye = np.array([np.cos(elev)*np.cos(azim), np.cos(elev)*np.sin(azim), np.sin(elev)])
    screen_normals = normals @ np.array([right, up, eye]).T
    lights = np.array([[2., 0., 2.], [2., 2., 2.], [0., 2., 2.]])
    lights /= np.linalg.norm(lights, axis=1, keepdims=True)
    intensity = np.clip(.82+.06*np.maximum(screen_normals @ lights.T, 0).sum(axis=-1), 0, 1)
    rgba = cmap(Normalize(lower, upper)(render_mu))
    rgba[..., :3] *= intensity[..., None]
    rgba[..., 3] = opacity
    colors = rgba.reshape(-1, 4)[faces]
    valid = np.isfinite(triangles).all(axis=(1, 2))
    valid &= (triangles[:, :, 2] >= lower).all(axis=1)
    valid &= (triangles[:, :, 2] <= upper).all(axis=1)
    triangles, colors = triangles[valid], colors[valid]
    contour_levels = (np.linspace(np.nanmin(mu), np.nanmax(mu), contour_count + 2)[1:-1]
                      if contour_lines else [])
    z_locator = MaxNLocator(nbins=4)
    z_candidates = z_locator.tick_values(lower, upper)
    z_candidates = z_candidates[(z_candidates >= lower-1e-12)
                                & (z_candidates <= upper+1e-12)]
    # Keep the vertical ticks sparse: the lowest tick can collide in projection
    # with the 2π phase-axis label.
    z_ticks = np.linspace(z_candidates[0], z_candidates[-1], 3)[1:]
    with plt.rc_context({"font.family": "sans-serif", "mathtext.fontset": "dejavusans",
                         "font.size": 20, "axes.labelsize": 24,
                         "xtick.labelsize": 20, "ytick.labelsize": 20}):
        fig = plt.figure(figsize=(6.2, 4.7))
        ax = fig.add_subplot(projection="3d")
        ax.set_position([0.02, 0.02, 0.96, 0.96])
        artist = Poly3DCollection(
            triangles, facecolors=colors.mean(axis=1), edgecolors="none",
            linewidths=0, antialiased=True, zsort="average")
        artist.set_rasterized(True)
        artist.set_clip_on(False)
        ax.add_collection3d(artist, autolim=False)
        if contour_lines and len(contour_levels):
            contour_set = ax.contour(
                kx, ky, render_mu, levels=contour_levels, zdir="z",
                colors=[(0.16, 0.16, 0.18, 0.92)],
                linewidths=contour_width, antialiased=True, linestyles="solid")
            contour_set.set_clip_on(False)
        if boundary_outline:
            perimeter_x = np.concatenate((np.zeros(n), phase[1:],
                np.full(n-1, 2*np.pi), phase[-2:0:-1], [0.]))
            perimeter_y = np.concatenate((phase, np.full(n-1, 2*np.pi),
                phase[-2::-1], np.zeros(n-2), [0.]))
            perimeter_z = np.concatenate((mu[:, 0], mu[-1, 1:],
                mu[-2::-1, -1], mu[0, -2:0:-1], [mu[0, 0]]))
            ax.plot(perimeter_x, perimeter_y, perimeter_z,
                    color=(0.14, 0.14, 0.16, 0.98), linewidth=0.70,
                    antialiased=True, clip_on=False)
        ax.set(xlim=(-phase_view_margin, 2*np.pi+phase_view_margin),
               ylim=(-phase_view_margin, 2*np.pi+phase_view_margin), zlim=(lower, upper),
               xlabel=r"$k_x$", ylabel=r"$k_y$", zlabel=rf"$\mu_{coordinate}$",
               xticks=[0, np.pi, 2*np.pi], yticks=[0, np.pi, 2*np.pi],
               zticks=z_ticks)
        ax.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax.set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax.tick_params(axis="both", labelsize=20, pad=3)
        ax.tick_params(axis="z", labelsize=20, pad=3)
        ax.xaxis.labelpad=10
        ax.yaxis.labelpad=10
        ax.zaxis.labelpad=12
        ax.zaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.view_init(elev=38.6, azim=-50.16)
        ax.set_proj_type(projection)
        ax.set_box_aspect((1, 1, .4))
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_visible(False)
        fig.canvas.draw()
        labels = [(ax.xaxis.label, r"$k_x$"), (ax.yaxis.label, r"$k_y$"),
                  (ax.zaxis.label, rf"$\mu_{coordinate}$")]
        for artist_label, label_text in labels:
            bbox = artist_label.get_window_extent(fig.canvas.get_renderer())
            cx, cy = fig.transFigure.inverted().transform(
                ((bbox.x0+bbox.x1)/2, (bbox.y0+bbox.y1)/2))
            if artist_label is ax.zaxis.label:
                # Larger z tick labels need extra room before the upright
                # vertical-axis label.
                cx += 0.055
            artist_label.set_visible(False)
            fig.text(cx, cy, label_text, ha="center", va="center",
                     rotation=0, fontsize=24, family="sans-serif")
        # Trim excess whitespace above the 3D projection while retaining a
        # small safety margin around the surface. Tight-bbox extents include
        # the axis tick labels and the manually positioned axis labels.
        fig.canvas.draw()
        tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        save_bbox = Bbox.from_extents(
            tight_bbox.x0 - 0.04, tight_bbox.y0 - 0.05,
            tight_bbox.x1 + 0.04, tight_bbox.y1 - 0.15)
        # Keep text and axes vector in PDF; the densely tessellated surface is
        # rasterized by its Poly3DCollection setting, matching the PNG style.
        fig.savefig(output / f"{stem}.pdf", dpi=600,
                    bbox_inches=save_bbox, pad_inches=0)
        from io import BytesIO
        from PIL import Image
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=1200,
                    bbox_inches=save_bbox, pad_inches=0)
        buffer.seek(0)
        with Image.open(buffer) as high_res:
            target_size = (high_res.width // 2, high_res.height // 2)
            antialiased = high_res.resize(target_size, Image.Resampling.LANCZOS)
            antialiased.save(output / f"{stem}.png", dpi=(600, 600))
        plt.close(fig)


def _match_points(a, b, signs_a, signs_b):
    if not len(a) or not len(b):
        return {}
    distances = np.linalg.norm(
        (a[:, None, :] - b[None, :, :] + np.pi) % (2*np.pi) - np.pi, axis=-1)
    distances = np.where(signs_a[:, None] == signs_b[None, :], distances, 1e3)
    rows, cols = linear_sum_assignment(distances)
    return {int(i): int(j) for i, j in zip(rows, cols) if distances[i, j] < .30}


def _build_branch_mesh(data, rows, model):
    rows = [row for row in rows if row.get('accepted')]
    if len(rows) < 3:
        raise ValueError(f"Only {len(rows)} accepted GBZ energies; at least 3 are needed for a mesh")
    energy = np.array([complex(*row['energy']) for row in rows])
    mu = np.array([row['mu'] for row in rows], dtype=float)
    points = [np.asarray(row['points'], dtype=float).reshape(-1, 2) for row in rows]
    signs = []
    for e, m, p in zip(energy, mu, points):
        derivative = Polynomial(coefficients(e, model)).derivatives(m, p)
        signs.append(np.sign(np.imag(derivative[:, 0].conj()*derivative[:, 1])))

    triangulation = Delaunay(np.c_[energy.real, energy.imag])
    triangles, residuals = [], []
    rejected = Counter()
    correspondence_cache = {}

    def correspondence(i, j):
        if i > j:
            return {v: k for k, v in correspondence(j, i).items()}
        if (i, j) not in correspondence_cache:
            correspondence_cache[i, j] = _match_points(points[i], points[j], signs[i], signs[j])
        return correspondence_cache[i, j]

    for ids in triangulation.simplices:
        a, b, c = map(int, ids)
        mus = mu[ids]
        if np.max(np.ptp(mus, axis=0)) > .20:
            rejected['radius_jump'] += 1
            continue
        energies = energy[ids]
        if np.ptp(energies.real) > .15 or np.ptp(energies.imag) > .025:
            rejected['energy_gap'] += 1
            continue
        ab, bc, ac = correspondence(a, b), correspondence(b, c), correspondence(a, c)
        for ia, ib in ab.items():
            if ib not in bc or ia not in ac or bc[ib] != ac[ia]:
                continue
            phase_points = np.array([points[a][ia], points[b][ib], points[c][bc[ib]]])
            if np.any(np.ptp(phase_points, axis=0) > np.pi):
                rejected['phase_seam'] += 1
                continue
            center_energy = energies.mean()
            center_mu = mus.mean(axis=0)
            center_phase = phase_points.mean(axis=0)
            residual = float(abs(Polynomial(coefficients(center_energy, model)).value(
                center_mu, center_phase)))
            if residual > .01:
                rejected['midpoint_residual'] += 1
                continue
            triangles.append(np.c_[phase_points, mus])
            residuals.append(residual)
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 4)
    if not len(triangles):
        raise RuntimeError('GBZ branch matching produced no validated mesh triangles')
    np.savez_compressed(
        data / 'gbz_mesh.npz', triangles=triangles, energy=energy, mu=mu,
        phase_points=np.concatenate(points), offsets=np.r_[0, np.cumsum([len(p) for p in points])],
        triangle_midpoint_residual=residuals)
    return triangles, dict(
        model=model, accepted_energies=len(rows), phase_vertices=sum(map(len, points)),
        triangles=len(triangles), max_midpoint_characteristic_error=max(residuals),
        rejected_triangle_counts=dict(rejected), mesh_file='gbz_mesh.npz')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--model', choices=MODEL_IDS_2D)
    parser.add_argument('--support-radius', type=float, default=.425,
                        help='ordinary nearest accepted mesh-vertex distance in radians')
    parser.add_argument('--corner-radius', type=float, default=.65,
                        help='expanded support allowed only near periodic phase corners')
    parser.add_argument('--grid-size', type=int, default=450)
    parser.add_argument('--interpolation', choices=('linear', 'limited-cubic'), default='linear')
    parser.add_argument('--projection', choices=('persp', 'ortho'), default='persp')
    parser.add_argument('--branch-mesh', action='store_true',
                        help='use validated branch triangles wherever they cover the display grid')
    parser.add_argument('--boundary-outline', action='store_true',
                        help='draw a subtle line along the periodic phase-domain perimeter')
    args = parser.parse_args()
    if args.data_dir is None and args.model is None:
        parser.error('provide --model to use canonical results or pass --data-dir')
    custom_display=(args.grid_size!=450 or args.interpolation!='linear'
                    or args.projection!='persp' or args.support_radius!=.425
                    or args.corner_radius!=.65 or args.branch_mesh
                    or args.boundary_outline)
    if args.data_dir is None and custom_display:
        parser.error('custom display settings require --data-dir to preserve canonical plots')
    if not (0 < args.support_radius < args.corner_radius < 1) or args.grid_size < 20:
        parser.error('require 0 < support radius < corner radius < 1 and grid size at least 20')

    start = time.perf_counter()
    data = args.data_dir.resolve() if args.data_dir else gbz_dir(args.model)
    source_summary = data / 'gbz_summary.json'
    model = args.model or json.loads(source_summary.read_text()).get('model')
    if model not in MODEL_IDS_2D:
        raise ValueError(f'Could not identify a supported 2D model from {source_summary}')
    meta = json.loads(source_summary.read_text())
    rows = [json.loads(line) for line in (data / 'gbz_cases.jsonl').read_text().splitlines()]
    if meta.get('model') != model:
        raise ValueError(f"GBZ data is for {meta.get('model')}, not {model}")
    branch_triangles, mesh_summary = _build_branch_mesh(data, rows, model)
    (data / 'gbz_mesh_summary.json').write_text(json.dumps(mesh_summary, indent=2) + '\n')
    vertices = branch_triangles.reshape(-1, 4)

    # Match the established renderer's branch-mesh vertex selection: the mesh
    # already encodes which root points passed branch matching and midpoint
    # checks. Periodically tile enough of that mesh to cover the domain corners.
    xy = np.round(vertices[:, :2], 10)
    xy, first = np.unique(xy, axis=0, return_index=True)
    heights = vertices[first, 2:]
    margin = args.corner_radius + .10
    tiled_xy, tiled_heights = [], []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            q = xy + 2*np.pi*np.array([i, j])
            keep = np.all((q >= -margin) & (q <= 2*np.pi + margin), axis=1)
            tiled_xy.append(q[keep])
            tiled_heights.append(heights[keep])
    points = np.concatenate(tiled_xy)
    values = np.concatenate(tiled_heights)

    phase = np.linspace(0, 2*np.pi, args.grid_size)
    x, y = np.meshgrid(phase, phase, indexing='xy')
    nearest = cKDTree(points).query(np.c_[x.ravel(), y.ravel()])[0].reshape(x.shape)
    # The phase domain is a torus. Expand the interpolation support only in a
    # small neighborhood of its four equivalent display corners; elsewhere
    # retain the tighter support used by the earlier plots.
    corner_distance = np.hypot(np.minimum(x, 2*np.pi-x),
                               np.minimum(y, 2*np.pi-y))
    corner_patch = corner_distance <= args.corner_radius
    supported = ((nearest <= args.support_radius)
                 | (corner_patch & (nearest <= args.corner_radius)))
    grids = []
    for axis in range(2):
        grid = np.asarray(LinearNDInterpolator(points, values[:, axis])(x, y))
        grid[~supported | ~np.isfinite(grid)] = np.nan
        grids.append(grid)

    branch_mesh_used = 0
    branch_mesh_adjustment = []
    if args.branch_mesh:
        # Evaluate only inside the already-validated phase projections of the
        # source mesh triangles. For gaps, retain the ordinary scattered
        # interpolation (subject to the same support mask/corner patch).
        tiled_triangles = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                shifted = branch_triangles.copy()
                shifted[:, :, :2] += 2*np.pi*np.array([i, j])
                intersects = np.all((shifted[:, :, :2].max(axis=1) >= 0)
                                    & (shifted[:, :, :2].min(axis=1) <= 2*np.pi), axis=1)
                tiled_triangles.append(shifted[intersects])
        bt = np.concatenate(tiled_triangles)
        centers = bt[:, :, :2].mean(axis=1)
        tree = cKDTree(centers)
        query = np.c_[x.ravel(), y.ravel()]
        base = np.stack(grids, axis=-1).reshape(-1, 2)
        chosen = np.full((len(query), 2), np.nan)
        covered = np.zeros(len(query), dtype=bool)
        for first_q in range(0, len(query), 8000):
            q = query[first_q:first_q+8000]
            _, near = tree.query(q, k=12)
            candidates = bt[near]
            a, b, c = candidates[:, :, 0, :2], candidates[:, :, 1, :2], candidates[:, :, 2, :2]
            v0, v1, v2 = b-a, c-a, q[:, None, :]-a
            den = v0[:, :, 0]*v1[:, :, 1]-v1[:, :, 0]*v0[:, :, 1]
            valid_den = np.abs(den) > 1e-15
            w1 = np.zeros_like(den); w2 = np.zeros_like(den)
            w1[valid_den] = ((v2[:, :, 0]*v1[:, :, 1]-v1[:, :, 0]*v2[:, :, 1])[valid_den]
                             / den[valid_den])
            w2[valid_den] = ((v0[:, :, 0]*v2[:, :, 1]-v2[:, :, 0]*v0[:, :, 1])[valid_den]
                             / den[valid_den])
            inside = (valid_den & (w1 >= -1e-9) & (w2 >= -1e-9)
                      & (w1+w2 <= 1+1e-9))
            w0 = 1-w1-w2
            heights_tri = candidates[:, :, :, 2:]
            vals_tri = (w0[:, :, None]*heights_tri[:, :, 0]
                        + w1[:, :, None]*heights_tri[:, :, 1]
                        + w2[:, :, None]*heights_tri[:, :, 2])
            base_chunk = base[first_q:first_q+len(q)]
            scale = np.array([.65, .2])
            score = np.linalg.norm((vals_tri-base_chunk[:, None, :])/scale, axis=2)
            score[~inside] = np.inf
            best = np.argmin(score, axis=1)
            has = np.isfinite(score[np.arange(len(q)), best])
            rows = np.flatnonzero(has)
            chosen[first_q+rows] = vals_tri[rows, best[rows]]
            covered[first_q+rows] = True
        branch_mesh_used = int(covered.sum())
        for axis in range(2):
            common = covered & np.isfinite(base).all(axis=1)
            branch_mesh_adjustment.append(dict(
                median=float(np.median(np.abs(chosen[common, axis]-base[common, axis]))),
                p99=float(np.quantile(np.abs(chosen[common, axis]-base[common, axis]), .99)),
                maximum=float(np.max(np.abs(chosen[common, axis]-base[common, axis])))))
            mask = common
            flat = grids[axis].ravel()
            flat[mask] = chosen[mask, axis]
            grids[axis] = flat.reshape(x.shape)

    if args.data_dir is None:
        plot_output = gbz_dir(model).parents[1]
    else:
        plot_output = data
    plot_output.mkdir(parents=True, exist_ok=True)
    cubic_local_clips = []
    for axis_index, (axis, grid) in enumerate(zip(('x', 'y'), grids)):
        if args.interpolation == 'limited-cubic':
            # A generic local-range limiter prevents the cubic interpolant from
            # inventing extrema beyond the three data values of its containing
            # Delaunay simplex. Original sample heights remain interpolatory.
            linear = LinearNDInterpolator(points, values[:, 0 if axis == 'x' else 1])
            simplices = linear.tri.find_simplex(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
            valid_simplex = simplices >= 0
            local = linear.tri.simplices[np.maximum(simplices, 0)]
            component = 0 if axis == 'x' else 1
            local_values = values[local, component]
            lower = local_values.min(axis=-1)
            upper = local_values.max(axis=-1)
            raw = np.asarray(CloughTocher2DInterpolator(points, values[:, component])(x, y))
            clipped = np.clip(raw, lower, upper)
            clipped[~valid_simplex | ~supported] = np.nan
            cubic_local_clips.append(int(np.sum(np.isfinite(raw) & (np.abs(raw-clipped) > 1e-12))))
            grid = clipped
            grids[axis_index] = grid
        plot_surface(plot_output, phase, grid,
                     stem=f'{model}_root_count_mu_{axis}', coordinate=axis,
                     opacity=1.0, contour_lines=True, contour_count=11,
                     contour_width=1.2, projection=args.projection,
                     boundary_outline=True)
    np.savez_compressed(data / 'display_grids.npz',
                        phase=phase, mu_x=grids[0], mu_y=grids[1],
                        nearest_vertex_distance=nearest,
                        corner_support_mask=corner_patch)

    corners = np.array([[0, 0], [0, 2*np.pi],
                        [2*np.pi, 0], [2*np.pi, 2*np.pi]])
    corner_support = cKDTree(points).query(corners)[0]
    corner_values = []
    for axis in range(2):
        corner_values.append(np.asarray(
            LinearNDInterpolator(points, values[:, axis])(corners)).tolist())

    # Periodic-edge consistency on the rendered uniform grid.
    edge_mismatch = []
    for grid in grids:
        edge_mismatch.append(dict(
            kx=float(np.nanmax(np.abs(grid[:, 0] - grid[:, -1]))),
            ky=float(np.nanmax(np.abs(grid[0, :] - grid[-1, :])))))

    result = dict(
        model=meta['model'], source='accepted branch-mesh vertices in gbz_mesh.npz',
        interpolation=('linear scattered interpolation' if args.interpolation == 'linear'
                       else 'Clough-Tocher cubic, clipped to containing-simplex vertex range'),
        branch_mesh_values_used=branch_mesh_used,
        branch_mesh_vs_scattered_abs_adjustment=branch_mesh_adjustment,
        local_cubic_clip_counts=cubic_local_clips,
        surface_opacity=1.0, contour_lines=True, contour_levels=11,
        contour_linewidth_points=1.2, periodic_edge_bleed=False,
        phase_view_margin_radians=float(phase[1]-phase[0])/2,
        z_axis_position='original camera-selected edge',
        axes_artist_clipping=False,
        projection=args.projection,
        boundary_outline=args.boundary_outline,
        periodic_copies=True, extrapolation=False, height_smoothing=False,
        grid_size=args.grid_size, support_radius_radians=args.support_radius,
        expanded_corner_radius_radians=args.corner_radius,
        source_vertices=int(len(xy)), finite_display_pixels=[int(np.isfinite(g).sum()) for g in grids],
        pixels_using_expanded_corner_support=int(np.sum(corner_patch & (nearest > args.support_radius) & supported)),
        corner_nearest_vertex_distances_radians=corner_support.tolist(),
        interpolated_corner_heights=corner_values,
        periodic_edge_max_abs_mismatch=edge_mismatch,
        output_directory=str(plot_output),
        note=('Interpolation-only display copy. Ordinary interpolation support '
              'is retained except within the periodic corner patch, where the '
              'declared expanded support fills the corners. Values outside the '
              'accepted mesh convex hull or distance limits remain blank.'),
        seconds=time.perf_counter()-start)
    result['boundary_outline'] = True
    result['boundary_outline_linewidth_points'] = 0.70
    result['boundary_outline_clip_on'] = False
    result['axis_labels_upright'] = True
    result['surface_render_supersampling_factor'] = 2
    result['surface_height_filtering'] = False
    result['surface_lighting_normal_sigma_grid_cells'] = 2.8
    result['surface_lighting_ambient'] = 0.82
    result['surface_lighting_directional_gain'] = 0.06
    result['tick_label_fontsize_points'] = 20
    result['axis_label_fontsize_points'] = 24
    result['vertical_axis_tick_count'] = 2
    (data / 'render_summary.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
