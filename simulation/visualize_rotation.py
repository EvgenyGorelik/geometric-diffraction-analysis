"""Plot a generated rotation frame in 3D reciprocal space."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.rotation_experiment import generate_hkl, load_hkl, reciprocal_basis


def frame_points(experiment, frame=0):
    """Return the lattice at the first sample and exact recorded sample positions."""
    experiment = Path(experiment)
    config = json.loads((experiment / 'config.json').read_text())
    frames = json.loads((experiment / 'frames.json').read_text())
    if frame < 0 or frame >= len(frames):
        raise ValueError(f'frame must be between 0 and {len(frames) - 1}')
    info = frames[frame]
    basis = reciprocal_basis(config)
    if config.get('hkl_file'):
        hkl, _ = load_hkl(config['hkl_file'], config.get('duplicate_policy', 'error'))
        hkl = hkl[np.linalg.norm(hkl @ basis, axis=1) <= 1 / config['resolution']]
    else:
        hkl = generate_hkl(basis, config['resolution'])
    axis = np.asarray(config['rotation_axis'], dtype=float)
    axis /= np.linalg.norm(axis)
    initial = Rotation.from_euler('xyz', config['initial_euler_deg'], degrees=True)

    def rotate(indices, angles):
        points = initial.apply(np.asarray(indices, dtype=float).reshape(-1, 3) @ basis)
        return Rotation.from_rotvec(np.deg2rad(angles)[..., None] * axis).apply(points)

    lattice = rotate(hkl, np.asarray(info['angle_deg']))
    with (experiment / f'frame_{frame:05d}.csv').open() as fp:
        records = list(csv.DictReader(fp))
    angles = np.array([float(row.get('angle_deg', info['angle_deg'])) for row in records])
    selected_hkl = np.array([[int(row[k]) for k in ('h', 'k', 'l')] for row in records]).reshape(-1, 3)
    selected = rotate(selected_hkl, angles) if len(records) else np.empty((0, 3))
    return lattice, selected, angles, info


def write_html(output, lattice, selected, angles, info):
    """Export an interactive Plotly scatter without requiring a Python plotting package."""
    traces = []
    for points, name, marker in (
        (lattice, 'Lattice at first sample', dict(size=2, color='#94a3b8', opacity=.18)),
        (selected, 'Recorded reflections', dict(size=4, color=angles.tolist(),
            colorscale='Viridis', opacity=1, colorbar=dict(title='Angle (°)'))),
    ):
        trace = dict(type='scatter3d', mode='markers', name=name, marker=marker,
                     x=points[:, 0].tolist(), y=points[:, 1].tolist(), z=points[:, 2].tolist())
        trace['hovertemplate'] = 'qx: %{x:.4f}<br>qy: %{y:.4f}<br>qz: %{z:.4f}'
        if name == 'Recorded reflections':
            trace['customdata'] = angles.tolist()
            trace['hovertemplate'] += '<br>Angle: %{customdata:.3f}°'
        trace['hovertemplate'] += '<extra>%{fullData.name}</extra>'
        traces.append(trace)
    extent = max(float(np.abs(lattice).max()) if lattice.size else 0,
                 float(np.abs(selected).max()) if selected.size else 0, .1)
    scene = dict(aspectmode='cube', **{key: dict(title=title, range=[-extent, extent])
                 for key, title in zip(('xaxis', 'yaxis', 'zaxis'), ('qx (Å⁻¹)', 'qy (Å⁻¹)', 'qz (Å⁻¹)'))})
    payload = json.dumps(dict(data=traces, layout=dict(scene=scene, margin=dict(l=0, r=0, b=0, t=50),
        title=f"Frame {info['frame']}: {info['angle_deg']:g}° (first sample)",
        legend=dict(x=0, y=1)))).replace('<', '\u003c')
    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D reciprocal-space visualization</title>
<style>body{margin:0;font:14px system-ui;background:#fff}header{padding:12px 20px}#plot{height:calc(100vh - 80px);min-height:400px}</style>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head>
<body><header>Drag to rotate · Scroll to zoom · Hover for coordinates · Click legend entries to toggle layers.<br>
Summed frames show the lattice at the first sample and recorded reflections at their actual sample angles.</header>
<div id="plot"></div><script id="plot-data" type="application/json">__PAYLOAD__</script>
<script>const plot = document.getElementById('plot');
if(typeof Plotly === 'undefined'){plot.textContent='Could not load Plotly. Connect to the internet and reload this file.';}
else{const figure=JSON.parse(document.getElementById('plot-data').textContent);
Plotly.newPlot(plot,figure.data,figure.layout,{responsive:true,scrollZoom:true,displaylogo:false});}</script></body></html>
"""
    Path(output).write_text(template.replace('__PAYLOAD__', payload), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path, help='Generated experiment directory')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--output', type=Path, help='PNG or HTML path; defaults to experiment/scatter_3d_FRAME.png')
    parser.add_argument('--html', action='store_true', help='Save an interactive HTML plot (loads Plotly from CDN)')
    parser.add_argument('--show', action='store_true', help='Open a rotatable Matplotlib window (requires a desktop backend)')
    args = parser.parse_args(argv)
    lattice, selected, angles, info = frame_points(args.experiment, args.frame)
    html_output = args.html or (args.output is not None and args.output.suffix.lower() == '.html')
    if html_output:
        output = args.output or args.experiment / f'scatter_3d_{args.frame:05d}.html'
        write_html(output, lattice, selected, angles, info)
        print(f'Saved {output}')
        return
    import matplotlib
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(*lattice.T, s=2, c='gray', alpha=.12, label='Lattice at first sample', rasterized=True)
    if len(selected):
        points = ax.scatter(*selected.T, c=angles, cmap='viridis', s=18,
                            label='Recorded reflections', depthshade=False)
        fig.colorbar(points, ax=ax, shrink=.6, pad=.1, label='Sample angle (degrees)')
    ax.scatter([0], [0], [0], c='black', marker='+', s=60)
    extent = max(float(np.abs(lattice).max()) if lattice.size else 0,
                 float(np.abs(selected).max()) if selected.size else 0, .1)
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-extent, extent)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel='qx (Å⁻¹)', ylabel='qy (Å⁻¹)', zlabel='qz (Å⁻¹)',
           title=f"Frame {args.frame}: {info['angle_deg']:g}° (first sample)")
    ax.legend(loc='upper left')
    output = args.output or args.experiment / f'scatter_3d_{args.frame:05d}.png'
    fig.savefig(output, dpi=160, bbox_inches='tight')
    print(f'Saved {output}')
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
