"""Would a GPU (wgpu / WGSL) kernel speed up formrelax's dynamic relaxation?

Measures one dynamic relaxation iteration of a spring net (force from
every spring, leapfrog update) three ways at several sizes:

* numpy, float64, the way formrelax's LengthGoal and solver do it;
* a WGSL compute kernel (float32, WGSL has no float64), one node per
  invocation gathering its springs through a CSR list (no atomics),
  - "batched": 100 iterations per submit, no read back in between
    (an upper bound: kinetic damping needs the kinetic energy on the
    host after every iteration, which this skips);
  - "synced": one submit and a 4 byte read back per iteration (what
    kinetic damping needs, unless the whole reset logic moves to the GPU).

Run with a software adapter (Mesa lavapipe) like this:

    python3 -m venv .venv && .venv/bin/pip install numpy wgpu
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json .venv/bin/python bench/gpu_spring.py

Results are recorded in CLAUDE.md (Status, performance round).
"""

from __future__ import annotations

import time

import numpy as np

SHADER = """
struct Params { n: u32, dt: f32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read_write> xout: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read> indptr: array<u32>;
@group(0) @binding(4) var<storage, read> nbr: array<u32>;
@group(0) @binding(5) var<storage, read> rest: array<f32>;
@group(0) @binding(6) var<storage, read> invm: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    let xi = vec3<f32>(xin[3u * i], xin[3u * i + 1u], xin[3u * i + 2u]);
    var f = vec3<f32>(0.0, 0.0, 0.0);
    for (var e = indptr[i]; e < indptr[i + 1u]; e = e + 1u) {
        let j = nbr[e];
        let d = vec3<f32>(xin[3u * j], xin[3u * j + 1u], xin[3u * j + 2u]) - xi;
        let l = max(length(d), 1e-20);
        f = f + (l - rest[e]) / l * d;   // unit stiffness
    }
    f.z = f.z - 1e-3;                     // a small load
    let w = invm[i];                      // 0 for anchors
    let vi = vec3<f32>(v[3u * i], v[3u * i + 1u], v[3u * i + 2u]) + P.dt * w * f;
    v[3u * i] = vi.x; v[3u * i + 1u] = vi.y; v[3u * i + 2u] = vi.z;
    let xn = xi + P.dt * vi;
    xout[3u * i] = xn.x; xout[3u * i + 1u] = xn.y; xout[3u * i + 2u] = xn.z;
}
"""


def net(n):
    ij = np.arange(n * n).reshape(n, n)
    e = np.vstack([np.column_stack([ij[:, :-1].ravel(), ij[:, 1:].ravel()]),
                   np.column_stack([ij[:-1].ravel(), ij[1:].ravel()])])
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    x = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
    fixed = np.zeros(n * n, bool)
    fixed[np.concatenate([ij[0], ij[-1], ij[:, 0], ij[:, -1]])] = True
    return x, e, fixed


def numpy_iter_time(x, e, fixed, iters=200):
    """Per iteration time of the float64 numpy path (formrelax's LengthGoal + leapfrog)."""
    n = len(x)
    i, j = e[:, 0], e[:, 1]
    rest = 0.9 * np.linalg.norm(x[j] - x[i], axis=1)
    deg = np.bincount(e.ravel(), minlength=n)
    m = 2.0 * deg.astype(float)
    x = x.copy()
    v = np.zeros_like(x)
    free = ~fixed
    t0 = time.perf_counter()
    for _ in range(iters):
        d = x[j] - x[i]
        length = np.linalg.norm(d, axis=1)
        fv = ((length - rest) / length)[:, None] * d
        F = np.zeros_like(x)
        for c in range(3):
            F[:, c] += np.bincount(i, weights=fv[:, c], minlength=n) - np.bincount(j, weights=fv[:, c], minlength=n)
        F[:, 2] -= 1e-3
        S = np.bincount(i, weights=np.ones(len(i)), minlength=n) + np.bincount(j, weights=np.ones(len(j)), minlength=n)
        v[free] += F[free] / m[free, None]
        x[free] += v[free]
        ke = 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))  # kinetic damping needs this
        _ = ke, S
    return (time.perf_counter() - t0) / iters


def gpu_iter_time(device, x, e, fixed, iters=200, synced=False, batch=100):
    import wgpu

    n = len(x)
    both = np.vstack([e, e[:, ::-1]])
    order = np.lexsort((both[:, 1], both[:, 0]))
    both = both[order]
    indptr = np.searchsorted(both[:, 0], np.arange(n + 1)).astype(np.uint32)
    nbr = both[:, 1].astype(np.uint32)
    rest = (0.9 * np.linalg.norm(x[both[:, 1]] - x[both[:, 0]], axis=1)).astype(np.float32)
    deg = np.diff(indptr).astype(np.float32)
    invm = np.where(fixed, 0.0, 1.0 / (2.0 * np.maximum(deg, 1))).astype(np.float32)
    S = wgpu.BufferUsage.STORAGE
    C = wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
    bx = [device.create_buffer_with_data(data=x.astype(np.float32).ravel(), usage=S | C) for _ in range(2)]
    bv = device.create_buffer_with_data(data=np.zeros(3 * n, np.float32), usage=S | C)
    bip = device.create_buffer_with_data(data=indptr, usage=S)
    bnb = device.create_buffer_with_data(data=nbr, usage=S)
    brs = device.create_buffer_with_data(data=rest, usage=S)
    bim = device.create_buffer_with_data(data=invm, usage=S)
    params = np.array([n, 0, 0, 0], np.uint32)
    params[1] = np.array([1.0], np.float32).view(np.uint32)[0]
    bp = device.create_buffer_with_data(data=params, usage=wgpu.BufferUsage.UNIFORM)
    module = device.create_shader_module(code=SHADER)
    pipe = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
    groups = []
    for a in range(2):
        entries = [{"binding": 0, "resource": {"buffer": bx[a]}}, {"binding": 1, "resource": {"buffer": bx[1 - a]}},
                   {"binding": 2, "resource": {"buffer": bv}}, {"binding": 3, "resource": {"buffer": bip}},
                   {"binding": 4, "resource": {"buffer": bnb}}, {"binding": 5, "resource": {"buffer": brs}},
                   {"binding": 6, "resource": {"buffer": bim}}, {"binding": 7, "resource": {"buffer": bp}}]
        groups.append(device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries))
    wg = (n + 63) // 64

    def submit(k, start):
        enc = device.create_command_encoder()
        for s in range(k):
            p = enc.begin_compute_pass()
            p.set_pipeline(pipe)
            p.set_bind_group(0, groups[(start + s) % 2])
            p.dispatch_workgroups(wg)
            p.end()
        device.queue.submit([enc.finish()])

    submit(2, 0)
    device.queue.read_buffer(bv, size=4)  # warm up and wait
    t0 = time.perf_counter()
    done = 0
    while done < iters:
        k = 1 if synced else min(batch, iters - done)
        submit(k, done)
        done += k
        if synced:
            device.queue.read_buffer(bv, size=4)
    device.queue.read_buffer(bv, size=4)
    return (time.perf_counter() - t0) / iters


def main():
    import wgpu

    import os
    want = os.environ.get("FR_ADAPTER", "llvmpipe")  # substring of the adapter name
    adapters = [a for a in wgpu.gpu.enumerate_adapters_sync() if want.lower() in a.info["device"].lower()]
    if not adapters:
        raise SystemExit(f"no adapter matching {want!r}")
    adapter = adapters[0]
    info = adapter.info
    print(f"adapter: {info.get('device')} ({info.get('adapter_type')}, {info.get('backend_type')})")
    device = adapter.request_device_sync()
    print(f"{'nodes':>7} {'springs':>8} {'numpy f64':>11} {'gpu batched':>12} {'gpu synced':>11}   (time per iteration)")
    for n in (16, 32, 64, 128, 256):
        x, e, fixed = net(n)
        tn = numpy_iter_time(x, e, fixed, iters=max(20, 4000 // n))
        tb = gpu_iter_time(device, x, e, fixed, iters=400)
        ts = gpu_iter_time(device, x, e, fixed, iters=100, synced=True)
        print(f"{n * n:7d} {len(e):8d} {1e6 * tn:9.1f}us {1e6 * tb:10.1f}us {1e6 * ts:9.1f}us")


if __name__ == "__main__":
    main()
