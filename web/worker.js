// Web Worker: computes O(N^2) gravitational forces and Symplectic Euler
// updates for this device's assigned slice [start, end).

const G_CONST = 6.67430e-11;
const SOFTENING_SQ = 1e-10;

self.onmessage = function (e) {
    const { step, n, start, end, dt, buffer } = e.data;
    const cnt = end - start;
    const view = new Float32Array(buffer);

    const x = view.subarray(0, n);
    const y = view.subarray(n, 2 * n);
    const z = view.subarray(2 * n, 3 * n);
    const mass = view.subarray(3 * n, 4 * n);

    const vxIn = view.subarray(4 * n, 4 * n + cnt);
    const vyIn = view.subarray(4 * n + cnt, 4 * n + 2 * cnt);
    const vzIn = view.subarray(4 * n + 2 * cnt, 4 * n + 3 * cnt);

    const out = new Float32Array(6 * cnt);
    const xOut = out.subarray(0, cnt);
    const yOut = out.subarray(cnt, 2 * cnt);
    const zOut = out.subarray(2 * cnt, 3 * cnt);
    const vxOut = out.subarray(3 * cnt, 4 * cnt);
    const vyOut = out.subarray(4 * cnt, 5 * cnt);
    const vzOut = out.subarray(5 * cnt, 6 * cnt);

    const t0 = performance.now();

    for (let idx = 0; idx < cnt; idx++) {
        const i = start + idx;
        const xi = x[i];
        const yi = y[i];
        const zi = z[i];

        let fx = 0.0;
        let fy = 0.0;
        let fz = 0.0;

        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const dx = x[j] - xi;
            const dy = y[j] - yi;
            const dz = z[j] - zi;

            const distSq = dx * dx + dy * dy + dz * dz + SOFTENING_SQ;
            const invDist = 1.0 / Math.sqrt(distSq);
            const invDist3 = invDist * invDist * invDist;
            const accelMag = G_CONST * mass[j] * invDist3;

            fx += accelMag * dx;
            fy += accelMag * dy;
            fz += accelMag * dz;
        }

        const nvx = vxIn[idx] + fx * dt;
        const nvy = vyIn[idx] + fy * dt;
        const nvz = vzIn[idx] + fz * dt;

        vxOut[idx] = nvx;
        vyOut[idx] = nvy;
        vzOut[idx] = nvz;

        xOut[idx] = xi + nvx * dt;
        yOut[idx] = yi + nvy * dt;
        zOut[idx] = zi + nvz * dt;
    }

    const computeMs = performance.now() - t0;
    self.postMessage(
        { step, computeMs, outBuffer: out.buffer },
        [out.buffer]
    );
};
