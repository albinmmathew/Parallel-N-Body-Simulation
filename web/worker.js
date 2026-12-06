// Web Worker: owns the WebSocket connection (unthrottled even in background tabs)
// and computes O(N^2) gravitational forces for [start, end).

const G_CONST = 6.67430e-11;
const SOFTENING_SQ = 1e8;

let ws = null;
let pendingMeta = null;

function computeStep(meta, buf) {
    const { step, n, start, end, dt } = meta;
    const cnt = end - start;
    const view = new Float32Array(buf);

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
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "step_done", step, compute_ms: computeMs }));
        ws.send(out.buffer);
    }
}

self.onmessage = function (e) {
    const msg = e.data;
    if (msg.type === "connect") {
        ws = new WebSocket(msg.wsUrl);
        ws.binaryType = "arraybuffer";

        ws.onopen = () => {
            ws.send(JSON.stringify({ type: "register", device: msg.deviceType }));
        };

        ws.onmessage = (event) => {
            if (typeof event.data === "string") {
                pendingMeta = JSON.parse(event.data);
            } else if (pendingMeta) {
                const meta = pendingMeta;
                pendingMeta = null;
                const buf = event.data;

                // Send a copy of positions to UI for 3D rendering
                const posCopy = buf.slice(0, meta.metrics.n * 3 * 4);
                self.postMessage({ type: "frame", meta, posBuffer: posCopy }, [posCopy]);

                if (meta.type === "step") {
                    computeStep(meta, buf);
                }
            }
        };
    } else if (msg.type === "control") {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify(msg.payload));
        }
    }
};
