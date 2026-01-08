import { buildFluidSurfaceGrid, FluidSurfaceMeshSettings, resolveIsoLevel } from './grid';

type WorkerRequest = {
  requestId: number;
  positions: Float32Array;
  radius: number;
  settings: FluidSurfaceMeshSettings;
};

type WorkerResponse = {
  requestId: number;
  vertices: Float32Array | null;
};

const MARCHING_TETRAHEDRA = [
  [0, 5, 1, 6],
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
] as const;

const buildFluidSurfaceVertices = (
  positions: Float32Array,
  radius: number,
  settings: FluidSurfaceMeshSettings,
) => {
  const grid = buildFluidSurfaceGrid(positions, radius, settings);
  if (!grid) {
    return null;
  }
  const { minX, minY, minZ, cellSize, nx, ny, nz } = grid;

  const field = new Float32Array(nx * ny * nz);
  const invCell = 1 / cellSize;
  const influenceRadius = radius * settings.influenceRadiusMultiplier;
  const influenceRadiusSq = influenceRadius * influenceRadius;
  const range = Math.ceil(influenceRadius * invCell);

  const kernelRadius = Math.max(influenceRadius, 1e-6);
  const kernelRadiusSq = kernelRadius * kernelRadius;
  const poly6Constant = 315 / (64 * Math.PI * Math.pow(kernelRadius, 9));

  for (let i = 0; i < positions.length; i += 3) {
    const px = positions[i];
    const py = positions[i + 1];
    const pz = positions[i + 2];
    const gx = (px - minX) * invCell;
    const gy = (py - minY) * invCell;
    const gz = (pz - minZ) * invCell;
    const ix0 = Math.max(0, Math.floor(gx) - range);
    const iy0 = Math.max(0, Math.floor(gy) - range);
    const iz0 = Math.max(0, Math.floor(gz) - range);
    const ix1 = Math.min(nx - 1, Math.floor(gx) + range);
    const iy1 = Math.min(ny - 1, Math.floor(gy) + range);
    const iz1 = Math.min(nz - 1, Math.floor(gz) + range);

    for (let ix = ix0; ix <= ix1; ix++) {
      const dx = minX + ix * cellSize - px;
      const dxSq = dx * dx;
      for (let iy = iy0; iy <= iy1; iy++) {
        const dy = minY + iy * cellSize - py;
        const dySq = dy * dy;
        for (let iz = iz0; iz <= iz1; iz++) {
          const dz = minZ + iz * cellSize - pz;
          const distSq = dxSq + dySq + dz * dz;
          if (distSq > influenceRadiusSq) {
            continue;
          }
          const weight = poly6Constant * Math.pow(kernelRadiusSq - distSq, 3);
          const idx = (ix * ny + iy) * nz + iz;
          field[idx] += weight;
        }
      }
    }
  }

  const smoothFieldOnce = () => {
    const smoothed = new Float32Array(field.length);
    for (let x = 0; x < nx; x++) {
      for (let y = 0; y < ny; y++) {
        for (let z = 0; z < nz; z++) {
          let sum = 0;
          let count = 0;
          for (let dx = -1; dx <= 1; dx++) {
            const xi = x + dx;
            if (xi < 0 || xi >= nx) continue;
            for (let dy = -1; dy <= 1; dy++) {
              const yi = y + dy;
              if (yi < 0 || yi >= ny) continue;
              for (let dz = -1; dz <= 1; dz++) {
                const zi = z + dz;
                if (zi < 0 || zi >= nz) continue;
                const idx = (xi * ny + yi) * nz + zi;
                sum += field[idx];
                count += 1;
              }
            }
          }
          const index = (x * ny + y) * nz + z;
          smoothed[index] = count > 0 ? sum / count : field[index];
        }
      }
    }
    field.set(smoothed);
  };

  smoothFieldOnce();

  const isoLevel = resolveIsoLevel(field, settings);

  const vertices: number[] = [];
  const cornerValues = new Float32Array(8);
  const cornerPositions = Array.from({ length: 8 }, () => [0, 0, 0]);

  const interpolate = (
    p1: number[],
    p2: number[],
    valp1: number,
    valp2: number,
  ) => {
    const denom = valp2 - valp1;
    const mu = Math.abs(denom) < 1e-6 ? 0.5 : (isoLevel - valp1) / denom;
    return [
      p1[0] + mu * (p2[0] - p1[0]),
      p1[1] + mu * (p2[1] - p1[1]),
      p1[2] + mu * (p2[2] - p1[2]),
    ];
  };

  for (let x = 0; x < nx - 1; x++) {
    const x0 = minX + x * cellSize;
    const x1 = x0 + cellSize;
    for (let y = 0; y < ny - 1; y++) {
      const y0 = minY + y * cellSize;
      const y1 = y0 + cellSize;
      for (let z = 0; z < nz - 1; z++) {
        const z0 = minZ + z * cellSize;
        const z1 = z0 + cellSize;

        const base = (x * ny + y) * nz + z;
        cornerValues[0] = field[base];
        cornerValues[1] = field[base + ny * nz];
        cornerValues[2] = field[base + ny * nz + nz];
        cornerValues[3] = field[base + nz];
        cornerValues[4] = field[base + 1];
        cornerValues[5] = field[base + ny * nz + 1];
        cornerValues[6] = field[base + ny * nz + nz + 1];
        cornerValues[7] = field[base + nz + 1];

        cornerPositions[0][0] = x0; cornerPositions[0][1] = y0; cornerPositions[0][2] = z0;
        cornerPositions[1][0] = x1; cornerPositions[1][1] = y0; cornerPositions[1][2] = z0;
        cornerPositions[2][0] = x1; cornerPositions[2][1] = y1; cornerPositions[2][2] = z0;
        cornerPositions[3][0] = x0; cornerPositions[3][1] = y1; cornerPositions[3][2] = z0;
        cornerPositions[4][0] = x0; cornerPositions[4][1] = y0; cornerPositions[4][2] = z1;
        cornerPositions[5][0] = x1; cornerPositions[5][1] = y0; cornerPositions[5][2] = z1;
        cornerPositions[6][0] = x1; cornerPositions[6][1] = y1; cornerPositions[6][2] = z1;
        cornerPositions[7][0] = x0; cornerPositions[7][1] = y1; cornerPositions[7][2] = z1;

        for (const tetra of MARCHING_TETRAHEDRA) {
          const tetraValues = tetra.map((index) => cornerValues[index]);
          const inside = tetra.filter((_, index) => tetraValues[index] >= isoLevel);
          const outside = tetra.filter((_, index) => tetraValues[index] < isoLevel);

          if (inside.length === 0 || inside.length === 4) {
            continue;
          }

          if (inside.length === 1 || inside.length === 3) {
            const core = inside.length === 1 ? inside[0] : outside[0];
            const shell = inside.length === 1 ? outside : inside;
            const p1 = interpolate(
              cornerPositions[core],
              cornerPositions[shell[0]],
              cornerValues[core],
              cornerValues[shell[0]],
            );
            const p2 = interpolate(
              cornerPositions[core],
              cornerPositions[shell[1]],
              cornerValues[core],
              cornerValues[shell[1]],
            );
            const p3 = interpolate(
              cornerPositions[core],
              cornerPositions[shell[2]],
              cornerValues[core],
              cornerValues[shell[2]],
            );
            if (inside.length === 1) {
              vertices.push(
                p1[0], p1[1], p1[2],
                p2[0], p2[1], p2[2],
                p3[0], p3[1], p3[2],
              );
            } else {
              vertices.push(
                p1[0], p1[1], p1[2],
                p3[0], p3[1], p3[2],
                p2[0], p2[1], p2[2],
              );
            }
            continue;
          }

          if (inside.length === 2 && outside.length === 2) {
            const [i0, i1] = inside;
            const [o0, o1] = outside;
            const p1 = interpolate(
              cornerPositions[i0],
              cornerPositions[o0],
              cornerValues[i0],
              cornerValues[o0],
            );
            const p2 = interpolate(
              cornerPositions[i0],
              cornerPositions[o1],
              cornerValues[i0],
              cornerValues[o1],
            );
            const p3 = interpolate(
              cornerPositions[i1],
              cornerPositions[o0],
              cornerValues[i1],
              cornerValues[o0],
            );
            const p4 = interpolate(
              cornerPositions[i1],
              cornerPositions[o1],
              cornerValues[i1],
              cornerValues[o1],
            );
            vertices.push(
              p1[0], p1[1], p1[2],
              p2[0], p2[1], p2[2],
              p3[0], p3[1], p3[2],
            );
            vertices.push(
              p2[0], p2[1], p2[2],
              p4[0], p4[1], p4[2],
              p3[0], p3[1], p3[2],
            );
          }
        }
      }
    }
  }

  if (vertices.length === 0) {
    return null;
  }

  return new Float32Array(vertices);
};

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { requestId, positions, radius, settings } = event.data;
  const vertices = buildFluidSurfaceVertices(positions, radius, settings);
  const response: WorkerResponse = { requestId, vertices };
  if (vertices) {
    self.postMessage(response, [vertices.buffer]);
  } else {
    self.postMessage(response);
  }
};
