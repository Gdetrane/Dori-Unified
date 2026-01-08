export type FluidSurfaceMeshSettings = {
  targetCells: number;
  adaptiveCells: boolean;
  maxGridPoints: number;
  influenceRadiusMultiplier: number;
  minCellSizeMultiplier: number;
  isoLevel: number;
  autoIsoLevel: boolean;
};

export type FluidSurfaceGridConfig = {
  minX: number;
  minY: number;
  minZ: number;
  cellSize: number;
  nx: number;
  ny: number;
  nz: number;
  particleCount: number;
};

export const buildFluidSurfaceGrid = (
  positions: Float32Array,
  radius: number,
  settings: FluidSurfaceMeshSettings,
): FluidSurfaceGridConfig | null => {
  if (!positions || positions.length < 9 || !Number.isFinite(radius) || radius <= 0) {
    return null;
  }

  const particleCount = Math.floor(positions.length / 3);
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
    return null;
  }

  const padding = radius * 2.5;
  minX -= padding;
  minY -= padding;
  minZ -= padding;
  maxX += padding;
  maxY += padding;
  maxZ += padding;

  const sizeX = maxX - minX;
  const sizeY = maxY - minY;
  const sizeZ = maxZ - minZ;
  const maxDimension = Math.max(sizeX, sizeY, sizeZ);
  if (!Number.isFinite(maxDimension) || maxDimension <= 0) {
    return null;
  }

  let targetCells = settings.targetCells;
  if (settings.adaptiveCells && particleCount > 0) {
    const densityBoost = Math.max(1, Math.sqrt(3000 / particleCount));
    targetCells = Math.min(Math.round(targetCells * densityBoost), settings.targetCells * 2);
  }
  const minCellSize = radius * settings.minCellSizeMultiplier;
  let cellSize = Math.max(minCellSize, maxDimension / targetCells);
  let nx = Math.max(2, Math.ceil(sizeX / cellSize) + 1);
  let ny = Math.max(2, Math.ceil(sizeY / cellSize) + 1);
  let nz = Math.max(2, Math.ceil(sizeZ / cellSize) + 1);
  const maxGridPoints = settings.maxGridPoints;
  while (nx * ny * nz > maxGridPoints) {
    cellSize *= 1.2;
    nx = Math.max(2, Math.ceil(sizeX / cellSize) + 1);
    ny = Math.max(2, Math.ceil(sizeY / cellSize) + 1);
    nz = Math.max(2, Math.ceil(sizeZ / cellSize) + 1);
  }

  return {
    minX,
    minY,
    minZ,
    cellSize,
    nx,
    ny,
    nz,
    particleCount,
  };
};

export const resolveIsoLevel = (
  field: Float32Array,
  settings: FluidSurfaceMeshSettings,
): number => {
  if (!settings.autoIsoLevel) {
    return Math.max(settings.isoLevel, 1e-6);
  }

  let totalDensity = 0;
  let totalSamples = 0;
  let maxDensity = 0;

  for (let i = 0; i < field.length; i++) {
    if (field[i] > 0) {
      totalDensity += field[i];
      totalSamples += 1;
      if (field[i] > maxDensity) {
        maxDensity = field[i];
      }
    }
  }

  const averageDensity = totalSamples > 0 ? totalDensity / totalSamples : 0;
  const autoIsoLevel = Math.max(
    Math.min(averageDensity * 0.7, maxDensity * 0.35),
    maxDensity * 0.08,
  );
  return Math.max(autoIsoLevel, 1e-6);
};
