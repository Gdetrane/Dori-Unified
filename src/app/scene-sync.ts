import { numParticlesMax } from '@dori/core';
import {
  addVec3,
  applyKeyframesToShape,
  eulerToQuaternion,
  multiplyQuaternions,
  normalizeQuaternion,
  quaternionConjugate,
  quaternionToEuler,
  rotateVectorByQuaternion,
  sampleKeyframeTrack,
  transformPoint,
} from './keyframe-utils';
import { DEFAULT_REST_DENSITY, KERNEL_RADIUS_TO_PARTICLE_SPACING, fluidParticleStructSize, RigidBodySeed, ScenePhase } from '@dori/core';
import type { SceneShapeSnapshot } from './scene-editor';
import type { Vec3 } from './keyframe-utils';

export const SCENE_DOMAIN_MARGIN = 0.0;
export const DEFAULT_RIGID_SURFACE_SHRINK = 0.2;
export const DEFAULT_RIGID_SURFACE_DENSITY = 0.9;

interface FluidDomainSize {
  halfWidth: number;
  halfHeight: number;
  halfDepth: number;
}

export interface SceneDomainState {
  halfSize: [number, number, number];
  size: [number, number, number];
  center: [number, number, number];
}

const EPSILON = 1e-3;
const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max);
const rayDirection: Vec3 = [1, 0, 0];
const zeroVelocity: Vec3 = [0, 0, 0];
const defaultInletVelocity: Vec3 = [0, 0, -1];
const sanitizeVelocity = (velocity?: Vec3): Vec3 => {
  const source = velocity ?? zeroVelocity;
  const [x = 0, y = 0, z = 0] = source;
  return [Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0, Number.isFinite(z) ? z : 0];
};

const editorToSimulationVec3 = ([x, y, z]: Vec3): Vec3 => [x, y, z];

const editorToSimulationBounds = (bounds: { min: Vec3; max: Vec3 }) => ({
  min: editorToSimulationVec3(bounds.min),
  max: editorToSimulationVec3(bounds.max),
});

export function shapeTriangles(shape: SceneShapeSnapshot): Float32Array | null {
  if (!shape.triangles) return null;
  if (shape.triangles instanceof Float32Array) {
    return shape.triangles;
  }
  return new Float32Array(shape.triangles);
}

function subtract(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot(a: Vec3, b: Vec3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function rayIntersectsTriangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) {
  const edge1 = subtract(b, a);
  const edge2 = subtract(c, a);
  const h = cross(dir, edge2);
  const det = dot(edge1, h);
  if (Math.abs(det) < EPSILON) {
    return null;
  }
  const invDet = 1 / det;
  const s = subtract(origin, a);
  const u = dot(s, h) * invDet;
  if (u < 0 || u > 1) {
    return null;
  }
  const q = cross(s, edge1);
  const v = dot(dir, q) * invDet;
  if (v < 0 || u + v > 1) {
    return null;
  }
  const t = dot(edge2, q) * invDet;
  return t > EPSILON ? t : null;
}

const IS_POINT_INSIDE_MESH_RAYS: Vec3[] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1]
];

function isPointInsideMesh(point: Vec3, triangles: Float32Array) {
  let insideCount = 0;
  const rays = [IS_POINT_INSIDE_MESH_RAYS[0], IS_POINT_INSIDE_MESH_RAYS[1], IS_POINT_INSIDE_MESH_RAYS[2]];

  for (const rayDir of rays) {
    let intersections = 0;
    for (let i = 0; i < triangles.length; i += 9) {
      const a: Vec3 = [triangles[i + 0], triangles[i + 1], triangles[i + 2]];
      const b: Vec3 = [triangles[i + 3], triangles[i + 4], triangles[i + 5]];
      const c: Vec3 = [triangles[i + 6], triangles[i + 7], triangles[i + 8]];
      const hit = rayIntersectsTriangle(point, rayDir, a, b, c);
      if (hit !== null && hit >= 0) {
        intersections += 1;
      }
    }
    if (intersections % 2 === 1) {
      insideCount++;
    }
  }

  return insideCount >= 2;
}
function triangleArea(a: Vec3, b: Vec3, c: Vec3): number {
  const ab: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const ac: Vec3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const cr = cross(ab, ac);
  return 0.5 * Math.hypot(cr[0], cr[1], cr[2]);
}

type TriangleInfo = {
  a: Vec3;
  b: Vec3;
  c: Vec3;
  area: number;
  normal: Vec3;
};

type CoplanarGroup = {
  normal: Vec3;
  reference: Vec3;
  triangles: number[];
  area: number;
};

function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  if (length < EPSILON) return [0, 0, 0];
  return [v[0] / length, v[1] / length, v[2] / length];
}

function distanceToPlane(point: Vec3, reference: Vec3, normal: Vec3) {
  return dot(subtract(point, reference), normal);
}

function buildCoplanarGroups(triangles: TriangleInfo[], tolerance = 1e-3): CoplanarGroup[] {
  const groups: CoplanarGroup[] = [];

  for (let i = 0; i < triangles.length; i++) {
    const tri = triangles[i];
    let group = groups.find((candidate) => {
      const normalAlignment = dot(candidate.normal, tri.normal);
      if (normalAlignment < 1 - tolerance) return false;

      const da = Math.abs(distanceToPlane(tri.a, candidate.reference, candidate.normal));
      const db = Math.abs(distanceToPlane(tri.b, candidate.reference, candidate.normal));
      const dc = Math.abs(distanceToPlane(tri.c, candidate.reference, candidate.normal));
      return da < tolerance && db < tolerance && dc < tolerance;
    });

    if (!group) {
      group = {
        normal: tri.normal,
        reference: tri.a,
        triangles: [],
        area: 0,
      };
      groups.push(group);
    }

    group.triangles.push(i);
    group.area += tri.area;
  }

  return groups;
}

function barycentric2D(p: [number, number], a: [number, number], b: [number, number], c: [number, number]) {
  const v0x = b[0] - a[0];
  const v0y = b[1] - a[1];
  const v1x = c[0] - a[0];
  const v1y = c[1] - a[1];
  const v2x = p[0] - a[0];
  const v2y = p[1] - a[1];

  const den = v0x * v1y - v1x * v0y;
  if (Math.abs(den) < EPSILON) {
    return null;
  }

  const invDen = 1 / den;
  const b1 = (v2x * v1y - v1x * v2y) * invDen;
  const b2 = (v0x * v2y - v2x * v0y) * invDen;
  const b3 = 1 - b1 - b2;
  return [b1, b2, b3] as const;
}

function buildPlaneBasis(normal: Vec3): { tangent: Vec3; bitangent: Vec3 } {
  const up: Vec3 = Math.abs(normal[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const tangent = normalize(cross(up, normal));
  const bitangent = cross(normal, tangent);
  return { tangent, bitangent };
}

function sampleCoplanarGroupSurface(
  group: CoplanarGroup,
  triangles: TriangleInfo[],
  count: number,
  maxParticles: number,
  seed = 0,
  shrinkTowardsCentroid = DEFAULT_RIGID_SURFACE_SHRINK,
): Vec3[] {
  const points: Vec3[] = [];
  if (count <= 0 || maxParticles <= 0) return points;

  const { tangent, bitangent } = buildPlaneBasis(group.normal);
  const projectedTriangles = group.triangles.map((index) => {
    const tri = triangles[index];
    const p0: [number, number] = [dot(tri.a, tangent), dot(tri.a, bitangent)];
    const p1: [number, number] = [dot(tri.b, tangent), dot(tri.b, bitangent)];
    const p2: [number, number] = [dot(tri.c, tangent), dot(tri.c, bitangent)];
    return { index, p0, p1, p2, tri };
  });

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const proj of projectedTriangles) {
    const xs = [proj.p0[0], proj.p1[0], proj.p2[0]];
    const ys = [proj.p0[1], proj.p1[1], proj.p2[1]];
    minX = Math.min(minX, ...xs);
    minY = Math.min(minY, ...ys);
    maxX = Math.max(maxX, ...xs);
    maxY = Math.max(maxY, ...ys);
  }

  const width = maxX - minX;
  const height = maxY - minY;
  if (width < EPSILON || height < EPSILON) {
    return points;
  }

  const shrink = Math.min(Math.max(shrinkTowardsCentroid, 0), 0.99);
  const oneThird = 1 / 3;
  const maxAttempts = count * 30;

  for (let attempt = 0; attempt < maxAttempts && points.length < Math.min(count, maxParticles); attempt++) {
    const u = (attempt + 0.5) / count;
    const v = radicalInverseVdC((attempt + seed) >>> 0);
    const px = minX + width * u;
    const py = minY + height * v;

    for (const proj of projectedTriangles) {
      const barycentric = barycentric2D([px, py], proj.p0, proj.p1, proj.p2);
      if (!barycentric) continue;

      let [b1, b2, b3] = barycentric;
      const inside = b1 >= -EPSILON && b2 >= -EPSILON && b3 >= -EPSILON;
      if (!inside) continue;

      b1 = b1 * (1 - shrink) + oneThird * shrink;
      b2 = b2 * (1 - shrink) + oneThird * shrink;
      b3 = b3 * (1 - shrink) + oneThird * shrink;

      const { a, b, c } = proj.tri;
      const worldX = a[0] * b1 + b[0] * b2 + c[0] * b3;
      const worldY = a[1] * b1 + b[1] * b2 + c[1] * b3;
      const worldZ = a[2] * b1 + b[2] * b2 + c[2] * b3;

      points.push([worldX, worldY, worldZ]);
      break;
    }
  }

  return points.slice(0, Math.min(count, maxParticles));
}

export const resolveInletVelocity = (shape: SceneShapeSnapshot | { inletVelocity?: Vec3; isInlet?: boolean }): Vec3 => {
  const source = shape.isInlet ? (shape.inletVelocity ?? defaultInletVelocity) : zeroVelocity;
  const [x, y, z] = source;
  return [Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0, Number.isFinite(z) ? z : 0];
};
function radicalInverseVdC(bits: number): number {
  bits = (bits << 16) | (bits >>> 16);
  bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >>> 1);
  bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >>> 2);
  bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >>> 4);
  bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >>> 8);
  return bits * 2.3283064365386963e-10;
}
function sampleTriangleSurfaceWithCount(
  a: Vec3,
  b: Vec3,
  c: Vec3,
  count: number,
  maxParticles: number,
  seed = 0,
  shrinkTowardsCentroid = DEFAULT_RIGID_SURFACE_SHRINK,
): Vec3[] {
  const points: Vec3[] = [];
  if (count <= 0 || maxParticles <= 0) return points;

  for (let k = 0; k < count; k++) {
    const idx = k + seed * 73856093;
    const u = (k + 0.5) / count;
    const v = radicalInverseVdC(idx >>> 0);

    const r1 = u;
    const r2 = v;
    const sqrtR1 = Math.sqrt(r1);
    let b1 = 1 - sqrtR1;
    let b2 = r2 * sqrtR1;
    let b3 = 1 - b1 - b2;
    const oneThird = 1 / 3;
    const shrink = Math.min(Math.max(shrinkTowardsCentroid, 0), 0.99);
    b1 = b1 * (1 - shrink) + oneThird * shrink;
    b2 = b2 * (1 - shrink) + oneThird * shrink;
    b3 = b3 * (1 - shrink) + oneThird * shrink;

    const px = a[0] * b1 + b[0] * b2 + c[0] * b3;
    const py = a[1] * b1 + b[1] * b2 + c[1] * b3;
    const pz = a[2] * b1 + b[2] * b2 + c[2] * b3;

    points.push([px, py, pz]);
    if (points.length >= maxParticles) {
      break;
    }
  }

  return points;
}

function sampleMeshSurfaceByArea(
  triangles: Float32Array,
  spacing: number,
  maxParticles: number,
  options: { surfaceDensityFactor?: number; shrinkTowardsCentroid?: number },
): Vec3[] {
  const result: Vec3[] = [];
  if (triangles.length < 9 || spacing <= 0 || maxParticles <= 0) {
    return result;
  }

  const surfaceDensityFactor = Math.max(options.surfaceDensityFactor ?? DEFAULT_RIGID_SURFACE_DENSITY, 0);
  const shrinkTowardsCentroid = options.shrinkTowardsCentroid ?? DEFAULT_RIGID_SURFACE_SHRINK;

  const triangleCount = triangles.length / 9;
  const triangleInfos: TriangleInfo[] = [];
  let totalArea = 0;

  for (let t = 0; t < triangleCount; t++) {
    const i = t * 9;
    const a: Vec3 = [triangles[i + 0], triangles[i + 1], triangles[i + 2]];
    const b: Vec3 = [triangles[i + 3], triangles[i + 4], triangles[i + 5]];
    const c: Vec3 = [triangles[i + 6], triangles[i + 7], triangles[i + 8]];
    const area = triangleArea(a, b, c);
    if (area <= EPSILON) {
      continue;
    }
    const normal = normalize(cross(subtract(b, a), subtract(c, a)));
    triangleInfos.push({ a, b, c, area, normal });
    totalArea += area;
  }

  if (totalArea <= EPSILON) {
    return result;
  }
  const desiredTotal =
    Math.max(1, Math.round((totalArea / (spacing * spacing)) * surfaceDensityFactor));
  const targetTotal = Math.min(desiredTotal, maxParticles);

  if (targetTotal <= 0) {
    return result;
  }

  const groups = buildCoplanarGroups(triangleInfos);
  const groupCounts = new Uint32Array(groups.length);
  let accumulatedFraction = 0;
  let assignedTotal = 0;

  for (let g = 0; g < groups.length; g++) {
    const share = (groups[g].area / totalArea) * targetTotal;
    const raw = share + accumulatedFraction;
    const count = Math.floor(raw);
    accumulatedFraction = raw - count;

    groupCounts[g] = count;
    assignedTotal += count;
  }

  if (assignedTotal < targetTotal) {
    const deficit = targetTotal - assignedTotal;
    const indices = Array.from({ length: groups.length }, (_, idx) => idx);
    indices.sort((a, b) => groups[b].area - groups[a].area);

    for (let k = 0; k < deficit && k < groups.length; k++) {
      groupCounts[indices[k]] += 1;
    }
  }

  for (let g = 0; g < groups.length; g++) {
    const count = groupCounts[g];
    if (count === 0) continue;
    const remaining = maxParticles - result.length;
    if (remaining <= 0) break;

    const group = groups[g];
    const shouldSampleAsGroup = group.triangles.length > 1;

    const points = shouldSampleAsGroup
      ? sampleCoplanarGroupSurface(group, triangleInfos, count, remaining, g, shrinkTowardsCentroid)
      : sampleTriangleSurfaceWithCount(
        triangleInfos[group.triangles[0]].a,
        triangleInfos[group.triangles[0]].b,
        triangleInfos[group.triangles[0]].c,
        count,
        remaining,
        group.triangles[0],
        shrinkTowardsCentroid,
      );

    for (let p = 0; p < points.length && result.length < maxParticles; p++) {
      result.push(points[p]);
    }
  }

  return result;
}

function voxelizeMeshSurface(
  triangles: Float32Array,
  voxelSize: number,
  maxParticles: number,
): Vec3[] {
  const result: Vec3[] = [];
  if (triangles.length < 9 || voxelSize <= 0 || maxParticles <= 0) {
    return result;
  }

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < triangles.length; i += 3) {
    const x = triangles[i + 0];
    const y = triangles[i + 1];
    const z = triangles[i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      continue;
    }
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
    maxZ = Math.max(maxZ, z);
  }

  if (!Number.isFinite(minX) || !Number.isFinite(minY) || !Number.isFinite(minZ)) {
    return result;
  }

  const offset: Vec3 = [minX, minY, minZ];
  let occupied = new Set<string>();

  const addOccupancy = (x: number, y: number, z: number) => {
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return;
    }
    const ix = Math.floor((x - offset[0]) / voxelSize);
    const iy = Math.floor((y - offset[1]) / voxelSize);
    const iz = Math.floor((z - offset[2]) / voxelSize);
    occupied.add(`${ix},${iy},${iz}`);
  };

  const addEdgeSamples = (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
  ) => {
    const dx = bx - ax;
    const dy = by - ay;
    const dz = bz - az;
    const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
    const steps = Math.max(1, Math.ceil(length / (voxelSize * 0.65)));
    for (let step = 1; step < steps; step++) {
      const t = step / steps;
      addOccupancy(ax + dx * t, ay + dy * t, az + dz * t);
    }
  };

  const addTriangleSamples = (
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    cx: number,
    cy: number,
    cz: number,
  ) => {
    addOccupancy(ax, ay, az);
    addOccupancy(bx, by, bz);
    addOccupancy(cx, cy, cz);

    const centroidX = (ax + bx + cx) / 3;
    const centroidY = (ay + by + cy) / 3;
    const centroidZ = (az + bz + cz) / 3;
    addOccupancy(centroidX, centroidY, centroidZ);

    addEdgeSamples(ax, ay, az, bx, by, bz);
    addEdgeSamples(bx, by, bz, cx, cy, cz);
    addEdgeSamples(cx, cy, cz, ax, ay, az);

    const abx = bx - ax;
    const aby = by - ay;
    const abz = bz - az;
    const acx = cx - ax;
    const acy = cy - ay;
    const acz = cz - az;
    const crossX = aby * acz - abz * acy;
    const crossY = abz * acx - abx * acz;
    const crossZ = abx * acy - aby * acx;
    const area = 0.5 * Math.sqrt(crossX * crossX + crossY * crossY + crossZ * crossZ);
    if (area <= EPSILON || !Number.isFinite(area)) {
      return;
    }

    const targetSampleSpacing = voxelSize * 0.75;
    const samples = Math.max(1, Math.ceil(area / (targetSampleSpacing * targetSampleSpacing)));
    const gridResolution = Math.max(1, Math.ceil(Math.sqrt(samples)));

    for (let i = 0; i <= gridResolution; i++) {
      for (let j = 0; j <= gridResolution - i; j++) {
        const u = i / gridResolution;
        const v = j / gridResolution;
        const w = 1 - u - v;
        const px = ax * u + bx * v + cx * w;
        const py = ay * u + by * v + cy * w;
        const pz = az * u + bz * v + cz * w;
        addOccupancy(px, py, pz);
      }
    }
  };

  for (let i = 0; i < triangles.length; i += 9) {
    addTriangleSamples(
      triangles[i + 0],
      triangles[i + 1],
      triangles[i + 2],
      triangles[i + 3],
      triangles[i + 4],
      triangles[i + 5],
      triangles[i + 6],
      triangles[i + 7],
      triangles[i + 8],
    );
  }

  if (occupied.size > maxParticles) {
    const keys = Array.from(occupied);
    const keepEvery = Math.ceil(keys.length / maxParticles);
    occupied = new Set(keys.filter((_, index) => index % keepEvery === 0));
  }

  occupied.forEach((key) => {
    const [ix, iy, iz] = key.split(',').map((v) => parseInt(v, 10));
    result.push([
      offset[0] + ix * voxelSize,
      offset[1] + iy * voxelSize,
      offset[2] + iz * voxelSize,
    ]);
  });

  return result;
}

function voxelizeMeshVolume(
  triangles: Float32Array,
  minBounds: Vec3,
  maxBounds: Vec3,
  voxelSize: number,
  domain: FluidDomainSize,
  domainMargin: number,
  maxParticles: number,
  jitter?: (value: number, halfExtent: number) => number,
  onProgress?: (count: number) => boolean
): Vec3[] {
  const result: Vec3[] = [];
  if (voxelSize <= 0 || maxParticles <= 0 || !triangles || triangles.length < 9) {
    return result;
  }
  let localCounter = 0;
  if (voxelSize <= 0 || maxParticles <= 0 || !triangles || triangles.length < 9) {
    return result;
  }

  for (let y = minBounds[1]; y <= maxBounds[1] + EPSILON && result.length < maxParticles; y += voxelSize) {
    const yCenter = clampToCenteredDomain(Math.min(y + voxelSize * 0.5, maxBounds[1]), domain.halfHeight, domainMargin);
    const yValue = jitter ? jitter(yCenter, domain.halfHeight) : yCenter;
    for (let x = minBounds[0]; x <= maxBounds[0] + EPSILON && result.length < maxParticles; x += voxelSize) {
      const xCenter = clampToCenteredDomain(Math.min(x + voxelSize * 0.5, maxBounds[0]), domain.halfWidth, domainMargin);
      const xValue = jitter ? jitter(xCenter, domain.halfWidth) : xCenter;
      for (let z = minBounds[2]; z <= maxBounds[2] + EPSILON && result.length < maxParticles; z += voxelSize) {
        const zCenter = clampToCenteredDomain(Math.min(z + voxelSize * 0.5, maxBounds[2]), domain.halfDepth, domainMargin);
        const zValue = jitter ? jitter(zCenter, domain.halfDepth) : zCenter;
        const candidate: Vec3 = [xValue, yValue, zValue];

        if (!isPointInsideMesh(candidate, triangles)) {
          continue;
        }

        if (onProgress) {
          localCounter++;
          if (localCounter % 1000 === 0) {
            if (!onProgress(localCounter)) return result;
          }
        }
        result.push(candidate);
      }
    }
  }

  return result;
}


function clampToCenteredDomain(value: number, halfExtent: number, margin: number) {
  if (halfExtent <= margin) {
    return 0;
  }
  return clamp(value, -halfExtent + margin, halfExtent - margin);
}

function mapFluidPosition(
  position: [number, number, number],
  domain: FluidDomainSize,
  domainCenter: [number, number, number],
  margin: number,
): [number, number, number] {
  const x = position[0] - domainCenter[0];
  const y = position[1] - domainCenter[1];
  const z = position[2] - domainCenter[2];

  return [
    clampToCenteredDomain(x, domain.halfWidth, margin),
    clampToCenteredDomain(y, domain.halfHeight, margin),
    clampToCenteredDomain(z, domain.halfDepth, margin),
  ];
}

function mapFluidBounds(
  bounds: { min: [number, number, number]; max: [number, number, number] },
  domain: FluidDomainSize,
  domainCenter: [number, number, number],
  margin: number,
): [[number, number, number], [number, number, number]] {
  const min = mapFluidPosition(bounds.min, domain, domainCenter, margin);
  const max = mapFluidPosition(bounds.max, domain, domainCenter, margin);

  return [
    [
      Math.min(min[0], max[0]),
      Math.min(min[1], max[1]),
      Math.min(min[2], max[2]),
    ],
    [
      Math.max(min[0], max[0]),
      Math.max(min[1], max[1]),
      Math.max(min[2], max[2]),
    ],
  ];
}

function resolveSphereRadius(shape: SceneShapeSnapshot): number {
  const radius = shape.radius;
  if (radius !== undefined) {
    return radius;
  }

  const width = shape.bounds.max[0] - shape.bounds.min[0];
  const height = shape.bounds.max[1] - shape.bounds.min[1];
  const depth = shape.bounds.max[2] - shape.bounds.min[2];
  const maxExtent = Math.max(width, height, depth) * 0.5;
  return maxExtent;
}

export interface ShapeVolume {
  id: number;
  phase: ScenePhase;
  primitive: SceneShapeSnapshot['primitive'];
  min: Vec3;
  max: Vec3;
  center: Vec3;
  radiusSquared: number;
  triangles: Float32Array | null;
}

function mapTriangles(
  triangles: Float32Array,
  domain: FluidDomainSize,
  domainCenter: Vec3,
  domainMargin: number,
) {
  const mapped = new Float32Array(triangles.length);
  for (let i = 0; i < triangles.length; i += 3) {
    const [x, y, z] = mapFluidPosition(
      [triangles[i], triangles[i + 1], triangles[i + 2]],
      domain,
      domainCenter,
      domainMargin,
    );
    mapped[i + 0] = x;
    mapped[i + 1] = y;
    mapped[i + 2] = z;
  }
  return mapped;
}

function buildRigidBodiesFromVolumes(
  shapesInSimulation: SceneShapeSnapshot[],
  volumeById: Map<number, ShapeVolume>,
  domain: FluidDomainSize,
  particleSpacing: number,
  domainMargin: number,
  rigidLimit: number,
  rigidSurfaceDensity: number,
  rigidSurfaceShrink: number,
  rigidDensity: number,
  onProgress?: (count: number) => boolean
): { rigidBodies: RigidBodySeed[]; rigidParticlesUsed: number } {
  const rigidBodies: RigidBodySeed[] = [];
  let rigidParticlesUsed = 0;

  rigidShapeLoop: for (const shape of shapesInSimulation.filter((shape) => shape.phase === 'rigid')) {
    const volume = volumeById.get(shape.id);
    if (!volume) {
      continue;
    }

    const remainingForThisShape = Math.max(0, rigidLimit - rigidParticlesUsed);
    if (remainingForThisShape <= 0) {
      break rigidShapeLoop;
    }

    const [minBounds, maxBounds] = [volume.min, volume.max];
    const center = volume.center;
    const radiusSquared = volume.radiusSquared;
    const triangles = volume.triangles;

    const particles: Array<[number, number, number]> = [];
    const rotation = shape.rotation;
    const orientation: [number, number, number, number] | undefined = shape.orientation
      ? normalizeQuaternion([
        shape.orientation[0],
        shape.orientation[1],
        shape.orientation[2],
        shape.orientation[3],
      ])
      : rotation
        ? normalizeQuaternion(eulerToQuaternion(rotation[0], rotation[1], rotation[2]))
        : undefined;

    const isSphere = shape.primitive === 'sphere';
    const hasMesh = Boolean(triangles && triangles.length > 0);

    if (hasMesh) {
      const voxelSamples = voxelizeMeshSurface(triangles!, particleSpacing, remainingForThisShape);

      for (const p of voxelSamples) {
        particles.push([p[0], p[1], p[2]]);
        if (particles.length + rigidParticlesUsed >= rigidLimit) {
          break rigidShapeLoop;
        }
        if (onProgress && (particles.length + rigidParticlesUsed) % 1000 === 0) {
          if (!onProgress(particles.length)) break rigidShapeLoop;
        }
      }
    } else {
      for (let y = minBounds[1]; y <= maxBounds[1] + EPSILON; y += particleSpacing) {
        const yValue = clampToCenteredDomain(Math.min(y, maxBounds[1]), domain.halfHeight, domainMargin);
        for (let x = minBounds[0]; x <= maxBounds[0] + EPSILON; x += particleSpacing) {
          const xValue = clampToCenteredDomain(Math.min(x, maxBounds[0]), domain.halfWidth, domainMargin);
          for (let z = minBounds[2]; z <= maxBounds[2] + EPSILON; z += particleSpacing) {
            const zValue = clampToCenteredDomain(Math.min(z, maxBounds[2]), domain.halfDepth, domainMargin);

            if (isSphere) {
              const dx = xValue - center[0];
              const dy = yValue - center[1];
              const dz = zValue - center[2];
              if (dx * dx + dy * dy + dz * dz > radiusSquared) {
                continue;
              }
            }

            if (triangles && !isPointInsideMesh([xValue, yValue, zValue], triangles)) {
              continue;
            }

            particles.push([xValue, yValue, zValue]);
            if (particles.length + rigidParticlesUsed >= rigidLimit) {
              break rigidShapeLoop;
            }
            if (onProgress && (particles.length + rigidParticlesUsed) % 1000 === 0) {
              if (!onProgress(particles.length)) break rigidShapeLoop;
            }
          }
        }
      }
    }

    if (!hasMesh && orientation && particles.length > 0) {
      for (let i = 0; i < particles.length; i++) {
        const [px, py, pz] = particles[i];
        const rotated = rotateVectorByQuaternion([
          px - center[0],
          py - center[1],
          pz - center[2],
        ], orientation);
        particles[i][0] = rotated[0] + center[0];
        particles[i][1] = rotated[1] + center[1];
        particles[i][2] = rotated[2] + center[2];
      }
    }

    if (particles.length > 0 && particles.length + rigidParticlesUsed <= rigidLimit) {
      rigidBodies.push({
        id: shape.id,
        phase: shape.phase,
        particlePositions: particles,
        center: [center[0], center[1], center[2]],
        motion: shape.rigidMotion === 'fixed' ? 'fixed' : 'dynamic',
        orientation,
        initialVelocity: sanitizeVelocity(shape.initialVelocity as Vec3 | undefined),
        density: Math.max(shape.rigidDensity ?? rigidDensity, 0),
      });
      rigidParticlesUsed += particles.length;
    }
  }

  return { rigidBodies, rigidParticlesUsed };
}

export function buildRigidBodiesForFrame(
  shapes: SceneShapeSnapshot[],
  domainState: SceneDomainState,
  particleSpacing: number,
  domainMargin: number,
  samplingOverrides?: { rigidSurfaceShrink?: number; rigidSurfaceDensity?: number; rigidDensity?: number },
  frameIndex = 0,
  limit = numParticlesMax,
  checkLimit?: (count: number) => boolean
): { rigidBodies: RigidBodySeed[]; shapeVolumes: ShapeVolume[] } {
  if (particleSpacing <= 0 || !Number.isFinite(particleSpacing)) {
    return { rigidBodies: [], shapeVolumes: [] };
  }

  const rigidSurfaceShrink = Math.min(
    Math.max(samplingOverrides?.rigidSurfaceShrink ?? DEFAULT_RIGID_SURFACE_SHRINK, 0),
    0.99,
  );
  const rigidSurfaceDensity = Math.max(samplingOverrides?.rigidSurfaceDensity ?? DEFAULT_RIGID_SURFACE_DENSITY, 0);
  const rigidDensity = Math.max(samplingOverrides?.rigidDensity ?? DEFAULT_REST_DENSITY, 0);

  const domain: FluidDomainSize = {
    halfWidth: domainState.halfSize[0],
    halfHeight: domainState.halfSize[1],
    halfDepth: domainState.halfSize[2],
  };

  const shapesForFrame = shapes.map((shape) => applyKeyframesToShape(shape, frameIndex));
  const shapesInSimulation: SceneShapeSnapshot[] = shapesForFrame.map((shape) => ({
    ...shape,
    position: editorToSimulationVec3(shape.position),
    bounds: editorToSimulationBounds(shape.bounds),
  }));
  const shapeVolumes = shapesInSimulation.map((shape) => buildShapeVolume(shape, domain, domainState.center, domainMargin));
  const volumeById = new Map<number, ShapeVolume>(shapeVolumes.map((volume) => [volume.id, volume]));
  const rigidLimit = Math.max(0, limit);
  const { rigidBodies } = buildRigidBodiesFromVolumes(
    shapesInSimulation,
    volumeById,
    domain,
    particleSpacing,
    domainMargin,
    rigidLimit,
    rigidSurfaceDensity,
    rigidSurfaceShrink,
    rigidDensity,
    checkLimit
  );

  return { rigidBodies, shapeVolumes };
}

function buildShapeVolume(
  shape: SceneShapeSnapshot,
  domain: FluidDomainSize,
  domainCenter: Vec3,
  domainMargin: number,
): ShapeVolume {
  const [minBounds, maxBounds] = mapFluidBounds(shape.bounds, domain, domainCenter, domainMargin);
  const center = mapFluidPosition(shape.position, domain, domainCenter, domainMargin);
  const radiusSquared = shape.primitive === 'sphere'
    ? Math.pow(resolveSphereRadius(shape), 2)
    : 0;
  const triangleData = shape.triangles ? shapeTriangles(shape) : null;
  const triangles = triangleData ? mapTriangles(triangleData, domain, domainCenter, domainMargin) : null;

  return {
    id: shape.id,
    phase: shape.phase,
    primitive: shape.primitive,
    min: minBounds,
    max: maxBounds,
    center,
    radiusSquared,
    triangles,
  };
}

export function isPointInsideVolume(point: Vec3, volume: ShapeVolume) {
  if (
    point[0] < volume.min[0] - EPSILON || point[0] > volume.max[0] + EPSILON ||
    point[1] < volume.min[1] - EPSILON || point[1] > volume.max[1] + EPSILON ||
    point[2] < volume.min[2] - EPSILON || point[2] > volume.max[2] + EPSILON
  ) {
    return false;
  }

  if (volume.primitive === 'sphere') {
    const dx = point[0] - volume.center[0];
    const dy = point[1] - volume.center[1];
    const dz = point[2] - volume.center[2];
    return dx * dx + dy * dy + dz * dz <= volume.radiusSquared;
  }

  if (volume.triangles) {
    return isPointInsideMesh(point, volume.triangles);
  }

  return true;
}

export interface FluidSimulationData {
  particleData: ArrayBuffer;
  numParticles: number;
}



export interface ScenePhaseData {
  fluid: FluidSimulationData | null;
  dem: FluidSimulationData | null;
  rigidBodies: RigidBodySeed[];
  totalParticles: number;
  domain: SceneDomainState;
  particleSpacing: number;
  particleRadius: number;
  particleDiameter: number;
  domainFromShape: boolean;
  shapeVolumes: ShapeVolume[];
  domainMargin: number;
  shapesInSimulation: SceneShapeSnapshot[];
}

export function buildScenePhaseParticles(
  shapes: SceneShapeSnapshot[],
  initBoxSize: number[],
  sceneResolution = 50,
  samplingOverrides?: { rigidSurfaceShrink?: number; rigidSurfaceDensity?: number; rigidDensity?: number },
  frameIndex = 0,
  checkLimit?: (count: number) => boolean
): ScenePhaseData {
  if (!initBoxSize || initBoxSize.length < 3) {
    return {
      fluid: null,
      dem: null,
      rigidBodies: [],
      totalParticles: 0,
      domain: {
        halfSize: [1, 1, 1],
        size: [2, 2, 2],
        center: [0, 0, 0],
      },
      particleSpacing: 0,
      particleRadius: 0,
      particleDiameter: 0,
      domainFromShape: false,
      shapeVolumes: [],
      domainMargin: 0,
      shapesInSimulation: [],
    };
  }

  const rigidSurfaceShrink = Math.min(
    Math.max(samplingOverrides?.rigidSurfaceShrink ?? DEFAULT_RIGID_SURFACE_SHRINK, 0),
    0.99,
  );
  const rigidSurfaceDensity = Math.max(samplingOverrides?.rigidSurfaceDensity ?? DEFAULT_RIGID_SURFACE_DENSITY, 0);
  const rigidDensity = Math.max(samplingOverrides?.rigidDensity ?? DEFAULT_REST_DENSITY, 0);

  const shapesForFrame = shapes.map((shape) => applyKeyframesToShape(shape, frameIndex));
  const shapesInSimulation: SceneShapeSnapshot[] = shapesForFrame.map((shape) => ({
    ...shape,
    position: editorToSimulationVec3(shape.position),
    bounds: editorToSimulationBounds(shape.bounds),
  }));
  const hasRigidShapes = shapesInSimulation.some((shape) => shape.phase === 'rigid');

  const domainShape = shapesInSimulation.find((shape) => shape.phase === 'domain');
  const domainFromShape = Boolean(domainShape);
  const fallbackHalfSize: [number, number, number] = [
    initBoxSize[0] * 0.5,
    initBoxSize[1] * 0.5,
    initBoxSize[2] * 0.5,
  ];
  const domainState: SceneDomainState = domainShape
    ? {
      halfSize: [
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[0] - domainShape.bounds.min[0]) * 0.5),
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[1] - domainShape.bounds.min[1]) * 0.5),
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[2] - domainShape.bounds.min[2]) * 0.5),
      ],
      size: [
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[0] - domainShape.bounds.min[0])),
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[1] - domainShape.bounds.min[1])),
        Math.max(SCENE_DOMAIN_MARGIN + EPSILON, (domainShape.bounds.max[2] - domainShape.bounds.min[2])),
      ],
      center: [
        ((domainShape.bounds.max[0] + domainShape.bounds.min[0]) * 0.5),
        ((domainShape.bounds.max[1] + domainShape.bounds.min[1]) * 0.5),
        ((domainShape.bounds.max[2] + domainShape.bounds.min[2]) * 0.5),
      ],
    }
    : {
      halfSize: fallbackHalfSize,
      size: [fallbackHalfSize[0] * 2, fallbackHalfSize[1] * 2, fallbackHalfSize[2] * 2],
      center: [0, 0, 0],
    };

  const domain: FluidDomainSize = {
    halfWidth: domainState.halfSize[0],
    halfHeight: domainState.halfSize[1],
    halfDepth: domainState.halfSize[2],
  };

  const domainSize: Vec3 = [
    domainState.size[0],
    domainState.size[1],
    domainState.size[2],
  ];
  const resolution = Math.max(1, Math.floor(sceneResolution));
  const largestDomainSize = Math.max(...domainSize, EPSILON);
  const gridSize = largestDomainSize / resolution;
  const particleRadius = Number((gridSize / 4).toFixed(4));
  const particleSpacing = gridSize;
  const domainMargin = 0;
  const particleDiameter = Number((particleRadius * 2).toFixed(4));
  const demJitterRange = Math.max(particleSpacing * 0.25, 0);

  const shapeVolumes = shapesInSimulation.map((shape) => buildShapeVolume(shape, domain, domainState.center, domainMargin));
  const volumeById = new Map<number, ShapeVolume>(shapeVolumes.map((volume) => [volume.id, volume]));
  const exclusionVolumes = shapeVolumes.filter((volume) => volume.phase === 'dem');

  const fluidParticles: Array<{ position: Vec3; velocity: Vec3 }> = [];
  const demParticles: Array<{ position: Vec3; velocity: Vec3 }> = [];
  const limit = numParticlesMax;

  const fluidShapes = shapesInSimulation.filter((shape) => shape.phase === 'fluid');
  shapeLoop: for (const shape of fluidShapes) {
    if (shape.isInlet) continue
    const volume = volumeById.get(shape.id);
    if (!volume) {
      continue;
    }
    const inletVelocity = resolveInletVelocity(shape);
    const [minBounds, maxBounds] = [volume.min, volume.max];
    const center = volume.center;
    const radiusSquared = volume.radiusSquared;
    const triangles = volume.triangles;
    const hasMesh = shape.primitive === 'mesh' && Boolean(triangles && triangles.length > 0);

    if (hasMesh) {
      const voxelPoints = voxelizeMeshVolume(
        triangles!,
        minBounds,
        maxBounds,
        particleSpacing,
        domain,
        domainMargin,
        limit - fluidParticles.length,
        undefined,
        checkLimit ? (count) => checkLimit(fluidParticles.length + count) : undefined
      );

      for (const candidate of voxelPoints) {
        if (fluidParticles.length >= limit) {
          break shapeLoop;
        }
        if (exclusionVolumes.some((other) => isPointInsideVolume(candidate, other))) {
          continue;
        }
        fluidParticles.push({ position: candidate, velocity: inletVelocity });
      }

      continue;
    }

    for (let y = minBounds[1]; y <= maxBounds[1] + EPSILON; y += particleSpacing) {
      const yValue = clampToCenteredDomain(Math.min(y, maxBounds[1]), domain.halfHeight, domainMargin);
      for (let x = minBounds[0]; x <= maxBounds[0] + EPSILON; x += particleSpacing) {
        const xValue = clampToCenteredDomain(Math.min(x, maxBounds[0]), domain.halfWidth, domainMargin);
        for (let z = minBounds[2]; z <= maxBounds[2] + EPSILON; z += particleSpacing) {
          const zValue = clampToCenteredDomain(Math.min(z, maxBounds[2]), domain.halfDepth, domainMargin);

          const candidate: Vec3 = [xValue, yValue, zValue];
          if (shape.primitive === 'sphere') {
            const dx = candidate[0] - center[0];
            const dy = candidate[1] - center[1];
            const dz = candidate[2] - center[2];
            if (dx * dx + dy * dy + dz * dz > radiusSquared) {
              continue;
            }
          }

          if (triangles && !isPointInsideMesh(candidate, triangles)) {
            continue;
          }

          if (exclusionVolumes.some((other) => isPointInsideVolume(candidate, other))) {
            continue;
          }

          fluidParticles.push({ position: candidate, velocity: inletVelocity });
          if (fluidParticles.length >= limit) {
            break shapeLoop;
          }
          if (checkLimit && fluidParticles.length % 1000 === 0) {
            if (!checkLimit(fluidParticles.length)) break shapeLoop;
          }
        }
      }
    }
  }

  const fluidCount = fluidParticles.length;
  const particleData = fluidCount > 0 ? new ArrayBuffer(fluidParticleStructSize * fluidCount) : null;
  if (particleData) {
    const particleView = new DataView(particleData);
    for (let i = 0; i < fluidCount; i++) {
      const offset = fluidParticleStructSize * i;
      const { position, velocity } = fluidParticles[i];
      particleView.setFloat32(offset + 0, position[0], true);
      particleView.setFloat32(offset + 4, position[1], true);
      particleView.setFloat32(offset + 8, position[2], true);
      particleView.setFloat32(offset + 16, velocity[0], true);
      particleView.setFloat32(offset + 20, velocity[1], true);
      particleView.setFloat32(offset + 24, velocity[2], true);
    }
  }

  const demLimit = Math.max(0, limit - fluidCount);
  const jitterValue = (value: number, halfExtent: number) => {
    const jittered = value + (Math.random() - 0.5) * 2 * demJitterRange;
    return clampToCenteredDomain(jittered, halfExtent, domainMargin);
  };
  demShapeLoop: for (const shape of shapesInSimulation.filter((shape) => shape.phase === 'dem')) {
    if (shape.isInlet) continue
    const volume = volumeById.get(shape.id);
    if (!volume) {
      continue;
    }
    const inletVelocity = resolveInletVelocity(shape);
    const [minBounds, maxBounds] = [volume.min, volume.max];
    const center = volume.center;
    const radiusSquared = volume.radiusSquared;
    const triangles = volume.triangles;
    const hasMesh = shape.primitive === 'mesh' && Boolean(triangles && triangles.length > 0);

    if (hasMesh) {
      const voxelPoints = voxelizeMeshVolume(
        triangles!,
        minBounds,
        maxBounds,
        particleSpacing,
        domain,
        domainMargin,
        demLimit - demParticles.length,
        jitterValue,
        checkLimit ? (count) => checkLimit(fluidParticles.length + demParticles.length + count) : undefined
      );

      for (const candidate of voxelPoints) {
        if (demParticles.length >= demLimit) {
          break demShapeLoop;
        }
        demParticles.push({ position: candidate, velocity: inletVelocity });
      }

      continue;
    }

    for (let y = minBounds[1]; y <= maxBounds[1] + EPSILON; y += particleSpacing) {
      const yBase = clampToCenteredDomain(Math.min(y, maxBounds[1]), domain.halfHeight, domainMargin);
      for (let x = minBounds[0]; x <= maxBounds[0] + EPSILON; x += particleSpacing) {
        const xBase = clampToCenteredDomain(Math.min(x, maxBounds[0]), domain.halfWidth, domainMargin);
        for (let z = minBounds[2]; z <= maxBounds[2] + EPSILON; z += particleSpacing) {
          const zBase = clampToCenteredDomain(Math.min(z, maxBounds[2]), domain.halfDepth, domainMargin);
          const xValue = jitterValue(xBase, domain.halfWidth);
          const yValue = jitterValue(yBase, domain.halfHeight);
          const zValue = jitterValue(zBase, domain.halfDepth);
          const candidate: Vec3 = [xValue, yValue, zValue];
          if (shape.primitive === 'sphere') {
            const dx = candidate[0] - center[0];
            const dy = candidate[1] - center[1];
            const dz = candidate[2] - center[2];
            if (dx * dx + dy * dy + dz * dz > radiusSquared) {
              continue;
            }
          }

          if (triangles && !isPointInsideMesh(candidate, triangles)) {
            continue;
          }

          demParticles.push({ position: candidate, velocity: inletVelocity });
          if (demParticles.length >= demLimit) {
            break demShapeLoop;
          }
          if (checkLimit && (fluidParticles.length + demParticles.length) % 1000 === 0) {
            if (!checkLimit(fluidParticles.length + demParticles.length)) break demShapeLoop;
          }
        }
      }
    }
  }

  const demCount = demParticles.length;
  const demParticleData = demCount > 0 ? new ArrayBuffer(fluidParticleStructSize * demCount) : null;
  if (demParticleData) {
    const particleView = new DataView(demParticleData);
    for (let i = 0; i < demCount; i++) {
      const offset = fluidParticleStructSize * i;
      const { position, velocity } = demParticles[i];
      particleView.setFloat32(offset + 0, position[0], true);
      particleView.setFloat32(offset + 4, position[1], true);
      particleView.setFloat32(offset + 8, position[2], true);
      particleView.setFloat32(offset + 16, velocity[0], true);
      particleView.setFloat32(offset + 20, velocity[1], true);
      particleView.setFloat32(offset + 24, velocity[2], true);
    }
  }

  const rigidLimit = Math.max(0, limit - fluidCount - demCount);
  const { rigidBodies, rigidParticlesUsed } = hasRigidShapes
    ? buildRigidBodiesFromVolumes(
      shapesInSimulation,
      volumeById,
      domain,
      particleSpacing,
      domainMargin,
      rigidLimit,
      rigidSurfaceDensity,
      rigidSurfaceShrink,
      rigidDensity,
      checkLimit ? (count) => checkLimit(fluidParticles.length + demParticles.length + count) : undefined
    )
    : { rigidBodies: [], rigidParticlesUsed: 0 };

  const totalParticles = fluidCount + demCount + rigidParticlesUsed;

  return {
    fluid: particleData && fluidCount > 0 ? { particleData, numParticles: fluidCount } : null,
    dem: demParticleData && demCount > 0 ? { particleData: demParticleData, numParticles: demCount } : null,
    rigidBodies,
    totalParticles,
    domain: domainState,
    particleSpacing,
    particleRadius,
    particleDiameter,
    domainFromShape,
    shapeVolumes,
    domainMargin,
    shapesInSimulation,
  };
}
