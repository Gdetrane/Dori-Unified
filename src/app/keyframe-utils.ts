import type { SceneShapeSnapshot } from './scene-editor.ts';

type Vec3 = [number, number, number];

const TWO_PI = Math.PI * 2;

function eulerToQuaternion(rx: number, ry: number, rz: number): [number, number, number, number] {
  const c1 = Math.cos(rx * 0.5);
  const c2 = Math.cos(ry * 0.5);
  const c3 = Math.cos(rz * 0.5);
  const s1 = Math.sin(rx * 0.5);
  const s2 = Math.sin(ry * 0.5);
  const s3 = Math.sin(rz * 0.5);

  return [
    s1 * c2 * c3 + c1 * s2 * s3,
    c1 * s2 * c3 - s1 * c2 * s3,
    c1 * c2 * s3 + s1 * s2 * c3,
    c1 * c2 * c3 - s1 * s2 * s3,
  ];
}

function normalizeQuaternion(q: [number, number, number, number]): [number, number, number, number] {
  const [qx, qy, qz, qw] = q;
  const length = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / length, qy / length, qz / length, qw / length];
}

function quaternionConjugate(q: [number, number, number, number]): [number, number, number, number] {
  return [-q[0], -q[1], -q[2], q[3]];
}

function multiplyQuaternions(a: [number, number, number, number], b: [number, number, number, number]): [number, number, number, number] {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

function quaternionToEuler(q: [number, number, number, number]): Vec3 {
  const [x, y, z, w] = q;
  const sinrCosp = 2 * (w * x + y * z);
  const cosrCosp = 1 - 2 * (x * x + y * y);
  const roll = Math.atan2(sinrCosp, cosrCosp);

  const sinp = 2 * (w * y - z * x);
  const pitch = Math.abs(sinp) >= 1 ? Math.sign(sinp) * Math.PI * 0.5 : Math.asin(sinp);

  const sinyCosp = 2 * (w * z + x * y);
  const cosyCosp = 1 - 2 * (y * y + z * z);
  const yaw = Math.atan2(sinyCosp, cosyCosp);

  return [roll, pitch, yaw];
}

function rotateVectorByQuaternion(v: Vec3, q: [number, number, number, number]): Vec3 {
  const [x, y, z, w] = q;
  const vx = v[0], vy = v[1], vz = v[2];
  const ix = w * vx + y * vz - z * vy;
  const iy = w * vy + z * vx - x * vz;
  const iz = w * vz + x * vy - y * vx;
  const iw = -x * vx - y * vy - z * vz;

  return [
    ix * w + iw * -x + iy * -z - iz * -y,
    iy * w + iw * -y + iz * -x - ix * -z,
    iz * w + iw * -z + ix * -y - iy * -x,
  ];
}

function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function unwrapAngleForInterpolation(target: number, reference: number) {
  const delta = target - reference;
  if (Math.abs(delta) > Math.PI && Math.abs(delta) < TWO_PI) {
    return target - Math.sign(delta) * TWO_PI;
  }
  return target;
}

function sampleKeyframeTrack(track: Array<{ frame: number; value: Vec3 }>, frame: number, channel: 'position' | 'rotation'): Vec3 | null {
  if (!track.length) {
    return null;
  }

  let previous = track[0];
  let next = track[track.length - 1];
  for (const key of track) {
    if (key.frame <= frame && key.frame >= previous.frame) {
      previous = key;
    }
    if (key.frame >= frame && key.frame <= next.frame) {
      next = key;
    }
  }

  if (frame <= track[0].frame) {
    return track[0].value;
  }
  if (frame >= track[track.length - 1].frame) {
    return track[track.length - 1].value;
  }

  const t = (frame - previous.frame) / Math.max(1, next.frame - previous.frame);
  if (channel === 'rotation') {
    const unwrappedNext: Vec3 = [
      unwrapAngleForInterpolation(next.value[0], previous.value[0]),
      unwrapAngleForInterpolation(next.value[1], previous.value[1]),
      unwrapAngleForInterpolation(next.value[2], previous.value[2]),
    ];

    return [
      previous.value[0] + (unwrappedNext[0] - previous.value[0]) * t,
      previous.value[1] + (unwrappedNext[1] - previous.value[1]) * t,
      previous.value[2] + (unwrappedNext[2] - previous.value[2]) * t,
    ];
  }

  return [
    previous.value[0] + (next.value[0] - previous.value[0]) * t,
    previous.value[1] + (next.value[1] - previous.value[1]) * t,
    previous.value[2] + (next.value[2] - previous.value[2]) * t,
  ];
}

function transformPoint(point: Vec3, sourceOrigin: Vec3, deltaOrientation: [number, number, number, number], targetOrigin: Vec3): Vec3 {
  const offset: Vec3 = [point[0] - sourceOrigin[0], point[1] - sourceOrigin[1], point[2] - sourceOrigin[2]];
  const rotated = rotateVectorByQuaternion(offset, deltaOrientation);
  return [rotated[0] + targetOrigin[0], rotated[1] + targetOrigin[1], rotated[2] + targetOrigin[2]];
}

function applyKeyframesToShape(shape: SceneShapeSnapshot, frameIndex: number): SceneShapeSnapshot {
  if (!shape.keyframes) {
    return shape;
  }

  const position = shape.keyframes.position ? sampleKeyframeTrack(shape.keyframes.position, frameIndex, 'position') : null;
  const rotation = shape.keyframes.rotation ? sampleKeyframeTrack(shape.keyframes.rotation, frameIndex, 'rotation') : null;
  if (!position && !rotation) {
    return shape;
  }

  const basePosition: Vec3 = [...shape.position];
  const targetPosition: Vec3 = position ? [...position] : basePosition;
  const baseRotation: Vec3 = shape.rotation ? [...shape.rotation] as Vec3 : [0, 0, 0];
  const targetRotation: Vec3 = rotation ? [...rotation] : baseRotation;

  const baseOrientation = normalizeQuaternion(shape.orientation ?? eulerToQuaternion(baseRotation[0], baseRotation[1], baseRotation[2]));
  const targetOrientation = normalizeQuaternion(eulerToQuaternion(targetRotation[0], targetRotation[1], targetRotation[2]));
  const deltaOrientation = multiplyQuaternions(targetOrientation, quaternionConjugate(baseOrientation));

  const pivot: Vec3 = [
    (shape.bounds.min[0] + shape.bounds.max[0]) * 0.5,
    (shape.bounds.min[1] + shape.bounds.max[1]) * 0.5,
    (shape.bounds.min[2] + shape.bounds.max[2]) * 0.5,
  ];
  const pivotOffset = addVec3(pivot, [targetPosition[0] - basePosition[0], targetPosition[1] - basePosition[1], targetPosition[2] - basePosition[2]]);

  let triangles = shape.triangles ? new Float32Array(shape.triangles) : undefined;
  if (triangles) {
    for (let i = 0; i < triangles.length; i += 3) {
      const transformed = transformPoint([triangles[i], triangles[i + 1], triangles[i + 2]], pivot, deltaOrientation, pivotOffset);
      triangles[i + 0] = transformed[0];
      triangles[i + 1] = transformed[1];
      triangles[i + 2] = transformed[2];
    }
  }

  const boundPoints: Vec3[] = [
    [shape.bounds.min[0], shape.bounds.min[1], shape.bounds.min[2]],
    [shape.bounds.min[0], shape.bounds.min[1], shape.bounds.max[2]],
    [shape.bounds.min[0], shape.bounds.max[1], shape.bounds.min[2]],
    [shape.bounds.min[0], shape.bounds.max[1], shape.bounds.max[2]],
    [shape.bounds.max[0], shape.bounds.min[1], shape.bounds.min[2]],
    [shape.bounds.max[0], shape.bounds.min[1], shape.bounds.max[2]],
    [shape.bounds.max[0], shape.bounds.max[1], shape.bounds.min[2]],
    [shape.bounds.max[0], shape.bounds.max[1], shape.bounds.max[2]],
  ];

  const transformedPoints = triangles
    ? triangles
    : new Float32Array(boundPoints.flatMap((point) => transformPoint(point as Vec3, pivot, deltaOrientation, pivotOffset)));

  let min: Vec3 = [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY];
  let max: Vec3 = [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY];
  for (let i = 0; i < transformedPoints.length; i += 3) {
    const x = transformedPoints[i];
    const y = transformedPoints[i + 1];
    const z = transformedPoints[i + 2];
    min = [Math.min(min[0], x), Math.min(min[1], y), Math.min(min[2], z)];
    max = [Math.max(max[0], x), Math.max(max[1], y), Math.max(max[2], z)];
  }

  return {
    ...shape,
    position: targetPosition,
    rotation: targetRotation,
    orientation: targetOrientation,
    bounds: { min, max },
    ...(triangles ? { triangles } : {}),
  };
}

export type { Vec3 };
export {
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
  unwrapAngleForInterpolation,
};
