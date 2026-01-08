struct MarchingUniforms {
  minCell: vec4f,
  dims: vec4u,
  isoLevel: f32,
  padding: vec3f,
};

@group(0) @binding(0) var<storage, read> field: array<f32>;
@group(0) @binding(1) var<storage, read_write> vertices: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vertexCount: atomic<u32>;
@group(0) @binding(3) var<uniform> uniforms: MarchingUniforms;

const TETS: array<vec4u, 6> = array<vec4u, 6>(
  vec4u(0u, 5u, 1u, 6u),
  vec4u(0u, 1u, 2u, 6u),
  vec4u(0u, 2u, 3u, 6u),
  vec4u(0u, 3u, 7u, 6u),
  vec4u(0u, 7u, 4u, 6u),
  vec4u(0u, 4u, 5u, 6u),
);

fn tet_index(tet: vec4u, idx: u32) -> u32 {
  switch idx {
    case 0u: { return tet.x; }
    case 1u: { return tet.y; }
    case 2u: { return tet.z; }
    default: { return tet.w; }
  }
}

fn interpolate(p1: vec3f, p2: vec3f, v1: f32, v2: f32, iso: f32) -> vec3f {
  let denom = v2 - v1;
  let mu = select(0.5, (iso - v1) / denom, abs(denom) >= 1e-6);
  return p1 + mu * (p2 - p1);
}

fn write_triangle(p1: vec3f, p2: vec3f, p3: vec3f, maxVertices: u32) {
  let base = atomicAdd(&vertexCount, 3u);
  if (base + 3u > maxVertices) {
    return;
  }
  vertices[base] = vec4f(p1, 1.0);
  vertices[base + 1u] = vec4f(p2, 1.0);
  vertices[base + 2u] = vec4f(p3, 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
  let index = global_id.x;
  let nx = uniforms.dims.x;
  let ny = uniforms.dims.y;
  let nz = uniforms.dims.z;
  let maxVertices = uniforms.dims.w;
  let cellsX = nx - 1u;
  let cellsY = ny - 1u;
  let cellsZ = nz - 1u;
  let totalCells = cellsX * cellsY * cellsZ;
  if (index >= totalCells) {
    return;
  }

  let yz = cellsY * cellsZ;
  let x = index / yz;
  let y = (index - x * yz) / cellsZ;
  let z = index - x * yz - y * cellsZ;

  let base = (x * ny + y) * nz + z;

  var values: array<f32, 8>;
  values[0] = field[base];
  values[1] = field[base + ny * nz];
  values[2] = field[base + ny * nz + nz];
  values[3] = field[base + nz];
  values[4] = field[base + 1u];
  values[5] = field[base + ny * nz + 1u];
  values[6] = field[base + ny * nz + nz + 1u];
  values[7] = field[base + nz + 1u];

  let cellSize = uniforms.minCell.w;
  let minPos = uniforms.minCell.xyz;
  let x0 = minPos.x + f32(x) * cellSize;
  let x1 = x0 + cellSize;
  let y0 = minPos.y + f32(y) * cellSize;
  let y1 = y0 + cellSize;
  let z0 = minPos.z + f32(z) * cellSize;
  let z1 = z0 + cellSize;

  var positions: array<vec3f, 8>;
  positions[0] = vec3f(x0, y0, z0);
  positions[1] = vec3f(x1, y0, z0);
  positions[2] = vec3f(x1, y1, z0);
  positions[3] = vec3f(x0, y1, z0);
  positions[4] = vec3f(x0, y0, z1);
  positions[5] = vec3f(x1, y0, z1);
  positions[6] = vec3f(x1, y1, z1);
  positions[7] = vec3f(x0, y1, z1);

  for (var t = 0u; t < 6u; t = t + 1u) {
    let tet = TETS[t];
    var inside: array<u32, 4>;
    var outside: array<u32, 4>;
    var insideCount = 0u;
    var outsideCount = 0u;

    for (var i = 0u; i < 4u; i = i + 1u) {
      let idx = tet_index(tet, i);
      if (values[idx] >= uniforms.isoLevel) {
        inside[insideCount] = idx;
        insideCount = insideCount + 1u;
      } else {
        outside[outsideCount] = idx;
        outsideCount = outsideCount + 1u;
      }
    }

    if (insideCount == 0u || insideCount == 4u) {
      continue;
    }

    if (insideCount == 1u || insideCount == 3u) {
      let core = select(outside[0u], inside[0u], insideCount == 1u);
      let s0 = select(inside[0u], outside[0u], insideCount == 1u);
      let s1 = select(inside[1u], outside[1u], insideCount == 1u);
      let s2 = select(inside[2u], outside[2u], insideCount == 1u);
      let p1 = interpolate(positions[core], positions[s0], values[core], values[s0], uniforms.isoLevel);
      let p2 = interpolate(positions[core], positions[s1], values[core], values[s1], uniforms.isoLevel);
      let p3 = interpolate(positions[core], positions[s2], values[core], values[s2], uniforms.isoLevel);
      if (insideCount == 1u) {
        write_triangle(p1, p2, p3, maxVertices);
      } else {
        write_triangle(p1, p3, p2, maxVertices);
      }
      continue;
    }

    if (insideCount == 2u && outsideCount == 2u) {
      let i0 = inside[0u];
      let i1 = inside[1u];
      let o0 = outside[0u];
      let o1 = outside[1u];
      let p1 = interpolate(positions[i0], positions[o0], values[i0], values[o0], uniforms.isoLevel);
      let p2 = interpolate(positions[i0], positions[o1], values[i0], values[o1], uniforms.isoLevel);
      let p3 = interpolate(positions[i1], positions[o0], values[i1], values[o0], uniforms.isoLevel);
      let p4 = interpolate(positions[i1], positions[o1], values[i1], values[o1], uniforms.isoLevel);
      write_triangle(p1, p2, p3, maxVertices);
      write_triangle(p2, p4, p3, maxVertices);
    }
  }
}
