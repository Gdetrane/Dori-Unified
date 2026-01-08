struct GridUniforms {
  minCell: vec4f,
  dims: vec4u,
  influence: vec4f,
};

@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> field: array<f32>;
@group(0) @binding(2) var<uniform> uniforms: GridUniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
  let index = global_id.x;
  let nx = uniforms.dims.x;
  let ny = uniforms.dims.y;
  let nz = uniforms.dims.z;
  let particleCount = uniforms.dims.w;
  let total = nx * ny * nz;
  if (index >= total) {
    return;
  }

  let xy = ny * nz;
  let x = index / xy;
  let y = (index - x * xy) / nz;
  let z = index - x * xy - y * nz;

  let cellSize = uniforms.minCell.w;
  let minPos = uniforms.minCell.xyz;
  let pos = minPos + vec3f(f32(x), f32(y), f32(z)) * cellSize;

  let influenceRadius = uniforms.influence.x;
  let influenceRadiusSq = influenceRadius * influenceRadius;
  let kernelRadius = uniforms.influence.y;
  let kernelRadiusSq = kernelRadius * kernelRadius;
  let poly6Constant = uniforms.influence.z;

  var sum = 0.0;
  var i = 0u;
  loop {
    if (i >= particleCount) {
      break;
    }
    let p = positions[i].xyz;
    let d = pos - p;
    let distSq = dot(d, d);
    if (distSq <= influenceRadiusSq) {
      let weight = poly6Constant * pow(kernelRadiusSq - distSq, 3.0);
      sum = sum + weight;
    }
    i = i + 1u;
  }

  field[index] = sum;
}
