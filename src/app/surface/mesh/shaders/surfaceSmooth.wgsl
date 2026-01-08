struct GridUniforms {
  dims: vec4u,
};

@group(0) @binding(0) var<storage, read> fieldIn: array<f32>;
@group(0) @binding(1) var<storage, read_write> fieldOut: array<f32>;
@group(0) @binding(2) var<uniform> uniforms: GridUniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
  let index = global_id.x;
  let nx = uniforms.dims.x;
  let ny = uniforms.dims.y;
  let nz = uniforms.dims.z;
  let total = nx * ny * nz;
  if (index >= total) {
    return;
  }

  let xy = ny * nz;
  let x = index / xy;
  let y = (index - x * xy) / nz;
  let z = index - x * xy - y * nz;

  var sum = 0.0;
  var count = 0.0;
  for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
    let xi = i32(x) + dx;
    if (xi < 0 || xi >= i32(nx)) {
      continue;
    }
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      let yi = i32(y) + dy;
      if (yi < 0 || yi >= i32(ny)) {
        continue;
      }
      for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        let zi = i32(z) + dz;
        if (zi < 0 || zi >= i32(nz)) {
          continue;
        }
        let idx = (u32(xi) * ny + u32(yi)) * nz + u32(zi);
        sum = sum + fieldIn[idx];
        count = count + 1.0;
      }
    }
  }

  fieldOut[index] = select(fieldIn[index], sum / count, count > 0.0);
}
