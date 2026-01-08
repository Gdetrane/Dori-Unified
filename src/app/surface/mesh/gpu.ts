import surfaceField from './shaders/surfaceField.wgsl';
import surfaceSmooth from './shaders/surfaceSmooth.wgsl';
import surfaceMarching from './shaders/surfaceMarching.wgsl';
import { buildFluidSurfaceGrid, FluidSurfaceMeshSettings, resolveIsoLevel } from './grid';

type FieldUniforms = {
  minCell: Float32Array;
  dims: Uint32Array;
  influence: Float32Array;
};

type MarchingUniforms = {
  minCell: Float32Array;
  dims: Uint32Array;
  isoLevel: Float32Array;
};

const MAX_VERTICES_PER_CELL = 36;
const WORKGROUP_SIZE = 64;

const createBuffer = (
  device: GPUDevice,
  size: number,
  usage: GPUBufferUsageFlags,
) => device.createBuffer({ size, usage });

export class FluidSurfaceMeshGPU {
  private device: GPUDevice;
  private fieldPipeline: GPUComputePipeline;
  private smoothPipeline: GPUComputePipeline;
  private marchingPipeline: GPUComputePipeline;

  private positionBuffer: GPUBuffer | null = null;
  private positionBufferSize = 0;
  private fieldBuffer: GPUBuffer | null = null;
  private fieldBufferSize = 0;
  private smoothBuffer: GPUBuffer | null = null;
  private smoothBufferSize = 0;
  private vertexBuffer: GPUBuffer | null = null;
  private vertexBufferSize = 0;
  private counterBuffer: GPUBuffer | null = null;
  private counterBufferSize = 0;
  private fieldUniformBuffer: GPUBuffer | null = null;
  private marchingUniformBuffer: GPUBuffer | null = null;
  private smoothUniformBuffer: GPUBuffer | null = null;

  private fieldReadbackBuffer: GPUBuffer | null = null;
  private fieldReadbackSize = 0;
  private vertexReadbackBuffer: GPUBuffer | null = null;
  private vertexReadbackSize = 0;
  private counterReadbackBuffer: GPUBuffer | null = null;
  private counterReadbackSize = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    const fieldModule = device.createShaderModule({ code: surfaceField });
    const smoothModule = device.createShaderModule({ code: surfaceSmooth });
    const marchingModule = device.createShaderModule({ code: surfaceMarching });

    this.fieldPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: fieldModule,
        entryPoint: 'main',
      },
    });

    this.smoothPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: smoothModule,
        entryPoint: 'main',
      },
    });

    this.marchingPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: marchingModule,
        entryPoint: 'main',
      },
    });
  }

  private ensureBuffer(
    current: GPUBuffer | null,
    currentSize: number,
    size: number,
    usage: GPUBufferUsageFlags,
  ) {
    if (!current || size > currentSize) {
      if (current) {
        current.destroy();
      }
      return { buffer: createBuffer(this.device, size, usage), size };
    }
    return { buffer: current, size: currentSize };
  }

  private ensureUniformBuffer(current: GPUBuffer | null) {
    if (current) {
      return current;
    }
    return createBuffer(this.device, 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  }

  private async readbackBuffer(buffer: GPUBuffer, size: number) {
    const { buffer: readback, size: readbackSize } = this.ensureBuffer(
      this.fieldReadbackBuffer,
      this.fieldReadbackSize,
      size,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    this.fieldReadbackBuffer = readback;
    this.fieldReadbackSize = readbackSize;

    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readback, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0);
    readback.unmap();
    return copy;
  }

  async generateMesh(
    positions: Float32Array,
    radius: number,
    settings: FluidSurfaceMeshSettings,
  ): Promise<Float32Array | null> {
    const grid = buildFluidSurfaceGrid(positions, radius, settings);
    if (!grid) {
      return null;
    }

    const { minX, minY, minZ, cellSize, nx, ny, nz, particleCount } = grid;
    const gridPointCount = nx * ny * nz;
    const cellCount = (nx - 1) * (ny - 1) * (nz - 1);
    const maxVertices = Math.max(0, Math.min(cellCount * MAX_VERTICES_PER_CELL, settings.maxGridPoints * MAX_VERTICES_PER_CELL));

    if (gridPointCount <= 0 || cellCount <= 0 || maxVertices <= 0) {
      return null;
    }

    const positions4 = new Float32Array(particleCount * 4);
    for (let i = 0; i < particleCount; i++) {
      positions4[i * 4] = positions[i * 3];
      positions4[i * 4 + 1] = positions[i * 3 + 1];
      positions4[i * 4 + 2] = positions[i * 3 + 2];
      positions4[i * 4 + 3] = 1;
    }

    const positionSize = positions4.byteLength;
    const fieldSize = gridPointCount * 4;
    const vertexSize = maxVertices * 16;

    ({ buffer: this.positionBuffer, size: this.positionBufferSize } = this.ensureBuffer(
      this.positionBuffer,
      this.positionBufferSize,
      positionSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    ));
    ({ buffer: this.fieldBuffer, size: this.fieldBufferSize } = this.ensureBuffer(
      this.fieldBuffer,
      this.fieldBufferSize,
      fieldSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    ));
    ({ buffer: this.smoothBuffer, size: this.smoothBufferSize } = this.ensureBuffer(
      this.smoothBuffer,
      this.smoothBufferSize,
      fieldSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    ));
    ({ buffer: this.vertexBuffer, size: this.vertexBufferSize } = this.ensureBuffer(
      this.vertexBuffer,
      this.vertexBufferSize,
      vertexSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    ));
    ({ buffer: this.counterBuffer, size: this.counterBufferSize } = this.ensureBuffer(
      this.counterBuffer,
      this.counterBufferSize,
      4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    ));

    this.fieldUniformBuffer = this.ensureUniformBuffer(this.fieldUniformBuffer);
    this.smoothUniformBuffer = this.ensureUniformBuffer(this.smoothUniformBuffer);
    this.marchingUniformBuffer = this.ensureUniformBuffer(this.marchingUniformBuffer);

    this.device.queue.writeBuffer(this.positionBuffer!, 0, positions4);

    const influenceRadius = radius * settings.influenceRadiusMultiplier;
    const kernelRadius = Math.max(influenceRadius, 1e-6);
    const kernelRadiusSq = kernelRadius * kernelRadius;
    const poly6Constant = 315 / (64 * Math.PI * Math.pow(kernelRadius, 9));

    const fieldUniforms: FieldUniforms = {
      minCell: new Float32Array([minX, minY, minZ, cellSize]),
      dims: new Uint32Array([nx, ny, nz, particleCount]),
      influence: new Float32Array([influenceRadius, kernelRadius, poly6Constant, 0]),
    };

    this.device.queue.writeBuffer(this.fieldUniformBuffer!, 0, fieldUniforms.minCell);
    this.device.queue.writeBuffer(this.fieldUniformBuffer!, 16, fieldUniforms.dims);
    this.device.queue.writeBuffer(this.fieldUniformBuffer!, 32, fieldUniforms.influence);

    const smoothUniforms = new Uint32Array([nx, ny, nz, 0]);
    this.device.queue.writeBuffer(this.smoothUniformBuffer!, 0, smoothUniforms);

    const encoder = this.device.createCommandEncoder();
    const fieldPass = encoder.beginComputePass();
    const fieldBindGroup = this.device.createBindGroup({
      layout: this.fieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.positionBuffer! } },
        { binding: 1, resource: { buffer: this.fieldBuffer! } },
        { binding: 2, resource: { buffer: this.fieldUniformBuffer! } },
      ],
    });
    fieldPass.setPipeline(this.fieldPipeline);
    fieldPass.setBindGroup(0, fieldBindGroup);
    fieldPass.dispatchWorkgroups(Math.ceil(gridPointCount / WORKGROUP_SIZE));
    fieldPass.end();

    const smoothPass = encoder.beginComputePass();
    const smoothBindGroup = this.device.createBindGroup({
      layout: this.smoothPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.fieldBuffer! } },
        { binding: 1, resource: { buffer: this.smoothBuffer! } },
        { binding: 2, resource: { buffer: this.smoothUniformBuffer! } },
      ],
    });
    smoothPass.setPipeline(this.smoothPipeline);
    smoothPass.setBindGroup(0, smoothBindGroup);
    smoothPass.dispatchWorkgroups(Math.ceil(gridPointCount / WORKGROUP_SIZE));
    smoothPass.end();

    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    let isoLevel = Math.max(settings.isoLevel, 1e-6);
    if (settings.autoIsoLevel) {
      const fieldCopy = await this.readbackBuffer(this.smoothBuffer!, fieldSize);
      const fieldData = new Float32Array(fieldCopy);
      isoLevel = resolveIsoLevel(fieldData, settings);
    }

    const marchingUniforms: MarchingUniforms = {
      minCell: new Float32Array([minX, minY, minZ, cellSize]),
      dims: new Uint32Array([nx, ny, nz, maxVertices]),
      isoLevel: new Float32Array([isoLevel]),
    };

    this.device.queue.writeBuffer(this.marchingUniformBuffer!, 0, marchingUniforms.minCell);
    this.device.queue.writeBuffer(this.marchingUniformBuffer!, 16, marchingUniforms.dims);
    this.device.queue.writeBuffer(this.marchingUniformBuffer!, 32, marchingUniforms.isoLevel);

    this.device.queue.writeBuffer(this.counterBuffer!, 0, new Uint32Array([0]));

    const marchEncoder = this.device.createCommandEncoder();
    const marchPass = marchEncoder.beginComputePass();
    const marchBindGroup = this.device.createBindGroup({
      layout: this.marchingPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.smoothBuffer! } },
        { binding: 1, resource: { buffer: this.vertexBuffer! } },
        { binding: 2, resource: { buffer: this.counterBuffer! } },
        { binding: 3, resource: { buffer: this.marchingUniformBuffer! } },
      ],
    });
    marchPass.setPipeline(this.marchingPipeline);
    marchPass.setBindGroup(0, marchBindGroup);
    marchPass.dispatchWorkgroups(Math.ceil(cellCount / WORKGROUP_SIZE));
    marchPass.end();

    ({ buffer: this.vertexReadbackBuffer, size: this.vertexReadbackSize } = this.ensureBuffer(
      this.vertexReadbackBuffer,
      this.vertexReadbackSize,
      vertexSize,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    ));
    ({ buffer: this.counterReadbackBuffer, size: this.counterReadbackSize } = this.ensureBuffer(
      this.counterReadbackBuffer,
      this.counterReadbackSize,
      4,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    ));

    marchEncoder.copyBufferToBuffer(this.vertexBuffer!, 0, this.vertexReadbackBuffer!, 0, vertexSize);
    marchEncoder.copyBufferToBuffer(this.counterBuffer!, 0, this.counterReadbackBuffer!, 0, 4);

    this.device.queue.submit([marchEncoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    await this.counterReadbackBuffer!.mapAsync(GPUMapMode.READ);
    const vertexCountArray = new Uint32Array(this.counterReadbackBuffer!.getMappedRange());
    const vertexCount = Math.min(vertexCountArray[0], maxVertices);
    this.counterReadbackBuffer!.unmap();

    if (vertexCount === 0) {
      return null;
    }

    await this.vertexReadbackBuffer!.mapAsync(GPUMapMode.READ);
    const vertexData = new Float32Array(this.vertexReadbackBuffer!.getMappedRange());
    const maxReadable = Math.min(vertexCount, Math.floor(vertexData.length / 4));
    const output = new Float32Array(maxReadable * 3);
    for (let i = 0; i < maxReadable; i++) {
      output[i * 3] = vertexData[i * 4];
      output[i * 3 + 1] = vertexData[i * 4 + 1];
      output[i * 3 + 2] = vertexData[i * 4 + 2];
    }
    this.vertexReadbackBuffer!.unmap();

    return output;
  }
}
