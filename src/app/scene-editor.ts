import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { USDZLoader } from 'three/examples/jsm/loaders/USDZLoader.js';
import { SimplifyModifier } from 'three/examples/jsm/modifiers/SimplifyModifier.js';
import { OBJExporter } from 'three/examples/jsm/exporters/OBJExporter.js';
import { ClothMeshConfig, XPBDClothSolver, ScenePhase } from '@dori/core';
import * as BufferGeometryUtils from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { HistoryManager, TransformAction, AddObjectAction, RemoveObjectAction, PropertyChangeAction, GeometryChangeAction, KeyframeChangeAction } from './history';
import { FluidSurfaceMeshGPU } from './surface/mesh/gpu';
import { FluidSurfaceMeshSettings as SurfaceMeshSettings } from './surface/mesh/grid';
import { getSimulationUnitKey, getSimulationUnitScale, setSimulationUnit } from './units';
import type { SimulationUnit } from './units';

declare module 'three/examples/jsm/loaders/USDZLoader.js';
declare module 'three/examples/jsm/exporters/OBJExporter.js';

const cadFiles = (import.meta as any).glob('./cad/*.{stl,obj,fbx,ply,glb,gltf,usd,usdz,step,stp}', { query: '?url', import: 'default', eager: true });

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

export type Primitive = 'box' | 'sphere' | 'cylinder' | 'plane' | 'mesh' | 'star' | 'stairs' | 'icosphere' | 'cone' | 'torus' | 'capsule' | 'tube';

export type { ScenePhase } from '@dori/core';

export type RigidMotionType = 'dynamic' | 'fixed';

type NavigatorShadingMode = 'solid' | 'material';
let navigatorShadingMode: NavigatorShadingMode = 'material';
const DEFAULT_OBJECT_OPACITY = 0.92;
const DEFAULT_PARTICLE_OPACITY = 0.9;
const DEFAULT_MESH_OPACITY = 0.35;
const navigatorOpacityPhases: ScenePhase[] = ['fluid', 'dem', 'rigid', 'cloth', 'domain', 'outlet'];
const navigatorObjectOpacityByPhase = new Map<ScenePhase, number>(
  navigatorOpacityPhases.map((phase) => [phase, DEFAULT_OBJECT_OPACITY]),
);
const navigatorParticleOpacityByPhase = new Map<ScenePhase, number>(
  navigatorOpacityPhases.map((phase) => [phase, DEFAULT_PARTICLE_OPACITY]),
);
const navigatorMeshOpacityByPhase = new Map<ScenePhase, number>(
  navigatorOpacityPhases.map((phase) => [phase, DEFAULT_MESH_OPACITY]),
);
let activeObjectOpacityPhase: ScenePhase = 'fluid';
let activeParticleOpacityPhase: ScenePhase = 'fluid';
let activeMeshOpacityPhase: ScenePhase = 'fluid';
type NavigatorParticlePhase = Extract<ScenePhase, 'fluid' | 'dem' | 'rigid'>;
const navigatorParticlePhases: NavigatorParticlePhase[] = ['fluid', 'dem', 'rigid'];
const navigatorParticlePhaseCodes: Record<number, NavigatorParticlePhase | undefined> = {
  0: 'fluid',
  1: 'dem',
  2: 'rigid',

};
let navigatorHiddenParticlePhases = new Set<NavigatorParticlePhase>();
const rigidBodyRestTransforms = new Map<number, { position: THREE.Vector3; quaternion: THREE.Quaternion }>();
type FluidSurfaceMeshSettings = SurfaceMeshSettings & {
  enabled: boolean;
  backend: 'auto' | 'gpu' | 'cpu';
};

const FLUID_SURFACE_UPDATE_INTERVAL_MS = 0;

const DEFAULT_FLUID_SURFACE_SETTINGS: FluidSurfaceMeshSettings = {
  enabled: true,
  backend: 'auto',
  targetCells: 28,
  adaptiveCells: true,
  maxGridPoints: 70000,
  influenceRadiusMultiplier: 2.4,
  minCellSizeMultiplier: 0.9,
  isoLevel: 0.6,
  autoIsoLevel: true,
};

const DEFAULT_GRANULAR_RADIUS = 0.04;
const DEFAULT_GRAVITY: Vec3Tuple = [0, 0, -9.8];

type NavigatorThemeSettings = {
  backgroundColor: string;
  gridColor: string;
  gridOpacity: number;
  gridThickness: number;
  axisColor?: string;
};

const DEFAULT_NAVIGATOR_THEME: NavigatorThemeSettings = {
  backgroundColor: '#080812',
  gridColor: '#3ba7ff',
  gridOpacity: 0.35,
  gridThickness: 1,
};

export interface SceneShapeSnapshot {
  id: number;
  primitive: Primitive;
  phase: ScenePhase;
  name?: string;
  isInlet?: boolean;
  inletVelocity?: [number, number, number];
  initialVelocity?: [number, number, number];
  rigidMotion?: RigidMotionType;
  rigidDensity?: number;
  cloth?: ClothSettingsSnapshot;
  visible?: boolean;
  position: [number, number, number];
  rotation?: [number, number, number];
  orientation?: [number, number, number, number];
  keyframes?: {
    position?: Array<{ frame: number; value: Vec3Tuple }>;
    rotation?: Array<{ frame: number; value: Vec3Tuple }>;
  };
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
  };
  radius?: number;
  triangles?: Float32Array | number[];
}

export interface SceneEditorOptions {
  onSceneChanged?: (shapes: SceneShapeSnapshot[]) => void;
  getCurrentFrame?: () => number;
  getTimeStep?: () => number;
  isTimelinePlaying?: () => boolean;
  onClothSettingsChanged?: () => void;
  onClothTiming?: (payload: { frame: number; durationMs: number }) => void;
  onFpsUpdate?: (fps: number) => void;
  onTimelineSeek?: (frame: number) => void;
  onPresetLoaded?: (data: any) => void;
  onUnitChanged?: (payload: { unit: SimulationUnit; scale: number; previousScale: number }) => void;
  webgpuDevice?: GPUDevice;
}

export interface SceneDomainDescriptor {
  size: [number, number, number];
  center?: [number, number, number];
  rotation?: [number, number, number];
  padding?: number;
}

export interface NavigatorParticlePayload {
  positions: Float32Array;
  colors?: Float32Array;
  fluidPositions?: Float32Array;
  fluidRadius?: number;
  particleSpacing?: number;
  fluidCount?: number;
  samplePhases?: Uint8Array;
}

export interface RigidBodyTransformPayload {
  id: number;
  position: [number, number, number];
  orientation: [number, number, number, number];
}

export interface SceneEditorHandle {
  updateDomain(domain: SceneDomainDescriptor): void;
  updateParticles(particles: NavigatorParticlePayload | null): void;
  updateRigidBodies(bodies: RigidBodyTransformPayload[] | null): void;
  setNavigatorRealtimeEnabled(enabled: boolean): void;
  setNavigatorTheme(theme: Partial<NavigatorThemeSettings>): void;
  fitNavigatorToScene(): void;
  setGravity(gravity: Vec3Tuple): void;
  exportNavigatorMeshes(
    directoryHandle: FileSystemDirectoryHandle,
    options: {
      frameNumber: number;
      fluidPositions: Float32Array | null;
      fluidRadius: number;
      demPositions: Float32Array | null;
      demRadius: number;
    },
  ): Promise<void>;

  replaceScene(shapes: SceneShapeSnapshot[]): void;
  setTimelineFrame(frame: number): void;
  undo(): void;
  redo(): void;

  getSceneObjectNames(): string[];
  getObjectProperties(name: string): string[];
  setObjectProperty(name: string, property: string, value: number): void;
  exportScene(directoryHandle: FileSystemDirectoryHandle, simSettings: any): Promise<void>;
  importScene(directoryHandle: FileSystemDirectoryHandle, data: any): Promise<void>;

  setPivotPoint(origin: 'object' | 'world'): void;
  moveSelectionToOrigin(): void;
  setSelectionOriginToCenterOfMass(): void;
  setCameraProjection(mode: 'perspective' | 'orthographic'): void;
  closeSelectionSurface(): void;
  voxelizeSelection(voxelSize?: number): void;
}

export interface ClothSettingsSnapshot {
  vertices: Vec3Tuple[];
  edges: [number, number][];
  faces: [number, number, number][];
  pinnedPoints: Vec3Tuple[];
  pinnedVertexIndices: number[];
  massPerVertex: number;
  stretchCompliance: number;
  bendingCompliance: number;
  stretchRelaxation: number;
  bendingRelaxation: number;
  fluidContactCompliance: number;
  volumeCompliance: number;
  pressure: number;
  internalGasDensity: number;
  ambientGasDensity: number;
  angularDamping: number;
}

interface EditorObject {
  id: number;
  primitive: Primitive;
  phase: ScenePhase;
  name?: string;
  isInlet?: boolean;
  inletVelocity?: Vec3Tuple;
  initialVelocity?: Vec3Tuple;
  rigidMotion?: RigidMotionType;
  clothSettings?: ClothSettings;
  visible: boolean;
  mesh: THREE.Mesh;
  edgeHelper?: THREE.LineSegments;
}

interface ClothSettings {
  pinnedVertexIndices: number[];
  massPerVertex: number;
  stretchCompliance: number;
  bendingCompliance: number;
  stretchRelaxation: number;
  bendingRelaxation: number;
  fluidContactCompliance: number;
  volumeCompliance: number;
  pressure: number;
  internalGasDensity: number;
  ambientGasDensity: number;
  angularDamping: number;
}

function applyPhaseColor(object: EditorObject) {
  const material = object.mesh.material as THREE.MeshStandardMaterial | THREE.MeshBasicMaterial;
  const isDomain = object.phase === 'domain';
  const baseOpacity = navigatorObjectOpacityByPhase.get(object.phase) ?? DEFAULT_OBJECT_OPACITY;
  const targetOpacity = isDomain ? 0 : baseOpacity;
  const color = navigatorShadingMode === 'solid'
    ? object.phase === 'rigid'
      ? 0xffffff
      : 0xc8c8c8
    : object.phase === 'rigid'
      ? 0xff914d
      : object.phase === 'dem'
        ? 0xeab308
        : object.phase === 'cloth'
          ? 0xff6fba
          : object.phase === 'outlet'
            ? 0xff4d4d

            : isDomain
              ? 0x22d3ee
              : 0x3ba7ff;
  material.color.set(color);
  material.wireframe = false;
  material.transparent = targetOpacity < 0.99;
  material.opacity = targetOpacity;
  material.visible = !isDomain;
  material.depthWrite = !isDomain && targetOpacity >= 0.95;
  object.mesh.castShadow = !isDomain;
  object.mesh.receiveShadow = !isDomain;
  if (isDomain) {
  }
}

type AxisKey = 'x' | 'y' | 'z';
type TransformAxis = AxisKey | 'uniform' | 'excludeX' | 'excludeY' | 'excludeZ' | 'screen';

interface KeyboardTransformState {
  mode: 'translate' | 'scale' | 'rotate';
  axis: TransformAxis;
  startPointer: { x: number; y: number } | null;
  startCenter: THREE.Vector3;
  dragPlane: THREE.Plane | null;
  startPlaneIntersection: THREE.Vector3 | null;
  startPositions: Map<number, THREE.Vector3>;
  startScales: Map<number, THREE.Vector3>;
  startQuaternions: Map<number, THREE.Quaternion>;
}

function createMaterial() {
  if (navigatorShadingMode === 'material') {
    return new THREE.MeshStandardMaterial({
      color: 0x3ba7ff,
      transparent: true,
      opacity: DEFAULT_OBJECT_OPACITY,
      metalness: 0,
      roughness: 0.5,
      envMapIntensity: 0.25,
    });
  }

  return new THREE.MeshBasicMaterial({
    color: 0xe6e6e6,
    transparent: true,
    opacity: DEFAULT_OBJECT_OPACITY,
  });
}

function formatLabel(object: EditorObject) {
  if (object.name) {
    return object.name;
  }
  return buildDefaultName(object.primitive, object.id);
}

function buildDefaultName(primitive: Primitive, id: number) {
  const typeLabel = {
    box: 'Box',
    sphere: 'Sphere',
    mesh: 'Mesh',
    cylinder: 'Cylinder',
    icosphere: 'Icosphere',
    cone: 'Cone',
    star: 'Star',
    stairs: 'Stairs',
    torus: 'Torus',
    capsule: 'Capsule',
    tube: 'Tube',
    plane: 'Plane',
  }[primitive];
  return `${typeLabel ?? 'Shape'} ${id.toString().padStart(2, '0')}`;
}

function formatDimensions([x, y, z]: Vec3Tuple) {
  const scale = getSimulationUnitScale();
  return `${(x / scale).toFixed(3)} × ${(y / scale).toFixed(3)} × ${(z / scale).toFixed(3)} ${getSimulationUnitKey()}`;
}

type Vec3Tuple = [number, number, number];
type Vec4Tuple = [number, number, number, number];
const DEFAULT_DOMAIN_SIZE: Vec3Tuple = [4, 4, 4];
const DEFAULT_DOMAIN_CENTER: Vec3Tuple = [0, 0, 0];
const DEFAULT_INLET_VELOCITY: Vec3Tuple = [0, 0, -1];

type RotationTrack = {
  cumulative: THREE.Vector3;
  lastWrapped: THREE.Vector3;
};

function worldToUserVec3(vec: THREE.Vector3): Vec3Tuple {
  return [vec.x, vec.y, vec.z];
}

function toDisplayUnits(value: number): number {
  return value / getSimulationUnitScale();
}

function fromDisplayUnits(value: number): number {
  return value * getSimulationUnitScale();
}

const rotationTracker = new Map<number, RotationTrack>();

function unwrapAngleDelta(current: number, previous: number) {
  const delta = current - previous;
  if (delta > Math.PI) {
    return delta - Math.PI * 2;
  }
  if (delta < -Math.PI) {
    return delta + Math.PI * 2;
  }
  return delta;
}

function resetRotationTrack(object: EditorObject) {
  const rotation = new THREE.Vector3(object.mesh.rotation.x, object.mesh.rotation.y, object.mesh.rotation.z);
  rotationTracker.set(object.id, { cumulative: rotation.clone(), lastWrapped: rotation.clone() });
}

function anchorRotationTrack(object: EditorObject) {
  if (!rotationTracker.has(object.id)) {
    resetRotationTrack(object);
    return;
  }
  const entry = rotationTracker.get(object.id)!;
  entry.lastWrapped.set(object.mesh.rotation.x, object.mesh.rotation.y, object.mesh.rotation.z);
}

function updateRotationTrack(object: EditorObject) {
  if (!rotationTracker.has(object.id)) {
    resetRotationTrack(object);
    return;
  }
  const entry = rotationTracker.get(object.id)!;
  const current = object.mesh.rotation;
  const deltaX = unwrapAngleDelta(current.x, entry.lastWrapped.x);
  const deltaY = unwrapAngleDelta(current.y, entry.lastWrapped.y);
  const deltaZ = unwrapAngleDelta(current.z, entry.lastWrapped.z);
  entry.cumulative.add(new THREE.Vector3(deltaX, deltaY, deltaZ));
  entry.lastWrapped.set(current.x, current.y, current.z);
}

function getTrackedRotation(object: EditorObject): Vec3Tuple {
  if (!rotationTracker.has(object.id)) {
    resetRotationTrack(object);
  }
  const entry = rotationTracker.get(object.id)!;
  return [entry.cumulative.x, entry.cumulative.y, entry.cumulative.z];
}

function sanitizeVec3(vec: Vec3Tuple | undefined, fallback: Vec3Tuple = [0, 0, 0]): Vec3Tuple {
  if (!vec || vec.length < 3) {
    return [...fallback];
  }
  const [x, y, z] = vec;
  return [Number.isFinite(x) ? x : fallback[0], Number.isFinite(y) ? y : fallback[1], Number.isFinite(z) ? z : fallback[2]];
}

function isFiniteVector(vec: THREE.Vector3) {
  return Number.isFinite(vec.x) && Number.isFinite(vec.y) && Number.isFinite(vec.z);
}

function sanitizeGeometryPositions(geometry: THREE.BufferGeometry) {
  const positionAttr = geometry.getAttribute('position');
  if (!positionAttr) {
    return;
  }

  let corrected = false;
  for (let i = 0; i < positionAttr.count; i++) {
    const x = positionAttr.getX(i);
    const y = positionAttr.getY(i);
    const z = positionAttr.getZ(i);

    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      positionAttr.setXYZ(i, Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0, Number.isFinite(z) ? z : 0);
      corrected = true;
    }
  }

  if (corrected) {
    positionAttr.needsUpdate = true;
  }
}

function getGeometryCenterOfMass(geometry: THREE.BufferGeometry): THREE.Vector3 | null {
  const positionAttr = geometry.getAttribute('position');
  if (!positionAttr || positionAttr.count === 0) {
    return null;
  }

  const center = new THREE.Vector3();
  for (let i = 0; i < positionAttr.count; i++) {
    center.x += positionAttr.getX(i);
    center.y += positionAttr.getY(i);
    center.z += positionAttr.getZ(i);
  }
  center.multiplyScalar(1 / positionAttr.count);
  if (!Number.isFinite(center.x) || !Number.isFinite(center.y) || !Number.isFinite(center.z)) {
    return null;
  }
  return center;
}

function getObjectSize(editorObject: EditorObject): Vec3Tuple {
  const bounds = new THREE.Box3().setFromObject(editorObject.mesh);
  const min = worldToUserVec3(bounds.min.clone());
  const max = worldToUserVec3(bounds.max.clone());
  return [
    Math.max(0, max[0] - min[0]),
    Math.max(0, max[1] - min[1]),
    Math.max(0, max[2] - min[2]),
  ];
}

function formatVec3(vec: Vec3Tuple) {
  return vec.map((component) => component.toFixed(3)).join(', ');
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

export function initSceneEditor(options: SceneEditorOptions = {}): SceneEditorHandle | null {
  const canvas = document.getElementById('editorCanvas') as HTMLCanvasElement | null;
  if (!canvas) {
    console.warn('Scene editor canvas not found');
    return null;
  }

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });

  function applyRendererQuality() {
    const pixelRatio = navigatorShadingMode === 'material'
      ? Math.min(window.devicePixelRatio, 2)
      : Math.min(window.devicePixelRatio, 1);
    renderer.setPixelRatio(pixelRatio);
  }
  applyRendererQuality();

  const navigatorGizmo = document.getElementById('navigator-gizmo') as HTMLDivElement | null;
  const gizmoScene = new THREE.Scene();
  const gizmoCamera = new THREE.PerspectiveCamera(35, 1, 0.1, 10);
  gizmoCamera.up.set(0, 0, 1);
  const gizmoRenderer = navigatorGizmo
    ? new THREE.WebGLRenderer({ antialias: true, alpha: true })
    : null;
  const gizmoLabelX = navigatorGizmo?.querySelector('.gizmo-x') as HTMLSpanElement | null;
  const gizmoLabelY = navigatorGizmo?.querySelector('.gizmo-y') as HTMLSpanElement | null;
  const gizmoLabelZ = navigatorGizmo?.querySelector('.gizmo-z') as HTMLSpanElement | null;
  if (navigatorGizmo && gizmoRenderer) {
    gizmoRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    gizmoRenderer.setClearColor(0x000000, 0);
    navigatorGizmo.appendChild(gizmoRenderer.domElement);
  }
  const gizmoAxisLength = 0.6;
  const gizmoLabelDistance = gizmoAxisLength + 0.02;
  const gizmoOrigin = new THREE.Vector3(0, 0, -0.12);
  const gizmoAxes = new THREE.AxesHelper(gizmoAxisLength);
  gizmoAxes.position.copy(gizmoOrigin);
  gizmoScene.add(gizmoAxes);
  const gizmoDirection = new THREE.Vector3();
  const gizmoLabelTargetX = new THREE.Vector3(gizmoLabelDistance, 0, 0);
  const gizmoLabelTargetY = new THREE.Vector3(0, gizmoLabelDistance, 0);
  const gizmoLabelTargetZ = new THREE.Vector3(0, 0, gizmoLabelDistance);
  const gizmoLabelWork = new THREE.Vector3();
  const gizmoAxisVector = new THREE.Vector3();
  const gizmoTarget = new THREE.Vector3();

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x080812);

  const perspectiveCamera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  perspectiveCamera.up.set(0, 0, 1);
  perspectiveCamera.position.set(5.5, -4.5, 9.5);
  const orthographicCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
  orthographicCamera.up.set(0, 0, 1);
  orthographicCamera.position.copy(perspectiveCamera.position);
  let camera: THREE.PerspectiveCamera | THREE.OrthographicCamera = perspectiveCamera;

  if (!canvas) return null;
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.object.up.set(0, 0, 1);
  controls.target.set(0, 0, 0.6);
  const defaultNavigatorTarget = new THREE.Vector3(0, 0, 0.6);
  const defaultCameraDirection = new THREE.Vector3()
    .subVectors(perspectiveCamera.position, controls.target)
    .normalize();
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.DOLLY,
    RIGHT: THREE.MOUSE.PAN,
  };
  const gridSize = 100;
  const gridDivisions = 100;
  const grid = new THREE.GridHelper(gridSize, gridDivisions, 0x3ba7ff, 0x1d1d2d);
  grid.material.opacity = 0.35;
  (grid.material as THREE.Material).transparent = true;
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
  const axes = new THREE.AxesHelper(2.5);
  axes.position.z = 0.001;
  axes.renderOrder = 10;
  axes.traverse((child: any) => {
    const line = child as THREE.Line;
    if (line.material) {
      const mat = line.material as THREE.Material;
      mat.depthTest = false;
      mat.depthWrite = false;
    }
  });
  scene.add(axes);

  let navigatorTheme: NavigatorThemeSettings = { ...DEFAULT_NAVIGATOR_THEME };

  const updateAxesHelper = (helper: THREE.AxesHelper, color: string) => {
    helper.traverse((child) => {
      const line = child as THREE.Line;
      if (!line.material) {
        return;
      }
      const material = line.material as THREE.LineBasicMaterial;
      if ('color' in material) {
        material.color.set(color);
      }
      if ('vertexColors' in material) {
        material.vertexColors = false;
      }
      material.needsUpdate = true;
    });
  };

  const applyNavigatorTheme = (theme: Partial<NavigatorThemeSettings>) => {
    const nextTheme = { ...navigatorTheme, ...theme };
    if (nextTheme.backgroundColor !== navigatorTheme.backgroundColor) {
      scene.background = new THREE.Color(nextTheme.backgroundColor);
    }

    const gridNeedsUpdate = nextTheme.gridColor !== navigatorTheme.gridColor
      || nextTheme.gridOpacity !== navigatorTheme.gridOpacity
      || nextTheme.gridThickness !== navigatorTheme.gridThickness;
    if (gridNeedsUpdate) {
      const gridMaterials = Array.isArray(grid.material) ? grid.material : [grid.material];
      gridMaterials.forEach((material) => {
        const gridMaterial = material as THREE.LineBasicMaterial;
        if ('color' in gridMaterial) {
          gridMaterial.color.set(nextTheme.gridColor);
        }
        gridMaterial.opacity = nextTheme.gridOpacity;
        gridMaterial.transparent = nextTheme.gridOpacity < 1;
        gridMaterial.linewidth = nextTheme.gridThickness;
        gridMaterial.needsUpdate = true;
      });
    }

    if (theme.axisColor !== undefined && nextTheme.axisColor) {
      updateAxesHelper(axes, nextTheme.axisColor);
      updateAxesHelper(gizmoAxes, nextTheme.axisColor);
    }

    navigatorTheme = nextTheme;
  };


  let navigatorLights: THREE.Light[] = [];

  refreshLighting();

  const objects: EditorObject[] = [];
  let nextId = 1;
  let selectedObject: EditorObject | null = null;
  let selectedObjects = new Set<number>();
  const getSelectionTargets = () => objects.filter((object) => selectedObjects.has(object.id));
  const refreshPrimarySelection = () => {
    if (selectedObject && selectedObjects.has(selectedObject.id)) {
      return selectedObject;
    }
    const nextId = selectedObjects.values().next().value as number | undefined;
    selectedObject = typeof nextId === 'number'
      ? objects.find((object) => object.id === nextId) ?? null
      : null;
    return selectedObject;
  };
  let currentDomainSize: Vec3Tuple = [0, 0, 0];
  let currentDomainCenter: Vec3Tuple = [0, 0, 0];
  let currentDomainRotation: Vec3Tuple = [0, 0, 0];
  let pivotPoint: 'object' | 'world' = 'object';
  const pivotObject = new THREE.Object3D();
  pivotObject.name = 'rotation-pivot';
  scene.add(pivotObject);
  const centerOfMassMarker = new THREE.Mesh(
    new THREE.SphereGeometry(1, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0xff8c3a, depthTest: false }),
  );
  centerOfMassMarker.name = 'center-of-mass-marker';
  centerOfMassMarker.renderOrder = 3;
  centerOfMassMarker.visible = false;
  scene.add(centerOfMassMarker);

  let pendingHotkey: 'translate' | 'scale' | 'rotate' | null = null;
  let keyboardTransform: KeyboardTransformState | null = null;
  let transformDragging = false;
  let isDirectDragging = false;
  let directDragPointerId: number | null = null;
  const dragPlane = new THREE.Plane();
  const dragOffset = new THREE.Vector3();
  const dragIntersection = new THREE.Vector3();
  const dragPosition = new THREE.Vector3();
  const cameraDirection = new THREE.Vector3();
  const domainLabelBounds = new THREE.Box3();
  const domainLabelTarget = new THREE.Vector3();
  const domainLabelWork = new THREE.Vector3();

  const DEFAULT_CLOTH_SETTINGS: ClothSettings = {
    pinnedVertexIndices: [],
    massPerVertex: 1,
    stretchCompliance: 0,
    bendingCompliance: 0.001,
    stretchRelaxation: 1,
    bendingRelaxation: 1,
    fluidContactCompliance: 0.001,
    volumeCompliance: 0,
    pressure: 0,
    internalGasDensity: 1,
    ambientGasDensity: 1.225,
    angularDamping: 0,
  };

  const history = new HistoryManager();

  const fitNavigatorToScene = () => {
    const bounds = new THREE.Box3();
    let hasBounds = false;
    objects.forEach((object) => {
      if (!object.mesh.visible) {
        return;
      }
      const objectBounds = new THREE.Box3().setFromObject(object.mesh);
      if (objectBounds.isEmpty() || !isFiniteVector(objectBounds.min) || !isFiniteVector(objectBounds.max)) {
        return;
      }
      if (!hasBounds) {
        bounds.copy(objectBounds);
        hasBounds = true;
      } else {
        bounds.union(objectBounds);
      }
    });

    if (!hasBounds) {
      const distance = perspectiveCamera.position.distanceTo(controls.target);
      controls.target.copy(defaultNavigatorTarget);
      const targetCamera = camera;
      targetCamera.position.copy(defaultNavigatorTarget).addScaledVector(defaultCameraDirection, distance);
      targetCamera.up.set(0, 0, 1);
      targetCamera.lookAt(defaultNavigatorTarget);
      if (targetCamera === orthographicCamera) {
        syncOrthographicFrustum(distance, perspectiveCamera.aspect || 1);
      }
      controls.update();
      return;
    }

    const center = new THREE.Vector3();
    bounds.getCenter(center);
    if (!isFiniteVector(center)) {
      return;
    }

    const sphere = new THREE.Sphere();
    bounds.getBoundingSphere(sphere);
    if (!Number.isFinite(sphere.radius)) {
      return;
    }

    const aspect = perspectiveCamera.aspect || 1;
    const fov = THREE.MathUtils.degToRad(perspectiveCamera.fov);
    const horizontalFov = 2 * Math.atan(Math.tan(fov / 2) * aspect);
    const minFov = Math.min(fov, horizontalFov);
    const radius = Math.max(sphere.radius, 0.1);
    const distance = (radius / Math.sin(minFov / 2)) * 1.2;

    const direction = new THREE.Vector3().subVectors(camera.position, controls.target);
    if (direction.lengthSq() < 1e-6) {
      direction.copy(defaultCameraDirection);
    } else {
      direction.normalize();
    }

    const targetCamera = camera;
    controls.target.copy(center);
    targetCamera.position.copy(center).addScaledVector(direction, distance);
    targetCamera.up.set(0, 0, 1);
    targetCamera.lookAt(center);
    if (targetCamera === orthographicCamera) {
      syncOrthographicFrustum(distance, aspect);
    }
    controls.update();
  };

  const getObjectTransformState = (id: number): { position: [number, number, number]; rotation: [number, number, number]; scale: [number, number, number] } => {
    const object = objects.find((o) => o.id === id);
    if (!object) {
      return { position: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] };
    }
    return {
      position: [object.mesh.position.x, object.mesh.position.y, object.mesh.position.z],
      rotation: [object.mesh.rotation.x, object.mesh.rotation.y, object.mesh.rotation.z],
      scale: [object.mesh.scale.x, object.mesh.scale.y, object.mesh.scale.z],
    };
  };

  const applyTransformState = (id: number, state: { position: [number, number, number]; rotation: [number, number, number]; scale: [number, number, number] }) => {
    const object = objects.find((o) => o.id === id);
    if (!object) {
      return;
    }
    object.mesh.position.set(...state.position);
    object.mesh.rotation.set(...state.rotation);
    object.mesh.scale.set(...state.scale);
    resetRotationTrack(object);
    if (selectedObject?.id === id) {
      transformControls.update();
      anchorRotationTrack(object);
    }
    notifySceneChanged();
  };

  const applyAddObject = (snapshot: SceneShapeSnapshot) => {
    addSnapshotToScene(snapshot);
    notifySceneChanged();
  };

  const applyRemoveObject = (id: number) => {
    const object = objects.find((o) => o.id === id);
    if (object) {
      disposeObject(object);
      const index = objects.indexOf(object);
      if (index !== -1) objects.splice(index, 1);
      if (selectedObject?.id === id) selectedObject = null;
      selectedObjects.delete(id);

      if (selectedObject && selectedObjects.size === 1) {
        transformControls.attach(selectedObject.mesh);
        transformControls.visible = true;
      } else {
        transformControls.detach();
        transformControls.visible = false;
      }
      notifySceneChanged();
    }
  };

  type DuplicateObjectData = {
    id: number;
    primitive: Primitive;
    phase: ScenePhase;
    name?: string;
    isInlet?: boolean;
    inletVelocity?: Vec3Tuple;
    initialVelocity?: Vec3Tuple;
    rigidMotion?: RigidMotionType;
    visible: boolean;
    clothSettings?: ClothSettings;
    geometryTemplate: THREE.BufferGeometry;
    sourceGeometryTemplate?: THREE.BufferGeometry;
    voxelSize?: number;
    position: THREE.Vector3;
    quaternion: THREE.Quaternion;
    scale: THREE.Vector3;
    keyframes?: {
      position: Array<{ frame: number; value: Vec3Tuple }>;
      rotation: Array<{ frame: number; value: Vec3Tuple }>;
    };
  };

  const buildDuplicateKeyframes = (sourceId: number) => {
    const tracks = keyframes.get(sourceId);
    if (!tracks) {
      return undefined;
    }
    return {
      position: tracks.position.map((entry) => ({ frame: entry.frame, value: [...entry.value] as Vec3Tuple })),
      rotation: tracks.rotation.map((entry) => ({ frame: entry.frame, value: [...entry.value] as Vec3Tuple })),
    };
  };

  const buildDuplicateData = (object: EditorObject, offset: THREE.Vector3): DuplicateObjectData => {
    const sourceGeometry = object.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined;
    const clothSettings = object.clothSettings
      ? {
        pinnedVertexIndices: [...object.clothSettings.pinnedVertexIndices],
        massPerVertex: object.clothSettings.massPerVertex,
        stretchCompliance: object.clothSettings.stretchCompliance,
        bendingCompliance: object.clothSettings.bendingCompliance,
        stretchRelaxation: object.clothSettings.stretchRelaxation,
        bendingRelaxation: object.clothSettings.bendingRelaxation,
        fluidContactCompliance: object.clothSettings.fluidContactCompliance,
        volumeCompliance: object.clothSettings.volumeCompliance,
        pressure: object.clothSettings.pressure,
        internalGasDensity: object.clothSettings.internalGasDensity,
        ambientGasDensity: object.clothSettings.ambientGasDensity,
        angularDamping: object.clothSettings.angularDamping,
      }
      : undefined;

    const id = nextId++;
    const name = object.name ? `${object.name} Copy` : buildDefaultName(object.primitive, id);
    return {
      id,
      primitive: object.primitive,
      phase: object.phase,
      name,
      isInlet: object.isInlet,
      inletVelocity: object.inletVelocity ? [...object.inletVelocity] as Vec3Tuple : undefined,
      initialVelocity: object.initialVelocity ? [...object.initialVelocity] as Vec3Tuple : undefined,
      rigidMotion: object.rigidMotion,
      visible: object.visible,
      clothSettings,
      geometryTemplate: object.mesh.geometry.clone(),
      sourceGeometryTemplate: sourceGeometry ? sourceGeometry.clone() : undefined,
      voxelSize: typeof object.mesh.userData.voxelSize === 'number' ? object.mesh.userData.voxelSize : undefined,
      position: object.mesh.position.clone().add(offset),
      quaternion: object.mesh.quaternion.clone(),
      scale: object.mesh.scale.clone(),
      keyframes: buildDuplicateKeyframes(object.id),
    };
  };

  const addDuplicateObject = (data: DuplicateObjectData) => {
    const geometry = data.geometryTemplate.clone();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();

    const material = createMaterial();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.visible = data.visible;
    if (data.name) {
      mesh.name = data.name;
    }
    mesh.position.copy(data.position);
    mesh.quaternion.copy(data.quaternion);
    mesh.scale.copy(data.scale);
    mesh.rotation.setFromQuaternion(mesh.quaternion);
    if (data.sourceGeometryTemplate) {
      mesh.userData.sourceGeometry = data.sourceGeometryTemplate.clone();
    }
    if (typeof data.voxelSize === 'number') {
      mesh.userData.voxelSize = data.voxelSize;
    }

    scene.add(mesh);

    const editorObject: EditorObject = {
      id: data.id,
      primitive: data.primitive,
      phase: data.phase,
      name: data.name,
      isInlet: data.isInlet,
      inletVelocity: data.inletVelocity ? [...data.inletVelocity] as Vec3Tuple : undefined,
      initialVelocity: data.initialVelocity ? [...data.initialVelocity] as Vec3Tuple : undefined,
      rigidMotion: data.rigidMotion,
      visible: data.visible,
      clothSettings: data.clothSettings
        ? {
          pinnedVertexIndices: [...data.clothSettings.pinnedVertexIndices],
          massPerVertex: data.clothSettings.massPerVertex,
          stretchCompliance: data.clothSettings.stretchCompliance,
          bendingCompliance: data.clothSettings.bendingCompliance,
          stretchRelaxation: data.clothSettings.stretchRelaxation,
          bendingRelaxation: data.clothSettings.bendingRelaxation,
          fluidContactCompliance: data.clothSettings.fluidContactCompliance,
          volumeCompliance: data.clothSettings.volumeCompliance,
          pressure: data.clothSettings.pressure,
          internalGasDensity: data.clothSettings.internalGasDensity,
          ambientGasDensity: data.clothSettings.ambientGasDensity,
          angularDamping: data.clothSettings.angularDamping,
        }
        : undefined,
      mesh,
    };

    nextId = Math.max(nextId, editorObject.id + 1);
    resetRotationTrack(editorObject);
    applyPhaseColor(editorObject);
    if (data.keyframes) {
      const tracks = ensureKeyframeTracks(editorObject.id);
      tracks.position = data.keyframes.position.map((entry) => ({
        frame: entry.frame,
        value: [...entry.value] as Vec3Tuple,
      }));
      tracks.rotation = data.keyframes.rotation.map((entry) => ({
        frame: entry.frame,
        value: [...entry.value] as Vec3Tuple,
      }));
    }
    objects.push(editorObject);
    return editorObject;
  };

  function applyGeometry(id: number, geometry: THREE.BufferGeometry) {
    const object = objects.find(o => o.id === id);
    if (!object) return;

    if (object.mesh.geometry !== geometry) {
      object.mesh.geometry.dispose();
    }

    object.mesh.geometry = geometry;
    object.mesh.geometry.computeBoundingSphere();
    object.mesh.geometry.computeBoundingBox();

    if (object.id === selectedObject?.id) {
      updateSelectionVisuals();
    }
    notifySceneChanged();
  }

  function applyKeyframes(id: number, tracks: { position: { frame: number; value: [number, number, number] }[]; rotation: { frame: number; value: [number, number, number] }[] }) {
    const object = objects.find(o => o.id === id);
    if (!object) return;

    const existing = ensureKeyframeTracks(id);
    existing.position = tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }));
    existing.rotation = tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }));

    const currentFrame = getCurrentFrameIndex();
    refreshKeyframeHighlightState(currentFrame);
    applyKeyframesAtFrame(currentFrame);
    notifySceneChanged();
  }



  let dragStartTransformState: Map<number, ReturnType<typeof getObjectTransformState>> | null = null;


  type ScenePresetId = string;

  interface ScenePresetDefinition {
    label: string;
    description: string;
    build: () => { domain?: SceneDomainDescriptor; shapes: SceneShapeSnapshot[] };
  }


  const createSnapshotBounds = (size: Vec3Tuple, center: Vec3Tuple) => ({
    min: [center[0] - size[0] * 0.5, center[1] - size[1] * 0.5, center[2] - size[2] * 0.5] as Vec3Tuple,
    max: [center[0] + size[0] * 0.5, center[1] + size[1] * 0.5, center[2] + size[2] * 0.5] as Vec3Tuple,
  });

  const createDomainSnapshot = (domain: SceneDomainDescriptor): SceneShapeSnapshot => {
    const [width, height, depth] = domain.size;
    const center = domain.center ?? [0, 0, height * 0.5];
    return {
      id: nextId++,
      primitive: 'box',
      phase: 'domain',
      name: 'Domain',
      position: center,
      rotation: domain.rotation ?? [0, 0, 0],
      bounds: createSnapshotBounds([width, height, depth], center),
    };
  };

  function seedDefaultDomain() {
    const hasDomain = objects.some((object) => object.phase === 'domain');
    if (hasDomain) {
      return;
    }
    const defaultDomain = createDomainSnapshot({ size: DEFAULT_DOMAIN_SIZE, center: DEFAULT_DOMAIN_CENTER });
    addSnapshotToScene(defaultDomain);
  }


  let editMode = false;
  let editVertexHandles: THREE.Group | null = null;
  let editWireframe: THREE.LineSegments | null = null;
  let editHelperOwner: THREE.Object3D | null = null;
  const editSelectedVertices = new Set<number>();
  const editHandleSize = 0.03;
  const selectedHandleSize = editHandleSize * 1.08;
  const pinnedHandleSize = editHandleSize * 1.15;
  const handleWorldScale = new THREE.Vector3();
  const editHandleMaterial = new THREE.MeshStandardMaterial({ color: 0xffc53d, emissive: 0x332100 });
  const selectedEditHandleMaterial = new THREE.MeshStandardMaterial({ color: 0x7ee0ff, emissive: 0x0d2d44 });
  const pinnedEditHandleMaterial = new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x0b3d52 });
  const editHandleGeometry = new THREE.SphereGeometry(1, 12, 10);
  let vertexDragHandle: THREE.Mesh | null = null;
  let vertexDragPointerId: number | null = null;
  let vertexDragAxis: AxisKey | null = null;
  let vertexMoveHotkey = false;
  let vertexMoveHotkeyAxis: AxisKey | null = null;
  const editDragOffset = new THREE.Vector3();
  const editDragIntersection = new THREE.Vector3();
  const vertexDragStartPosition = new THREE.Vector3();

  let particleGroup: THREE.Group | null = null;
  const particleLayers = new Map<NavigatorParticlePhase, { geometry: THREE.BufferGeometry; material: THREE.PointsMaterial; points: THREE.Points }>();
  type KeyframeTrackEntry = { frame: number; value: Vec3Tuple };
  type KeyframeTrackSet = { position: Array<KeyframeTrackEntry>; rotation: Array<KeyframeTrackEntry> };
  const keyframes = new Map<number, KeyframeTrackSet>();
  let keyframeHoverTarget: 'position' | 'rotation' | null = null;
  let activeKeyframeFrame: number | null = null;
  let draggingKeyframe: {
    pointerId: number;
    originalFrame: number;
    targetFrame: number;
    minFrame: number;
    maxFrame: number;
    element: HTMLDivElement;
    trackRect: DOMRect;
  } | null = null;
  let pendingFrameForPreview: number | null = null;
  let pointerOverViewport = false;
  const pointerScreenPosition = { x: 0, y: 0 };

  const listElement = document.getElementById('shape-list');
  const selectionText = document.getElementById('navigator-selection-text') as HTMLSpanElement | null;
  const selectionSizeLabel = document.getElementById('navigator-selection-size') as HTMLSpanElement | null;
  const domainLabel = document.getElementById('domain-label') as HTMLSpanElement | null;
  const navigatorUnits = document.getElementById('navigator-units') as HTMLDivElement | null;
  const navigatorUnitsSelect = document.getElementById('navigator-units-select') as HTMLSelectElement | null;
  const timelineFrameLabel = document.getElementById('timeline-frame-label') as HTMLSpanElement | null;
  const timelineSlider = document.getElementById('timeline-slider') as HTMLInputElement | null;
  const timelineKeyframeMarks = document.getElementById('timeline-keyframe-marks') as HTMLDivElement | null;
  const navigatorShadingToggle = document.getElementById('navigator-shading-toggle');
  const navigatorShadingButtons = navigatorShadingToggle?.querySelectorAll<HTMLButtonElement>('[data-shading-mode]');
  const shadingVisibilityToggle = document.getElementById('shading-visibility-toggle') as HTMLButtonElement | null;
  const shadingVisibilityPanel = document.getElementById('shading-visibility-panel') as HTMLDivElement | null;
  const objectOpacityInput = document.getElementById('object-opacity') as HTMLInputElement | null;
  const objectOpacityValue = document.getElementById('object-opacity-value') as HTMLSpanElement | null;
  const objectOpacityPhaseList = document.getElementById('object-opacity-phase-list') as HTMLDivElement | null;
  const particleOpacityPhaseList = document.getElementById('particle-opacity-phase-list') as HTMLDivElement | null;
  const particleOpacityInput = document.getElementById('particle-opacity') as HTMLInputElement | null;
  const particleOpacityValue = document.getElementById('particle-opacity-value') as HTMLSpanElement | null;
  const meshOpacityPhaseList = document.getElementById('mesh-opacity-phase-list') as HTMLDivElement | null;
  const meshOpacityInput = document.getElementById('mesh-opacity') as HTMLInputElement | null;
  const meshOpacityValue = document.getElementById('mesh-opacity-value') as HTMLSpanElement | null;
  const transformStatus = document.getElementById('transform-status');
  const positionStatus = document.getElementById('status-position') as HTMLDivElement | null;
  const rotationStatus = document.getElementById('status-rotation') as HTMLDivElement | null;
  const scaleStatus = document.getElementById('status-scale') as HTMLDivElement | null;
  const timelineCurrentFrameInput = document.getElementById('timeline-current-frame') as HTMLInputElement | null;
  const objectPosX = document.getElementById('object-pos-x') as HTMLInputElement | null;
  const objectPosY = document.getElementById('object-pos-y') as HTMLInputElement | null;
  const objectPosZ = document.getElementById('object-pos-z') as HTMLInputElement | null;
  const objectRotX = document.getElementById('object-rot-x') as HTMLInputElement | null;
  const objectRotY = document.getElementById('object-rot-y') as HTMLInputElement | null;
  const objectRotZ = document.getElementById('object-rot-z') as HTMLInputElement | null;
  const objectDimX = document.getElementById('object-dim-x') as HTMLInputElement | null;
  const objectDimY = document.getElementById('object-dim-y') as HTMLInputElement | null;
  const objectDimZ = document.getElementById('object-dim-z') as HTMLInputElement | null;
  const objectScaleX = document.getElementById('object-scale-x') as HTMLInputElement | null;
  const objectScaleY = document.getElementById('object-scale-y') as HTMLInputElement | null;
  const objectScaleZ = document.getElementById('object-scale-z') as HTMLInputElement | null;
  const viewportArea = document.getElementById('viewport-area') as HTMLDivElement | null;
  const selectionBox = document.getElementById('selection-box') as HTMLDivElement | null;
  const addButton = document.getElementById('add-shape') as HTMLButtonElement | null;
  const subdivideFacesButton = document.getElementById('subdivide-faces') as HTMLButtonElement | null;
  const editModeActions = document.getElementById('edit-mode-actions') as HTMLDivElement | null;
  const importCadButton = document.getElementById('import-cad') as HTMLButtonElement | null;
  const cadFileInput = document.getElementById('cad-file-input') as HTMLInputElement | null;
  const primitiveSelect = document.getElementById('shape-type') as HTMLSelectElement | null;
  const presetSelect = document.getElementById('scene-preset') as HTMLSelectElement | null;
  const presetDescription = document.getElementById('scene-preset-description') as HTMLParagraphElement | null;
  const applyPresetButton = document.getElementById('apply-scene-preset') as HTMLButtonElement | null;
  const hotkeyAddMenu = document.getElementById('hotkey-add-menu') as HTMLDivElement | null;
  const phaseOptions: Array<{ value: string; label: string }> = [
    { value: 'fluid', label: 'Fluid' },
    { value: 'inlet:fluid', label: 'Inlet (Fluid)' },
    { value: 'dem', label: 'Granular' },
    { value: 'inlet:dem', label: 'Inlet (Granular)' },
    { value: 'rigid:dynamic', label: 'Rigid (Dynamics)' },
    { value: 'rigid:fixed', label: 'Rigid (Fixed)' },
    { value: 'cloth', label: 'Cloth' },
    { value: 'outlet', label: 'Outlet' },

  ];
  const createPhaseSelect = () => {
    const select = document.createElement('select');
    phaseOptions.forEach(({ value, label }) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      select.appendChild(option);
    });
    return select;
  };
  const inletPanel = document.getElementById('inlet-settings-panel') as HTMLDivElement | null;
  const inletModeSelect = document.getElementById('inlet-mode') as HTMLSelectElement | null;
  const inletVelocityInputs = Array.from(
    document.querySelectorAll('#inlet-velocity-inputs input'),
  ) as HTMLInputElement[];
  const inletHint = document.getElementById('inlet-settings-hint') as HTMLParagraphElement | null;
  const objectOpacityPhaseButtons = new Map<ScenePhase, HTMLButtonElement>();
  const objectOpacityPhaseValues = new Map<ScenePhase, HTMLSpanElement>();
  const particleOpacityPhaseButtons = new Map<ScenePhase, HTMLButtonElement>();
  const particleOpacityPhaseValues = new Map<ScenePhase, HTMLSpanElement>();
  const meshOpacityPhaseButtons = new Map<ScenePhase, HTMLButtonElement>();
  const meshOpacityPhaseValues = new Map<ScenePhase, HTMLSpanElement>();
  let listRefreshPending = false;

  if (navigatorUnitsSelect) {
    navigatorUnitsSelect.value = getSimulationUnitKey();
    navigatorUnitsSelect.addEventListener('change', () => {
      const previousScale = getSimulationUnitScale();
      const selected = navigatorUnitsSelect.value as SimulationUnit;
      const nextUnit = setSimulationUnit(selected);
      navigatorUnitsSelect.value = nextUnit.key;
      updateSelectionVisuals();
      options.onUnitChanged?.({
        unit: nextUnit.key,
        scale: nextUnit.scale,
        previousScale,
      });
    });
  }

  const quickAddOptions: Array<{ primitive: Primitive; label: string; description: string }> = [
    { primitive: 'box', label: 'Box', description: '' },
    { primitive: 'sphere', label: 'Sphere', description: '' },
    { primitive: 'cylinder', label: 'Cylinder', description: '' },
    { primitive: 'icosphere', label: 'Icosphere', description: '' },
    { primitive: 'cone', label: 'Cone', description: '' },
    { primitive: 'star', label: 'Star', description: '' },
    { primitive: 'stairs', label: 'Stairs', description: '' },
    { primitive: 'capsule', label: 'Capsule', description: '' },
    { primitive: 'torus', label: 'Torus', description: '' },
    { primitive: 'tube', label: 'Tube', description: '' },
    { primitive: 'plane', label: 'Plane', description: '' },
  ];


  const clothPanel = document.getElementById('cloth-settings-panel') as HTMLElement | null;
  const clothPinnedInput = document.getElementById('cloth-pinned-vertices') as HTMLInputElement | null;
  const clothPinButton = document.getElementById('cloth-pin-selection') as HTMLButtonElement | null;
  const clothMassInput = document.getElementById('cloth-mass') as HTMLInputElement | null;
  const clothStretchComplianceInput = document.getElementById('cloth-stretch-compliance') as HTMLInputElement | null;
  const clothBendingComplianceInput = document.getElementById('cloth-bending-compliance') as HTMLInputElement | null;
  const clothStretchRelaxInput = document.getElementById('cloth-stretch-relaxation') as HTMLInputElement | null;
  const clothVolumeComplianceInput = document.getElementById('cloth-volume-compliance') as HTMLInputElement | null;
  const clothPressureInput = document.getElementById('cloth-pressure') as HTMLInputElement | null;
  const clothInternalGasDensityInput = document.getElementById('cloth-internal-gas-density') as HTMLInputElement | null;
  const clothAmbientGasDensityInput = document.getElementById('cloth-ambient-gas-density') as HTMLInputElement | null;
  const clothAngularDampingInput = document.getElementById('cloth-angular-damping') as HTMLInputElement | null;
  const clothBendingRelaxInput = document.getElementById('cloth-bending-relaxation') as HTMLInputElement | null;
  const clothFluidComplianceInput = document.getElementById('cloth-fluid-compliance') as HTMLInputElement | null;
  let clothPanelTarget: EditorObject | null = null;
  const fluidSurfaceEnabledInput = document.getElementById('fluid-surface-enabled') as HTMLInputElement | null;
  const fluidSurfaceBackendInput = document.getElementById('fluid-surface-backend') as HTMLSelectElement | null;
  const fluidSurfaceTargetCellsInput = document.getElementById('fluid-surface-target-cells') as HTMLInputElement | null;
  const fluidSurfaceAdaptiveCellsInput = document.getElementById('fluid-surface-adaptive-cells') as HTMLInputElement | null;
  const fluidSurfaceMaxGridInput = document.getElementById('fluid-surface-max-grid') as HTMLInputElement | null;
  const fluidSurfaceInfluenceInput = document.getElementById('fluid-surface-influence') as HTMLInputElement | null;
  const fluidSurfaceCellSizeInput = document.getElementById('fluid-surface-cell-size') as HTMLInputElement | null;
  const fluidSurfaceIsoInput = document.getElementById('fluid-surface-iso') as HTMLInputElement | null;
  const granularMeshEnabledInput = document.getElementById('granular-mesh-enabled') as HTMLInputElement | null;
  const fluidSurfaceSettings: FluidSurfaceMeshSettings = { ...DEFAULT_FLUID_SURFACE_SETTINGS };

  type ClothSimulation = {
    solver: XPBDClothSolver;
    geometry: THREE.BufferGeometry;
    positionAttr: THREE.BufferAttribute;
    geometryToClothIndex: number[];
    worldToLocal: THREE.Matrix4;
    localToWorld: THREE.Matrix4;
  };

  const clothSimulations = new Map<number, ClothSimulation>();
  const clothFrameCache = new Map<number, Map<number, Float32Array>>();
  const clothFrameApplication = new Map<number, number>();
  let clothGravity: Vec3Tuple = [...DEFAULT_GRAVITY];
  let navigatorFluidSamples: { positions: Float32Array; radius: number } | null = null;
  let navigatorFluidSurfaceMesh: THREE.Mesh | null = null;
  let navigatorFluidSurfaceGeometry: THREE.BufferGeometry | null = null;
  let navigatorFluidSurfaceUpdateTime = 0;
  let navigatorFluidSurfaceWorker: Worker | null = null;
  let navigatorFluidSurfaceGpu: FluidSurfaceMeshGPU | null = null;
  let navigatorFluidSurfaceRequestId = 0;
  let navigatorFluidSurfacePendingId = 0;
  let navigatorFluidSurfaceInFlight = false;
  const fluidSurfaceRequestResolvers = new Map<number, (vertices: Float32Array | null) => void>();
  let navigatorGranularMesh: THREE.InstancedMesh | null = null;
  let navigatorGranularGeometry: THREE.IcosahedronGeometry | null = null;
  let navigatorGranularMaterial: THREE.MeshStandardMaterial | null = null;
  let navigatorGranularMeshCapacity = 0;
  let navigatorGranularRadius = DEFAULT_GRANULAR_RADIUS;
  let navigatorRealtimeEnabled = false;
  let navigatorGranularMeshEnabled = true;
  const CLOTH_TIMELINE_DT = 1 / 60;
  const getClothTimeStep = () => {
    const step = options.getTimeStep?.();
    return Number.isFinite(step) && step > 0 ? step : CLOTH_TIMELINE_DT;
  };

  subdivideFacesButton?.addEventListener('click', () => {
    subdivideSelectedObjectFaces();
  });

  navigatorShadingButtons?.forEach((button) => {
    button.addEventListener('click', () => {
      const mode = button.dataset.shadingMode as NavigatorShadingMode | undefined;
      if (mode) {
        setNavigatorShadingMode(mode);
      }
    });
  });

  const cameraClipSlider = document.getElementById('camera-clip-slider') as HTMLInputElement | null;
  const cameraClipValue = document.getElementById('camera-clip-value') as HTMLSpanElement | null;

  if (cameraClipSlider) {
    cameraClipSlider.addEventListener('input', () => {
      const far = parseFloat(cameraClipSlider.value);
      perspectiveCamera.far = far;
      orthographicCamera.far = far;
      perspectiveCamera.updateProjectionMatrix();
      orthographicCamera.updateProjectionMatrix();
      if (cameraClipValue) {
        cameraClipValue.textContent = far.toFixed(0);
      }
    });


    const currentFar = parseFloat(cameraClipSlider.value);
    if (Number.isFinite(currentFar)) {
      perspectiveCamera.far = currentFar;
      orthographicCamera.far = currentFar;
      perspectiveCamera.updateProjectionMatrix();
      orthographicCamera.updateProjectionMatrix();
    }
  }

  const applyFluidSurfaceSettingsFromInputs = () => {
    if (fluidSurfaceEnabledInput) {
      fluidSurfaceSettings.enabled = fluidSurfaceEnabledInput.checked;
    }
    if (fluidSurfaceBackendInput) {
      const value = fluidSurfaceBackendInput.value;
      let backend: FluidSurfaceMeshSettings['backend'] = 'auto';
      if (value === 'cpu' || value === 'gpu' || value === 'auto') {
        backend = value;
      }
      if (backend === 'gpu' && !options.webgpuDevice) {
        backend = 'cpu';
        fluidSurfaceBackendInput.value = backend;
      }
      fluidSurfaceSettings.backend = backend;
    }
    if (fluidSurfaceTargetCellsInput) {
      const value = Number(fluidSurfaceTargetCellsInput.value);
      fluidSurfaceSettings.targetCells = Number.isFinite(value) ? Math.max(4, Math.round(value)) : DEFAULT_FLUID_SURFACE_SETTINGS.targetCells;
    }
    if (fluidSurfaceAdaptiveCellsInput) {
      fluidSurfaceSettings.adaptiveCells = fluidSurfaceAdaptiveCellsInput.checked;
    }
    if (fluidSurfaceMaxGridInput) {
      const value = Number(fluidSurfaceMaxGridInput.value);
      fluidSurfaceSettings.maxGridPoints = Number.isFinite(value) ? Math.max(1000, Math.round(value)) : DEFAULT_FLUID_SURFACE_SETTINGS.maxGridPoints;
    }
    if (fluidSurfaceInfluenceInput) {
      const value = Number(fluidSurfaceInfluenceInput.value);
      fluidSurfaceSettings.influenceRadiusMultiplier = Number.isFinite(value) ? Math.max(0.1, value) : DEFAULT_FLUID_SURFACE_SETTINGS.influenceRadiusMultiplier;
    }
    if (fluidSurfaceCellSizeInput) {
      const value = Number(fluidSurfaceCellSizeInput.value);
      fluidSurfaceSettings.minCellSizeMultiplier = Number.isFinite(value) ? Math.max(0.1, value) : DEFAULT_FLUID_SURFACE_SETTINGS.minCellSizeMultiplier;
    }
    if (fluidSurfaceIsoInput) {
      const value = Number(fluidSurfaceIsoInput.value);
      fluidSurfaceSettings.isoLevel = Number.isFinite(value) ? Math.max(0.05, value) : DEFAULT_FLUID_SURFACE_SETTINGS.isoLevel;
    }
    fluidSurfaceSettings.autoIsoLevel = true;
    if (!fluidSurfaceSettings.enabled) {
      disposeNavigatorFluidSurface();
    } else if (navigatorFluidSamples) {
      updateNavigatorFluidSurface(navigatorFluidSamples, true);
    }
  };

  const applyGranularMeshEnabledFromInputs = () => {
    if (granularMeshEnabledInput) {
      navigatorGranularMeshEnabled = granularMeshEnabledInput.checked;
    }
    if (!navigatorGranularMeshEnabled) {
      disposeNavigatorGranularMesh();
    }
  };

  const applyMeshSettingsFromData = (meshSettings: any) => {
    if (!meshSettings || typeof meshSettings !== 'object') {
      return;
    }

    const fluidSettings = meshSettings.fluidSurface;
    if (fluidSettings && typeof fluidSettings === 'object') {
      if (fluidSurfaceEnabledInput && typeof fluidSettings.enabled === 'boolean') {
        fluidSurfaceEnabledInput.checked = fluidSettings.enabled;
      }
      if (fluidSurfaceBackendInput && typeof fluidSettings.backend === 'string') {
        fluidSurfaceBackendInput.value = fluidSettings.backend;
      }
      if (fluidSurfaceTargetCellsInput && Number.isFinite(fluidSettings.targetCells)) {
        fluidSurfaceTargetCellsInput.value = String(fluidSettings.targetCells);
      }
      if (fluidSurfaceAdaptiveCellsInput && typeof fluidSettings.adaptiveCells === 'boolean') {
        fluidSurfaceAdaptiveCellsInput.checked = fluidSettings.adaptiveCells;
      }
      if (fluidSurfaceMaxGridInput && Number.isFinite(fluidSettings.maxGridPoints)) {
        fluidSurfaceMaxGridInput.value = String(fluidSettings.maxGridPoints);
      }
      if (fluidSurfaceInfluenceInput && Number.isFinite(fluidSettings.influenceRadiusMultiplier)) {
        fluidSurfaceInfluenceInput.value = String(fluidSettings.influenceRadiusMultiplier);
      }
      if (fluidSurfaceCellSizeInput && Number.isFinite(fluidSettings.minCellSizeMultiplier)) {
        fluidSurfaceCellSizeInput.value = String(fluidSettings.minCellSizeMultiplier);
      }
      if (fluidSurfaceIsoInput && Number.isFinite(fluidSettings.isoLevel)) {
        fluidSurfaceIsoInput.value = String(fluidSettings.isoLevel);
      }
    }

    if (granularMeshEnabledInput && typeof meshSettings.granularMeshEnabled === 'boolean') {
      granularMeshEnabledInput.checked = meshSettings.granularMeshEnabled;
    }

    applyFluidSurfaceSettingsFromInputs();
    applyGranularMeshEnabledFromInputs();
  };


  [
    fluidSurfaceEnabledInput,
    fluidSurfaceBackendInput,
    fluidSurfaceTargetCellsInput,
    fluidSurfaceAdaptiveCellsInput,
    fluidSurfaceMaxGridInput,
    fluidSurfaceInfluenceInput,
    fluidSurfaceCellSizeInput,
    fluidSurfaceIsoInput,
  ].forEach((input) => {
    input?.addEventListener('change', applyFluidSurfaceSettingsFromInputs);
  });
  granularMeshEnabledInput?.addEventListener('change', applyGranularMeshEnabledFromInputs);


  if (fluidSurfaceBackendInput && !options.webgpuDevice) {
    const gpuOption = fluidSurfaceBackendInput.querySelector('option[value="gpu"]');
    if (gpuOption) {
      gpuOption.disabled = true;
    }
  }

  applyFluidSurfaceSettingsFromInputs();
  applyGranularMeshEnabledFromInputs();

  function closeShadingPanel() {
    shadingVisibilityPanel?.classList.remove('visible');
    shadingVisibilityToggle?.setAttribute('aria-expanded', 'false');
  }

  shadingVisibilityToggle?.addEventListener('click', (event) => {
    event.stopPropagation();
    const willOpen = !shadingVisibilityPanel?.classList.contains('visible');
    if (willOpen) {
      shadingVisibilityPanel?.classList.add('visible');
    } else {
      shadingVisibilityPanel?.classList.remove('visible');
    }
    shadingVisibilityToggle.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
  });

  const formatOpacityValue = (value: number) => `${Math.round(value * 100)}%`;

  function bindOpacityPhaseButtons(
    container: HTMLDivElement | null,
    buttonMap: Map<ScenePhase, HTMLButtonElement>,
    valueMap: Map<ScenePhase, HTMLSpanElement>,
    onSelect: (phase: ScenePhase) => void,
  ) {
    if (!container) {
      return;
    }

    const buttons = container.querySelectorAll<HTMLButtonElement>('.opacity-phase-button[data-phase]');
    buttons.forEach((button) => {
      const phase = button.dataset.phase as ScenePhase | undefined;
      if (!phase) {
        return;
      }
      const valueLabel = button.querySelector<HTMLSpanElement>('[data-phase-value]');
      if (valueLabel) {
        valueMap.set(phase, valueLabel);
      }
      buttonMap.set(phase, button);
      button.addEventListener('click', () => {
        onSelect(phase);
      });
    });
  }

  const resolveActiveOpacityPhase = (
    buttonMap: Map<ScenePhase, HTMLButtonElement>,
    fallback: ScenePhase,
  ) => {
    const first = buttonMap.keys().next();
    return first.done ? fallback : first.value;
  };

  function bindTransformInput(
    input: HTMLInputElement | null,
    getter: (obj: EditorObject) => number,
    setter: (obj: EditorObject, val: number) => void,
    converter?: {
      toDisplay?: (value: number) => number;
      fromDisplay?: (value: number) => number;
    },
  ) {
    if (!input) return;
    const toDisplay = converter?.toDisplay ?? ((value: number) => value);
    const fromDisplay = converter?.fromDisplay ?? ((value: number) => value);

    let isScrubbing = false;
    let startX = 0;
    let startValue = 0;
    let beforeState: ReturnType<typeof getObjectTransformState> | null = null;
    let wasFocusedOnDown = false;
    const movementThreshold = 3;
    const inputGroup = input.closest('.transform-input-group');
    const getStepPrecision = (step: number) => {
      if (!Number.isFinite(step) || step <= 0) return 0;
      const stepText = step.toString();
      const exponentIndex = stepText.indexOf('e-');
      if (exponentIndex !== -1) {
        const exponent = Number.parseInt(stepText.slice(exponentIndex + 2), 10);
        return Number.isFinite(exponent) ? exponent : 0;
      }
      const decimalIndex = stepText.indexOf('.');
      return decimalIndex === -1 ? 0 : stepText.length - decimalIndex - 1;
    };
    const snapToStep = (value: number, step: number) => {
      if (!Number.isFinite(step) || step <= 0) return value;
      const precision = getStepPrecision(step);
      const snapped = Math.round(value / step) * step;
      return Number(snapped.toFixed(precision));
    };

    input.addEventListener('focus', () => {
      input.select();
    });

    input.addEventListener('change', () => {
      if (isScrubbing) return;
      if (!selectedObject) return;
      const currentDisplay = Number.parseFloat(input.value);
      if (!Number.isFinite(currentDisplay)) return;
      const current = fromDisplay(currentDisplay);
      if (!Number.isFinite(current)) return;

      const previous = getter(selectedObject);
      if (Math.abs(current - previous) < 1e-4) return;

      const preState = getObjectTransformState(selectedObject.id);
      setter(selectedObject, current);
      const postState = getObjectTransformState(selectedObject.id);

      history.push(new TransformAction(
        selectedObject.id,
        preState,
        postState,
        applyTransformState,
      ));
      notifySceneChanged();
    });

    const onPointerDown = (e: PointerEvent) => {
      if (!selectedObject) return;
      if (e.button !== 0) return;

      wasFocusedOnDown = (document.activeElement === input);

      if (!wasFocusedOnDown) {
        e.preventDefault();
      }

      isScrubbing = false;
      startX = e.clientX;
      startValue = Number.parseFloat(input.value);
      if (!Number.isFinite(startValue)) {
        startValue = toDisplay(getter(selectedObject));
      }
      beforeState = getObjectTransformState(selectedObject.id);

      if (inputGroup) {
        inputGroup.classList.add('dragging');
        inputGroup.classList.remove('drag-left', 'drag-right');
      }

      input.setPointerCapture(e.pointerId);
      e.stopPropagation();
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!selectedObject || wasFocusedOnDown) return;

      const deltaX = e.clientX - startX;

      if (!isScrubbing) {
        if (Math.abs(deltaX) > movementThreshold && input.hasPointerCapture(e.pointerId)) {
          isScrubbing = true;
          input.classList.add('scrubbing');
        } else {
          return;
        }
      }

      if (deltaX === 0) return;

      const step = Number.parseFloat(input.step) || 0.1;
      const sensitivity = step;
      const direction = deltaX < 0 ? 'left' : 'right';

      if (inputGroup) {
        inputGroup.classList.toggle('drag-left', direction === 'left');
        inputGroup.classList.toggle('drag-right', direction === 'right');
      }

      const newValue = snapToStep(startValue + deltaX * sensitivity, step);

      setter(selectedObject, fromDisplay(newValue));

      const appliedValue = snapToStep(toDisplay(getter(selectedObject)), step);
      const precision = getStepPrecision(step);
      input.value = appliedValue.toFixed(precision);

      notifySceneChanged();
    };

    const onPointerUp = (e: PointerEvent) => {
      if (input.hasPointerCapture(e.pointerId)) {
        input.releasePointerCapture(e.pointerId);
      }

      if (isScrubbing) {
        isScrubbing = false;
        input.classList.remove('scrubbing');

        if (beforeState && selectedObject) {
          const afterState = getObjectTransformState(selectedObject.id);
          history.push(new TransformAction(
            selectedObject.id,
            beforeState,
            afterState,
            applyTransformState,
          ));
        }
      } else if (!wasFocusedOnDown && document.activeElement !== input) {
        input.focus();
      }

      beforeState = null;
      if (inputGroup) {
        inputGroup.classList.remove('dragging', 'drag-left', 'drag-right');
      }
    };

    input.addEventListener('pointerdown', onPointerDown);
    input.addEventListener('pointermove', onPointerMove);
    input.addEventListener('pointerup', onPointerUp);

    input.addEventListener('keydown', (e) => e.stopPropagation());
    input.addEventListener('click', (e) => e.stopPropagation());
  }

  function bindNumberScrubInput(input: HTMLInputElement) {
    let isScrubbing = false;
    let startX = 0;
    let startValue = 0;
    let wasFocusedOnDown = false;
    const movementThreshold = 3;
    const getStepPrecision = (step: number) => {
      if (!Number.isFinite(step) || step <= 0) return 0;
      const stepText = step.toString();
      const exponentIndex = stepText.indexOf('e-');
      if (exponentIndex !== -1) {
        const exponent = Number.parseInt(stepText.slice(exponentIndex + 2), 10);
        return Number.isFinite(exponent) ? exponent : 0;
      }
      const decimalIndex = stepText.indexOf('.');
      return decimalIndex === -1 ? 0 : stepText.length - decimalIndex - 1;
    };
    const snapToStep = (value: number, step: number) => {
      if (!Number.isFinite(step) || step <= 0) return value;
      const precision = getStepPrecision(step);
      const snapped = Math.round(value / step) * step;
      return Number(snapped.toFixed(precision));
    };

    input.addEventListener('focus', () => {
      input.select();
    });

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;

      wasFocusedOnDown = (document.activeElement === input);
      if (!wasFocusedOnDown) {
        e.preventDefault();
      }

      isScrubbing = false;
      startX = e.clientX;
      startValue = Number.parseFloat(input.value);
      if (!Number.isFinite(startValue)) {
        startValue = 0;
      }

      input.classList.add('dragging');
      input.classList.remove('drag-left', 'drag-right');

      input.setPointerCapture(e.pointerId);
      e.stopPropagation();
    };

    const onPointerMove = (e: PointerEvent) => {
      if (wasFocusedOnDown) return;
      if (!input.hasPointerCapture(e.pointerId)) return;

      const deltaX = e.clientX - startX;

      if (!isScrubbing) {
        if (Math.abs(deltaX) > movementThreshold) {
          isScrubbing = true;
          input.classList.add('scrubbing');
        } else {
          return;
        }
      }

      if (deltaX === 0) return;

      const step = Number.parseFloat(input.step) || 0.1;
      const sensitivity = step;
      const newValue = snapToStep(startValue + deltaX * sensitivity, step);
      const direction = deltaX < 0 ? 'left' : 'right';

      input.classList.toggle('drag-left', direction === 'left');
      input.classList.toggle('drag-right', direction === 'right');

      const precision = getStepPrecision(step);
      input.value = newValue.toFixed(precision);
      input.dispatchEvent(new Event('input', { bubbles: true }));
    };

    const onPointerUp = (e: PointerEvent) => {
      if (input.hasPointerCapture(e.pointerId)) {
        input.releasePointerCapture(e.pointerId);
      }

      if (isScrubbing) {
        isScrubbing = false;
        input.classList.remove('scrubbing');
        input.dispatchEvent(new Event('change', { bubbles: true }));
      } else if (!wasFocusedOnDown && document.activeElement !== input) {
        input.focus();
      }

      input.classList.remove('dragging', 'drag-left', 'drag-right');
    };

    input.addEventListener('pointerdown', onPointerDown);
    input.addEventListener('pointermove', onPointerMove);
    input.addEventListener('pointerup', onPointerUp);
    input.addEventListener('keydown', (e) => e.stopPropagation());
    input.addEventListener('click', (e) => e.stopPropagation());
  }

  function enhanceNumberInput(input: HTMLInputElement) {
    if (input.closest('.scrub-input')) {
      return;
    }

    const wrapper = document.createElement('span');
    wrapper.classList.add('scrub-input');

    const parent = input.parentElement;
    if (!parent) {
      return;
    }

    parent.insertBefore(wrapper, input);
    wrapper.appendChild(input);

    const leftButton = document.createElement('button');
    leftButton.type = 'button';
    leftButton.classList.add('scrub-step', 'scrub-step-left');
    leftButton.setAttribute('aria-label', 'Decrease value');

    const rightButton = document.createElement('button');
    rightButton.type = 'button';
    rightButton.classList.add('scrub-step', 'scrub-step-right');
    rightButton.setAttribute('aria-label', 'Increase value');

    const handleStep = (direction: 'up' | 'down') => {
      if (direction === 'up') {
        input.stepUp();
      } else {
        input.stepDown();
      }
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
      input.focus();
    };

    leftButton.addEventListener('click', (event) => {
      event.preventDefault();
      handleStep('down');
    });

    rightButton.addEventListener('click', (event) => {
      event.preventDefault();
      handleStep('up');
    });

    wrapper.appendChild(leftButton);
    wrapper.appendChild(rightButton);
  }

  const positionConverter = { toDisplay: toDisplayUnits, fromDisplay: fromDisplayUnits };
  bindTransformInput(objectPosX, (o) => o.mesh.position.x, (o, v) => o.mesh.position.x = v, positionConverter);
  bindTransformInput(objectPosY, (o) => o.mesh.position.y, (o, v) => o.mesh.position.y = v, positionConverter);
  bindTransformInput(objectPosZ, (o) => o.mesh.position.z, (o, v) => o.mesh.position.z = v, positionConverter);

  function applyOrbitalRotation(o: EditorObject, axis: THREE.Vector3, deltaRad: number) {
    pivotObject.position.set(0, 0, 0);
    pivotObject.rotation.set(0, 0, 0);
    pivotObject.scale.set(1, 1, 1);
    pivotObject.updateMatrixWorld(true);

    pivotObject.rotateOnWorldAxis(axis, deltaRad);
    pivotObject.updateMatrixWorld(true);

    o.mesh.position.applyMatrix4(pivotObject.matrixWorld);
    o.mesh.quaternion.premultiply(pivotObject.quaternion);
    o.mesh.rotation.setFromQuaternion(o.mesh.quaternion);
    updateRotationTrack(o);
  }

  function applyWorldAxisRotation(o: EditorObject, axis: THREE.Vector3, deltaRad: number) {
    const deltaQuat = new THREE.Quaternion().setFromAxisAngle(axis, deltaRad);
    o.mesh.quaternion.premultiply(deltaQuat);
    o.mesh.rotation.setFromQuaternion(o.mesh.quaternion);
    updateRotationTrack(o);
  }

  function applyOrbitalScale(o: EditorObject, axisIndex: number, newVal: number) {
    if (pivotPoint === 'world') {
      const currentScale = o.mesh.scale.getComponent(axisIndex);
      if (Math.abs(currentScale) > 1e-6) {
        const factor = newVal / currentScale;
        const currentPos = o.mesh.position.getComponent(axisIndex);
        o.mesh.position.setComponent(axisIndex, currentPos * factor);
      }
    }
    o.mesh.scale.setComponent(axisIndex, newVal);
  }

  function applyDimensionScale(o: EditorObject, axisIndex: number, targetDimension: number) {
    const dimensions = getObjectSize(o);
    const currentDimension = dimensions[axisIndex];
    if (currentDimension <= 1e-6) {
      return;
    }
    const currentScale = o.mesh.scale.getComponent(axisIndex);
    const nextScale = currentScale * (targetDimension / currentDimension);
    if (!Number.isFinite(nextScale)) {
      return;
    }
    applyOrbitalScale(o, axisIndex, nextScale);
  }

  bindTransformInput(objectRotX,
    (o) => THREE.MathUtils.radToDeg(getTrackedRotation(o)[0]),
    (o, v) => {
      const current = getTrackedRotation(o);
      const valRad = THREE.MathUtils.degToRad(v);
      if (pivotPoint === 'world') {
        const delta = valRad - current[0];
        applyOrbitalRotation(o, axisVectors.x, delta);
      } else {
        const delta = valRad - current[0];
        applyWorldAxisRotation(o, axisVectors.x, delta);
      }
    },
  );
  bindTransformInput(objectRotY,
    (o) => THREE.MathUtils.radToDeg(getTrackedRotation(o)[1]),
    (o, v) => {
      const current = getTrackedRotation(o);
      const valRad = THREE.MathUtils.degToRad(v);
      if (pivotPoint === 'world') {
        const delta = valRad - current[1];
        applyOrbitalRotation(o, axisVectors.y, delta);
      } else {
        const delta = valRad - current[1];
        applyWorldAxisRotation(o, axisVectors.y, delta);
      }
    },
  );
  bindTransformInput(objectRotZ,
    (o) => THREE.MathUtils.radToDeg(getTrackedRotation(o)[2]),
    (o, v) => {
      const current = getTrackedRotation(o);
      const valRad = THREE.MathUtils.degToRad(v);
      if (pivotPoint === 'world') {
        const delta = valRad - current[2];
        applyOrbitalRotation(o, axisVectors.z, delta);
      } else {
        const delta = valRad - current[2];
        applyWorldAxisRotation(o, axisVectors.z, delta);
      }
    },
  );

  bindTransformInput(objectScaleX, (o) => o.mesh.scale.x, (o, v) => applyOrbitalScale(o, 0, v));
  bindTransformInput(objectScaleY, (o) => o.mesh.scale.y, (o, v) => applyOrbitalScale(o, 1, v));
  bindTransformInput(objectScaleZ, (o) => o.mesh.scale.z, (o, v) => applyOrbitalScale(o, 2, v));

  const dimensionConverter = { toDisplay: toDisplayUnits, fromDisplay: fromDisplayUnits };
  bindTransformInput(objectDimX, (o) => getObjectSize(o)[0], (o, v) => applyDimensionScale(o, 0, v), dimensionConverter);
  bindTransformInput(objectDimY, (o) => getObjectSize(o)[1], (o, v) => applyDimensionScale(o, 1, v), dimensionConverter);
  bindTransformInput(objectDimZ, (o) => getObjectSize(o)[2], (o, v) => applyDimensionScale(o, 2, v), dimensionConverter);

  const numberInputs = document.querySelectorAll<HTMLInputElement>("input[type='number']");
  numberInputs.forEach((input) => {
    enhanceNumberInput(input);
  });

  const scrubContainers = document.querySelectorAll<HTMLElement>(
    '#main-simulation-panel, .phase-panel, #fluid-mesh-panel, #granular-mesh-panel, #timeline-panel, #export-menu-dropdown, #settings-menu-dropdown',
  );
  scrubContainers.forEach((container) => {
    const inputs = container.querySelectorAll<HTMLInputElement>("input[type='number']");
    inputs.forEach((input) => {
      if (input.closest('#transform-status')) {
        return;
      }
      bindNumberScrubInput(input);
    });
  });

  const exportFpsInput = document.getElementById('export-fps') as HTMLInputElement | null;
  if (exportFpsInput) {
    enhanceNumberInput(exportFpsInput);
    bindNumberScrubInput(exportFpsInput);
  }

  const voxelizeSizeInput = document.getElementById('voxelize-size') as HTMLInputElement | null;
  if (voxelizeSizeInput) {
    enhanceNumberInput(voxelizeSizeInput);
    bindNumberScrubInput(voxelizeSizeInput);
  }

  bindOpacityPhaseButtons(objectOpacityPhaseList, objectOpacityPhaseButtons, objectOpacityPhaseValues, (phase) => {
    activeObjectOpacityPhase = phase;
    syncShadingControls();
  });

  bindOpacityPhaseButtons(particleOpacityPhaseList, particleOpacityPhaseButtons, particleOpacityPhaseValues, (phase) => {
    activeParticleOpacityPhase = phase;
    syncShadingControls();
  });

  bindOpacityPhaseButtons(meshOpacityPhaseList, meshOpacityPhaseButtons, meshOpacityPhaseValues, (phase) => {
    activeMeshOpacityPhase = phase;
    syncShadingControls();
  });

  activeObjectOpacityPhase = resolveActiveOpacityPhase(objectOpacityPhaseButtons, activeObjectOpacityPhase);
  activeParticleOpacityPhase = resolveActiveOpacityPhase(particleOpacityPhaseButtons, activeParticleOpacityPhase);
  activeMeshOpacityPhase = resolveActiveOpacityPhase(meshOpacityPhaseButtons, activeMeshOpacityPhase);

  objectOpacityInput?.addEventListener('input', () => {
    const next = Number.parseFloat(objectOpacityInput.value);
    const current = navigatorObjectOpacityByPhase.get(activeObjectOpacityPhase) ?? DEFAULT_OBJECT_OPACITY;
    setNavigatorObjectOpacity(activeObjectOpacityPhase, Number.isFinite(next) ? next : current);
  });

  particleOpacityInput?.addEventListener('input', () => {
    const next = Number.parseFloat(particleOpacityInput.value);
    const current = navigatorParticleOpacityByPhase.get(activeParticleOpacityPhase) ?? DEFAULT_PARTICLE_OPACITY;
    setNavigatorParticleOpacity(activeParticleOpacityPhase, Number.isFinite(next) ? next : current);
  });

  meshOpacityInput?.addEventListener('input', () => {
    const next = Number.parseFloat(meshOpacityInput.value);
    const current = navigatorMeshOpacityByPhase.get(activeMeshOpacityPhase) ?? DEFAULT_MESH_OPACITY;
    setNavigatorMeshOpacity(activeMeshOpacityPhase, Number.isFinite(next) ? next : current);
  });

  syncShadingControls();

  positionStatus?.addEventListener('pointerenter', () => {
    keyframeHoverTarget = 'position';
  });
  positionStatus?.addEventListener('pointerleave', () => {
    if (keyframeHoverTarget === 'position') {
      keyframeHoverTarget = null;
    }
  });
  rotationStatus?.addEventListener('pointerenter', () => {
    keyframeHoverTarget = 'rotation';
  });
  rotationStatus?.addEventListener('pointerleave', () => {
    if (keyframeHoverTarget === 'rotation') {
      keyframeHoverTarget = null;
    }
  });

  clothPinnedInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothMassInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothStretchComplianceInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothBendingComplianceInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothStretchRelaxInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothVolumeComplianceInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothPressureInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothInternalGasDensityInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothAmbientGasDensityInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothAngularDampingInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothBendingRelaxInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothFluidComplianceInput?.addEventListener('change', updateClothSettingsFromInputs);
  clothPinButton?.addEventListener('click', () => {
    if (!selectedObject || selectedObject.phase !== 'cloth' || editSelectedVertices.size === 0) {
      return;
    }
    const cloth = ensureClothSettings(selectedObject);
    const next = new Set(cloth.pinnedVertexIndices);
    for (const index of editSelectedVertices) {
      next.add(index);
    }
    cloth.pinnedVertexIndices = Array.from(next).sort((a, b) => a - b);
    updateClothPinnedInput(cloth);
    refreshPinnedHandleVisuals();
    resetClothState(selectedObject, true);
    notifySceneChanged();
  });

  function requestListRefresh() {
    if (listRefreshPending) {
      return;
    }
    listRefreshPending = true;
    requestAnimationFrame(() => {
      listRefreshPending = false;
      updateListView();
    });
  }

  let projectionMode: 'perspective' | 'orthographic' = 'perspective';

  const applyActiveCamera = (nextCamera: THREE.PerspectiveCamera | THREE.OrthographicCamera) => {
    if (camera === nextCamera) {
      return;
    }
    camera = nextCamera;
    controls.object = camera;
    controls.update();
  };

  const syncOrthographicFrustum = (distance: number, aspect = perspectiveCamera.aspect || 1) => {
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(perspectiveCamera.fov * 0.5)) * distance;
    const halfWidth = halfHeight * aspect;
    orthographicCamera.left = -halfWidth;
    orthographicCamera.right = halfWidth;
    orthographicCamera.top = halfHeight;
    orthographicCamera.bottom = -halfHeight;
    orthographicCamera.updateProjectionMatrix();
  };

  const updateActiveCamera = (mode: 'perspective' | 'orthographic') => {
    const targetCamera = mode === 'orthographic'
      ? orthographicCamera
      : perspectiveCamera;
    applyActiveCamera(targetCamera);
    if (targetCamera === orthographicCamera) {
      const distance = Math.max(0.1, targetCamera.position.distanceTo(controls.target));
      syncOrthographicFrustum(distance);
    }
  };

  const applyProjectionMode = (mode: 'perspective' | 'orthographic') => {
    projectionMode = mode;
    updateActiveCamera(mode);
  };

  const snapCameraToAxis = (axis: AxisKey) => {
    gizmoTarget.copy(controls.target);
    const distance = Math.max(0.1, perspectiveCamera.position.distanceTo(gizmoTarget));
    gizmoAxisVector.set(0, 0, 0);
    if (axis === 'x') {
      gizmoAxisVector.set(1, 0, 0);
    } else if (axis === 'y') {
      gizmoAxisVector.set(0, 1, 0);
    } else {
      gizmoAxisVector.set(0, 0, 1);
    }
    const targetCamera = camera;
    targetCamera.position.copy(gizmoTarget).addScaledVector(gizmoAxisVector, distance);
    targetCamera.up.set(0, 0, 1);
    targetCamera.lookAt(gizmoTarget);
    if (targetCamera === orthographicCamera) {
      syncOrthographicFrustum(distance);
    }
    controls.update();
  };

  gizmoLabelX?.addEventListener('click', () => {
    snapCameraToAxis('x');
  });
  gizmoLabelY?.addEventListener('click', () => {
    snapCameraToAxis('y');
  });
  gizmoLabelZ?.addEventListener('click', () => {
    snapCameraToAxis('z');
  });

  refreshClothPanelInputs();
  refreshEditModeActions();

  function updateCanvasSize() {
    if (!canvas) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width === 0 || height === 0) {
      return;
    }
    renderer.setSize(width, height, false);
    const aspect = width / height;
    perspectiveCamera.aspect = aspect;
    perspectiveCamera.updateProjectionMatrix();
    const orthoDistance = Math.max(0.1, orthographicCamera.position.distanceTo(controls.target));
    syncOrthographicFrustum(orthoDistance, aspect);
    if (navigatorGizmo && gizmoRenderer) {
      const gizmoWidth = navigatorGizmo.clientWidth;
      const gizmoHeight = navigatorGizmo.clientHeight;
      if (gizmoWidth > 0 && gizmoHeight > 0) {
        gizmoRenderer.setSize(gizmoWidth, gizmoHeight, false);
        gizmoCamera.aspect = gizmoWidth / gizmoHeight;
        gizmoCamera.updateProjectionMatrix();
      }
    }
  }

  const resizeObserver = typeof ResizeObserver !== 'undefined' && viewportArea
    ? new ResizeObserver(() => updateCanvasSize())
    : null;
  if (viewportArea && resizeObserver) {
    resizeObserver.observe(viewportArea);
  }

  function ensureClothSettings(object: EditorObject): ClothSettings {
    if (!object.clothSettings) {
      object.clothSettings = { ...DEFAULT_CLOTH_SETTINGS, pinnedVertexIndices: [] };
    }
    if (object.clothSettings.fluidContactCompliance === undefined) {
      object.clothSettings.fluidContactCompliance = DEFAULT_CLOTH_SETTINGS.fluidContactCompliance;
    }
    if (object.clothSettings.volumeCompliance === undefined) {
      object.clothSettings.volumeCompliance = DEFAULT_CLOTH_SETTINGS.volumeCompliance;
    }
    if (object.clothSettings.pressure === undefined) {
      object.clothSettings.pressure = DEFAULT_CLOTH_SETTINGS.pressure;
    }
    if (object.clothSettings.internalGasDensity === undefined) {
      object.clothSettings.internalGasDensity = DEFAULT_CLOTH_SETTINGS.internalGasDensity;
    }
    if (object.clothSettings.ambientGasDensity === undefined) {
      object.clothSettings.ambientGasDensity = DEFAULT_CLOTH_SETTINGS.ambientGasDensity;
    }
    if (object.clothSettings.angularDamping === undefined) {
      object.clothSettings.angularDamping = DEFAULT_CLOTH_SETTINGS.angularDamping;
    }
    return object.clothSettings;
  }

  function invalidateClothSimulation(objectId: number) {
    clothSimulations.delete(objectId);
    clothFrameCache.delete(objectId);
    clothFrameApplication.delete(objectId);
  }

  function resetClothObjectToFrameZero(object: EditorObject) {
    if (object.phase !== 'cloth') {
      return;
    }
    const simulation = clothSimulations.get(object.id);
    if (!simulation) {
      return;
    }
    const restored = applyCachedClothFrame(object.id, simulation, 0);
    if (restored) {
      applyClothFrameToGeometry(simulation);
    }
  }

  function resetClothState(object: EditorObject, resetTimeline = false) {
    resetClothObjectToFrameZero(object);
    invalidateClothSimulation(object.id);
    if (resetTimeline) {
      options.onClothSettingsChanged?.();
    }
  }

  function buildClothConfig(
    object: EditorObject,
  ): { config: ClothMeshConfig; geometryToClothIndex: number[]; worldToLocal: THREE.Matrix4; localToWorld: THREE.Matrix4 } | null {
    if (object.phase !== 'cloth') {
      return null;
    }
    const geometry = object.mesh.geometry as THREE.BufferGeometry;
    const positionAttr = geometry.getAttribute('position');
    if (!positionAttr) {
      return null;
    }
    object.mesh.updateMatrixWorld(true);
    const localToWorld = object.mesh.matrixWorld.clone();
    const worldToLocal = localToWorld.clone().invert();
    geometry.computeBoundingBox();
    const bounds = geometry.boundingBox;
    const maxDim = bounds
      ? Math.max(
        bounds.max.x - bounds.min.x,
        bounds.max.y - bounds.min.y,
        bounds.max.z - bounds.min.z,
      )
      : 1;
    const weldEpsilon = Math.max(1e-6, maxDim * 1e-4);

    const vertices: Vec3Tuple[] = [];
    const geometryToClothIndex: number[] = new Array(positionAttr.count).fill(-1);
    const positionToCloth = new Map<string, number>();
    const keyForPosition = (x: number, y: number, z: number) =>
      `${Math.round(x / weldEpsilon)}_${Math.round(y / weldEpsilon)}_${Math.round(z / weldEpsilon)}`;
    const vertex = new THREE.Vector3();
    for (let i = 0; i < positionAttr.count; i++) {
      vertex.set(positionAttr.getX(i), positionAttr.getY(i), positionAttr.getZ(i));
      vertex.applyMatrix4(localToWorld);
      const x = vertex.x;
      const y = vertex.y;
      const z = vertex.z;
      const key = keyForPosition(x, y, z);
      let mappedIndex = positionToCloth.get(key);
      if (mappedIndex === undefined) {
        mappedIndex = vertices.length;
        vertices.push([x, y, z]);
        positionToCloth.set(key, mappedIndex);
      }
      geometryToClothIndex[i] = mappedIndex;
    }

    const faces: [number, number, number][] = [];
    const indexAttr = geometry.getIndex();
    if (indexAttr) {
      for (let i = 0; i + 2 < indexAttr.count; i += 3) {
        faces.push([
          geometryToClothIndex[indexAttr.getX(i)],
          geometryToClothIndex[indexAttr.getX(i + 1)],
          geometryToClothIndex[indexAttr.getX(i + 2)],
        ]);
      }
    } else {
      for (let i = 0; i + 2 < positionAttr.count; i += 3) {
        faces.push([
          geometryToClothIndex[i],
          geometryToClothIndex[i + 1],
          geometryToClothIndex[i + 2],
        ]);
      }
    }
    if (!faces.length || !vertices.length) {
      return null;
    }

    const edgeSet = new Set<string>();
    const addEdge = (a: number, b: number) => {
      const key = `${Math.min(a, b)}_${Math.max(a, b)}`;
      edgeSet.add(key);
    };
    for (const [a, b, c] of faces) {
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }
    const edges: [number, number][] = Array.from(edgeSet).map((key) => {
      const [a, b] = key.split('_').map((value) => Number.parseInt(value, 10));
      return [a, b];
    });

    const cloth = ensureClothSettings(object);
    const pinnedIndexSet = new Set<number>();
    for (const index of cloth.pinnedVertexIndices) {
      const mapped = geometryToClothIndex[index];
      if (mapped !== undefined && mapped >= 0) {
        pinnedIndexSet.add(mapped);
      }
    }
    const pinnedPoints = Array.from(pinnedIndexSet)
      .map((index) => vertices[index])
      .filter((value): value is Vec3Tuple => Boolean(value));

    const domainHalfExtents = currentDomainSize.some((value) => value <= 0)
      ? null
      : (currentDomainSize.map((value) => value * 0.5) as Vec3Tuple);

    const config: ClothMeshConfig = {
      vertices,
      faces,
      edges,
      pinnedPoints,
      massPerVertex: cloth.massPerVertex,
      stretchCompliance: cloth.stretchCompliance,
      bendingCompliance: cloth.bendingCompliance,
      stretchRelaxation: cloth.stretchRelaxation,
      bendingRelaxation: cloth.bendingRelaxation,
      fluidContactCompliance: cloth.fluidContactCompliance,
      volumeCompliance: cloth.volumeCompliance,
      pressure: cloth.pressure,
      internalGasDensity: cloth.internalGasDensity,
      ambientGasDensity: cloth.ambientGasDensity,
      angularDamping: cloth.angularDamping,
      ...(domainHalfExtents
        ? { domainHalfExtents, domainCenter: currentDomainCenter }
        : {}),
    };
    return { config, geometryToClothIndex, worldToLocal, localToWorld };
  }

  function rebuildClothSimulation(object: EditorObject) {
    const clothConfig = buildClothConfig(object);
    if (!clothConfig) {
      invalidateClothSimulation(object.id);
      return null;
    }
    const { config, geometryToClothIndex, worldToLocal, localToWorld } = clothConfig;
    const geometry = object.mesh.geometry as THREE.BufferGeometry;
    const positionAttr = geometry.getAttribute('position');
    if (!positionAttr) {
      return null;
    }
    const solver = new XPBDClothSolver(config);
    solver.setGravity(clothGravity);
    if (config.domainHalfExtents) {
      solver.setDomainBounds(config.domainHalfExtents, config.domainCenter ?? [0, 0, 0]);
    }
    const simulation = { solver, geometry, positionAttr, geometryToClothIndex, worldToLocal, localToWorld };
    clothSimulations.set(object.id, simulation);
    const currentFrame = options.getCurrentFrame?.() ?? 0;
    cacheClothFrame(object.id, simulation, 0);
    if (currentFrame !== 0) {
      cacheClothFrame(object.id, simulation, currentFrame);
    }
    applyClothFrameToGeometry(simulation);
    return simulation;
  }

  function cacheClothFrame(
    objectId: number,
    simulation: ClothSimulation,
    frame: number,
  ) {
    let cache = clothFrameCache.get(objectId);
    if (!cache) {
      cache = new Map();
      clothFrameCache.set(objectId, cache);
    }
    cache.set(frame, new Float32Array(simulation.solver.positions));
    clothFrameApplication.set(objectId, frame);
  }

  function applyClothFrameToGeometry(simulation: ClothSimulation) {
    const worldToLocal = simulation.worldToLocal;
    const position = new THREE.Vector3();
    for (let i = 0; i < simulation.positionAttr.count; i++) {
      const clothIndex = simulation.geometryToClothIndex[i];
      if (clothIndex === undefined || clothIndex < 0) {
        continue;
      }
      const base = clothIndex * 3;
      position.set(
        simulation.solver.positions[base],
        simulation.solver.positions[base + 1],
        simulation.solver.positions[base + 2],
      );
      position.applyMatrix4(worldToLocal);
      simulation.positionAttr.setXYZ(i, position.x, position.y, position.z);
    }
    simulation.positionAttr.needsUpdate = true;
    sanitizeGeometryPositions(simulation.geometry);
    simulation.geometry.computeVertexNormals();
    simulation.geometry.computeBoundingSphere();
    simulation.geometry.computeBoundingBox();
  }

  function applyCachedClothFrame(
    objectId: number,
    simulation: ClothSimulation,
    frame: number,
  ) {
    const cached = clothFrameCache.get(objectId)?.get(frame);
    if (!cached) {
      return false;
    }
    simulation.solver.positions.set(cached);
    clothFrameApplication.set(objectId, frame);
    return true;
  }

  function stepClothSimulationToFrame(
    object: EditorObject,
    simulation: ClothSimulation,
    targetFrame: number,
  ) {
    let appliedFrame = clothFrameApplication.get(object.id);
    if (appliedFrame === undefined) {
      cacheClothFrame(object.id, simulation, options.getCurrentFrame?.() ?? 0);
      appliedFrame = clothFrameApplication.get(object.id) ?? 0;
    }

    if (targetFrame < appliedFrame) {
      if (!applyCachedClothFrame(object.id, simulation, targetFrame)) {
        applyCachedClothFrame(object.id, simulation, 0);
        appliedFrame = clothFrameApplication.get(object.id) ?? 0;
      } else {
        appliedFrame = targetFrame;
      }
    }

    while (appliedFrame < targetFrame) {
      const fluidSamples =
        navigatorFluidSamples && navigatorFluidSamples.positions.length > 0
          ? navigatorFluidSamples
          : undefined;
      simulation.solver.step(getClothTimeStep(), 5, fluidSamples);
      appliedFrame += 1;
      cacheClothFrame(object.id, simulation, appliedFrame);
    }

    applyClothFrameToGeometry(simulation);
  }

  function stepClothSimulations(targetFrame: number) {
    if (!navigatorRealtimeEnabled) {
      options.onClothTiming?.({ frame: targetFrame, durationMs: 0 });
      return;
    }
    const start = performance.now();
    for (const object of objects) {
      if (object.phase !== 'cloth') {
        invalidateClothSimulation(object.id);
        continue;
      }
      const simulation = clothSimulations.get(object.id) ?? rebuildClothSimulation(object);
      if (!simulation) {
        continue;
      }
      stepClothSimulationToFrame(object, simulation, targetFrame);
    }
    const durationMs = performance.now() - start;
    options.onClothTiming?.({ frame: targetFrame, durationMs });
  }

  function updateListView() {
    if (!listElement) {
      return;
    }

    listElement.innerHTML = '';
    const visibleObjects = objects.filter((object) => object.phase !== 'domain');
    if (visibleObjects.length === 0) {
      const placeholder = document.createElement('li');
      placeholder.className = 'empty-hint';
      placeholder.textContent = 'No shapes yet — add one to get started.';
      listElement.appendChild(placeholder);
      return;
    }

    for (const editorObject of visibleObjects) {
      const item = document.createElement('li');
      const isSelected = selectedObjects.has(editorObject.id);
      const isParticlePhaseHidden = navigatorHiddenParticlePhases.has(
        editorObject.phase as NavigatorParticlePhase,
      );
      item.className = `shape-item${isSelected ? ' selected' : ''}${isParticlePhaseHidden ? ' particles-hidden' : ''}`;
      item.dataset.objectId = editorObject.id.toString();

      if (!editorObject.mesh.visible) {
        item.classList.add('is-hidden');
      }
      const header = document.createElement('div');
      header.className = 'shape-header-row';
      const titleGroup = document.createElement('div');
      titleGroup.className = 'shape-title-group';
      const title = document.createElement('input');
      title.className = 'shape-title shape-title-input';
      title.value = formatLabel(editorObject);
      title.title = 'Click to rename';
      title.setAttribute('aria-label', 'Object name');
      const commitNameChange = () => {
        const next = title.value.trim() || buildDefaultName(editorObject.primitive, editorObject.id);
        if (next === editorObject.name) {
          title.value = next;
          return;
        }
        const previous = editorObject.name;
        history.push(new PropertyChangeAction(
          `Rename ${previous} to ${next}`,
          (val) => {
            editorObject.name = val;
            notifySceneChanged();
            requestListRefresh();
            updateSelectionVisuals();
          },
          previous,
          next
        ));

        editorObject.name = next;
        notifySceneChanged();
        requestListRefresh();
        updateSelectionVisuals();
      };
      title.addEventListener('click', (event) => {
        event.stopPropagation();
      });
      title.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') {
          event.preventDefault();
          title.blur();
        }
        if (event.key === 'Escape') {
          title.value = editorObject.name ?? buildDefaultName(editorObject.primitive, editorObject.id);
          title.blur();
        }
      });
      title.addEventListener('blur', commitNameChange);
      const headerActions = document.createElement('div');
      headerActions.className = 'shape-controls';
      const visibilityToggle = document.createElement('button');
      visibilityToggle.className = `visibility-toggle${editorObject.mesh.visible ? '' : ' is-hidden'}`;
      visibilityToggle.type = 'button';
      visibilityToggle.title = editorObject.mesh.visible ? 'Hide object (H)' : 'Show object (H)';
      visibilityToggle.innerHTML = editorObject.mesh.visible ? '<i class="fa-regular fa-eye"></i>' : '<i class="fa-regular fa-eye-slash"></i>';
      visibilityToggle.addEventListener('click', (event) => {
        event.stopPropagation();
        const previous = editorObject.mesh.visible;
        const next = !previous;
        history.push(new PropertyChangeAction(
          `Toggle Visibility ${editorObject.name}`,
          (val) => {
            if (editorObject.mesh.visible !== val) {
              toggleObjectVisibility(editorObject);
            }
          },
          previous,
          next
        ));
        toggleObjectVisibility(editorObject);
      });
      titleGroup.appendChild(title);
      if (navigatorParticlePhases.includes(editorObject.phase as NavigatorParticlePhase)) {
        const particleToggle = document.createElement('button');
        particleToggle.className = `visibility-toggle particle-toggle${isParticlePhaseHidden ? ' is-hidden' : ''}`;
        particleToggle.type = 'button';
        particleToggle.title = isParticlePhaseHidden
          ? 'Show particles for this phase'
          : 'Hide particles for this phase';
        particleToggle.innerHTML = '<span class="particle-icon" aria-hidden="true"></span>';
        particleToggle.addEventListener('click', (event) => {
          event.stopPropagation();
          toggleNavigatorParticlePhase(editorObject.phase as NavigatorParticlePhase);
        });
        headerActions.appendChild(particleToggle);
      }
      headerActions.appendChild(visibilityToggle);
      header.appendChild(titleGroup);
      header.appendChild(headerActions);
      item.appendChild(header);

      if (editorObject.phase !== 'domain') {
        const phaseRow = document.createElement('div');
        phaseRow.className = 'shape-meta-row';

        const phaseSelect = createPhaseSelect();
        phaseSelect.classList.add('shape-phase-select');
        phaseSelect.value =
          editorObject.isInlet && (editorObject.phase === 'fluid' || editorObject.phase === 'dem')
            ? `inlet:${editorObject.phase}`
            : editorObject.phase === 'rigid'
              ? `rigid:${editorObject.rigidMotion ?? 'dynamic'}`
              : editorObject.phase;
        phaseSelect.addEventListener('change', () => {
          const rawValue = phaseSelect.value;
          const isRigidChoice = rawValue.startsWith('rigid:');
          const isInletChoice = rawValue.startsWith('inlet:');
          const inletPhase = isInletChoice ? (rawValue.endsWith('dem') ? 'dem' : 'fluid') : null;
          const phase = (isRigidChoice ? 'rigid' : (isInletChoice ? inletPhase : rawValue)) as ScenePhase;
          const rigidMotion: RigidMotionType | undefined = isRigidChoice
            ? (rawValue.endsWith('fixed') ? 'fixed' : 'dynamic')
            : undefined;
          applyPhaseSelection(editorObject, phase, rigidMotion);
          editorObject.isInlet = isInletChoice && (phase === 'fluid' || phase === 'dem');
          notifySceneChanged();
          updateListView();
          refreshClothPanelInputs();
          refreshInletPanel();
        });
        phaseRow.appendChild(phaseSelect);

        item.appendChild(phaseRow);
      }

      if (editorObject.phase === 'rigid' && editorObject.rigidMotion !== 'fixed') {
        const velocityRow = document.createElement('div');
        velocityRow.className = 'shape-inline-row inlet-row';

        const velocityLabel = document.createElement('div');
        velocityLabel.className = 'shape-inline-label';
        velocityLabel.textContent = 'Initial velocity (m/s)';

        const vectorWrapper = document.createElement('div');
        vectorWrapper.className = 'vector-input compact inline';

        const velocity = sanitizeVec3(editorObject.initialVelocity, [0, 0, 0]);

        (['X', 'Y', 'Z'] as const).forEach((axis, index) => {
          const axisLabel = document.createElement('label');
          axisLabel.className = 'vector-axis';

          const axisChip = document.createElement('span');
          axisChip.textContent = axis;
          axisLabel.appendChild(axisChip);

          const axisInput = document.createElement('input');
          axisInput.type = 'number';
          axisInput.step = '0.01';
          axisInput.value = velocity[index].toString();
          axisInput.setAttribute('aria-label', `Initial velocity ${axis}`);
          axisInput.addEventListener('click', (event) => event.stopPropagation());
          axisInput.addEventListener('change', () => {
            const values = Array.from(vectorWrapper.querySelectorAll('input')).map((input) => Number(input.value));
            editorObject.initialVelocity = sanitizeVec3(values as Vec3Tuple, [0, 0, 0]);
            notifySceneChanged();
          });
          axisLabel.appendChild(axisInput);
          bindNumberScrubInput(axisInput);
          vectorWrapper.appendChild(axisLabel);
        });

        velocityRow.appendChild(velocityLabel);
        velocityRow.appendChild(vectorWrapper);
        item.appendChild(velocityRow);
      }

      if (editorObject.isInlet && (editorObject.phase === 'fluid' || editorObject.phase === 'dem')) {
        const inletRow = document.createElement('div');
        inletRow.className = 'shape-inline-row inlet-row';

        const inletLabel = document.createElement('div');
        inletLabel.className = 'shape-inline-label';
        inletLabel.textContent = 'Inlet velocity (m/s)';

        const vectorWrapper = document.createElement('div');
        vectorWrapper.className = 'vector-input compact inline';

        const velocity = sanitizeVec3(editorObject.inletVelocity, DEFAULT_INLET_VELOCITY);
        (['X', 'Y', 'Z'] as const).forEach((axis, index) => {
          const axisLabel = document.createElement('label');
          axisLabel.className = 'vector-axis';

          const axisChip = document.createElement('span');
          axisChip.textContent = axis;
          axisLabel.appendChild(axisChip);

          const axisInput = document.createElement('input');
          axisInput.type = 'number';
          axisInput.step = '0.01';
          axisInput.value = velocity[index].toString();
          axisInput.setAttribute('aria-label', `Inlet velocity ${axis}`);
          axisInput.addEventListener('click', (event) => event.stopPropagation());
          axisInput.addEventListener('change', () => {
            const values = Array.from(vectorWrapper.querySelectorAll('input')).map((input) => Number(input.value));
            editorObject.inletVelocity = sanitizeVec3(values as Vec3Tuple, DEFAULT_INLET_VELOCITY);
            notifySceneChanged();
            refreshInletPanel();
          });
          axisLabel.appendChild(axisInput);
          bindNumberScrubInput(axisInput);
          vectorWrapper.appendChild(axisLabel);
        });

        inletRow.appendChild(inletLabel);
        inletRow.appendChild(vectorWrapper);
        item.appendChild(inletRow);
      }

      item.addEventListener('click', (event) => {
        selectObject(editorObject, event.shiftKey);
      });
      item.addEventListener('dblclick', () => {
        controls.target.copy(editorObject.mesh.position);
        controls.update();
      });
      listElement.appendChild(item);
    }

    refreshInletPanel();
  }

  function applyPhaseSelection(editorObject: EditorObject, phase: ScenePhase, rigidMotion?: RigidMotionType) {
    editorObject.phase = phase;
    if (phase === 'rigid') {
      editorObject.rigidMotion = rigidMotion ?? 'dynamic';
    } else {
      editorObject.rigidMotion = undefined;
    }
    if (phase !== 'fluid' && phase !== 'dem') {
      editorObject.isInlet = false;
    }
    if (phase === 'cloth') {
      ensureClothSettings(editorObject);
      invalidateClothSimulation(editorObject.id);
    }
    if (phase !== 'cloth') {
      invalidateClothSimulation(editorObject.id);
    }
    applyPhaseColor(editorObject);
  }

  function refreshInletPanel() {
    if (!inletPanel || !inletModeSelect || inletVelocityInputs.length !== 3 || !inletHint) {
      return;
    }
    const target = selectedObject ?? null;
    inletPanel.classList.toggle('hidden', !target);
    if (!target) {
      inletHint.textContent = 'Select an object to configure inlet flow.';
      return;
    }

    const isFluidPhase = target.phase === 'fluid';
    const isDemPhase = target.phase === 'dem';
    const selectedMode = target.isInlet ? (isFluidPhase ? 'fluid' : 'dem') : 'off';
    inletModeSelect.value = selectedMode;
    Array.from(inletModeSelect.options).forEach((option) => {
      option.disabled = false;
      if (option.value === 'off') {
        return;
      }
      const matchesPhase = option.value === 'fluid' ? isFluidPhase : isDemPhase;
      option.textContent = option.value === 'fluid' ? 'Inlet (Fluid)' : 'Inlet (Granular)';
      option.disabled = false;
      option.label = option.textContent;
      option.title = matchesPhase
        ? ''
        : 'Selecting this will convert the object to the chosen particle phase.';
    });

    const velocity = sanitizeVec3(target.inletVelocity, DEFAULT_INLET_VELOCITY);
    inletVelocityInputs.forEach((input, index) => {
      input.value = velocity[index].toString();
      input.disabled = !target.isInlet;
    });

    if (!target.isInlet) {
      const phaseLabel = target.phase === 'rigid' || target.phase === 'cloth' ? 'non-particle' : target.phase;
      inletHint.textContent = `${formatLabel(target)} — set an inlet mode to emit particles (currently ${phaseLabel}).`;
      return;
    }

    inletHint.textContent = `${formatLabel(target)} — ${isFluidPhase ? 'Fluid' : 'Granular'} inlet`;
  }

  inletModeSelect?.addEventListener('change', () => {
    if (!selectedObject) {
      return;
    }
    const choice = inletModeSelect.value;
    if (choice === 'off') {
      selectedObject.isInlet = false;
      notifySceneChanged();
      refreshInletPanel();
      return;
    }

    const targetPhase = choice === 'dem' ? 'dem' : 'fluid';
    applyPhaseSelection(selectedObject, targetPhase);
    selectedObject.isInlet = true;
    notifySceneChanged();
    requestListRefresh();
    refreshInletPanel();
  });

  inletVelocityInputs.forEach((input, index) => {
    input.addEventListener('click', (event) => event.stopPropagation());
    input.addEventListener('change', () => {
      if (!selectedObject) {
        return;
      }
      const values = inletVelocityInputs.map((el) => Number(el.value));
      selectedObject.inletVelocity = sanitizeVec3(values as Vec3Tuple, DEFAULT_INLET_VELOCITY);
      notifySceneChanged();
      refreshInletPanel();
    });
  });

  function extractMeshTriangles(mesh: THREE.Mesh): Float32Array | null {
    const sourceGeometry = (mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined) ?? mesh.geometry;
    const geometry = sourceGeometry.index ? sourceGeometry.toNonIndexed() : sourceGeometry.clone();
    const positions = geometry.getAttribute('position');
    if (!positions) {
      return null;
    }
    mesh.updateMatrixWorld(true);
    const vertex = new THREE.Vector3();
    const target = new Float32Array(positions.count * 3);
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      vertex.applyMatrix4(mesh.matrixWorld);
      target[i * 3 + 0] = vertex.x;
      target[i * 3 + 1] = vertex.y;
      target[i * 3 + 2] = vertex.z;
    }
    return target;
  }

  function extractMeshVertices(mesh: THREE.Mesh): Vec3Tuple[] | null {
    const geometry = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    const positions = geometry.getAttribute('position');
    if (!positions) {
      return null;
    }
    mesh.updateMatrixWorld(true);
    const vertex = new THREE.Vector3();
    const vertices: Vec3Tuple[] = [];
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      vertex.applyMatrix4(mesh.matrixWorld);
      vertices.push([vertex.x, vertex.y, vertex.z]);
    }
    return vertices;
  }

  function buildClothSnapshot(object: EditorObject): ClothSettingsSnapshot | undefined {
    const geometry = object.mesh.geometry as THREE.BufferGeometry;
    const positions = geometry.getAttribute('position');
    if (!positions) {
      return undefined;
    }
    const vertices = extractMeshVertices(object.mesh);
    if (!vertices) {
      return undefined;
    }
    const index = geometry.getIndex();
    const faces: [number, number, number][] = [];
    if (index) {
      for (let i = 0; i < index.count; i += 3) {
        faces.push([index.getX(i), index.getX(i + 1), index.getX(i + 2)]);
      }
    } else {
      for (let i = 0; i < positions.count; i += 3) {
        faces.push([i, i + 1, i + 2]);
      }
    }
    const edgeSet = new Set<string>();
    const pushEdge = (a: number, b: number) => {
      const key = `${Math.min(a, b)}_${Math.max(a, b)}`;
      edgeSet.add(key);
    };
    for (const [a, b, c] of faces) {
      pushEdge(a, b);
      pushEdge(b, c);
      pushEdge(c, a);
    }
    const edges: [number, number][] = Array.from(edgeSet).map((key) => {
      const [a, b] = key.split('_').map((value) => Number.parseInt(value, 10));
      return [a, b];
    });
    const cloth = ensureClothSettings(object);
    const pinnedPoints = cloth.pinnedVertexIndices
      .map((index) => vertices[index])
      .filter((value): value is Vec3Tuple => Boolean(value));
    return {
      vertices,
      faces,
      edges,
      pinnedPoints,
      pinnedVertexIndices: [...cloth.pinnedVertexIndices],
      massPerVertex: cloth.massPerVertex,
      stretchCompliance: cloth.stretchCompliance,
      bendingCompliance: cloth.bendingCompliance,
      stretchRelaxation: cloth.stretchRelaxation,
      bendingRelaxation: cloth.bendingRelaxation,
      fluidContactCompliance: cloth.fluidContactCompliance,
      volumeCompliance: cloth.volumeCompliance,
      pressure: cloth.pressure,
      internalGasDensity: cloth.internalGasDensity,
      ambientGasDensity: cloth.ambientGasDensity,
      angularDamping: cloth.angularDamping,
    };
  }

  function buildSnapshot(object: EditorObject): SceneShapeSnapshot {
    const bounds = new THREE.Box3().setFromObject(object.mesh);
    const min = worldToUserVec3(bounds.min.clone());
    const max = worldToUserVec3(bounds.max.clone());
    const position = worldToUserVec3(object.mesh.position.clone());
    const rotation = getTrackedRotation(object);
    const orientation: Vec4Tuple = [
      object.mesh.quaternion.x,
      object.mesh.quaternion.y,
      object.mesh.quaternion.z,
      object.mesh.quaternion.w,
    ];
    const radius = object.primitive === 'sphere'
      ? (object.mesh.geometry.boundingSphere?.radius ?? 0.5) * object.mesh.scale.x
      : undefined;
    const rigidMotion = object.phase === 'rigid' ? object.rigidMotion ?? 'dynamic' : undefined;
    const shouldCaptureTriangles = ['mesh', 'star', 'stairs', 'cylinder', 'icosphere', 'cone', 'box', 'sphere', 'torus', 'capsule', 'tube', 'plane'].includes(object.primitive);
    const triangles = shouldCaptureTriangles ? extractMeshTriangles(object.mesh) : undefined;
    const cloth = object.phase === 'cloth' ? buildClothSnapshot(object) : undefined;
    const tracks = keyframes.get(object.id);
    const keyframeData = tracks && (tracks.position.length > 0 || tracks.rotation.length > 0)
      ? {
        position: tracks.position.map((entry) => ({ frame: entry.frame, value: [...entry.value] as Vec3Tuple })),
        rotation: tracks.rotation.map((entry) => ({ frame: entry.frame, value: [...entry.value] as Vec3Tuple })),
      }
      : undefined;

    return {
      id: object.id,
      primitive: object.primitive,
      phase: object.phase,
      name: object.name ?? buildDefaultName(object.primitive, object.id),
      ...(object.isInlet ? { isInlet: true } : {}),
      ...(object.inletVelocity ? { inletVelocity: sanitizeVec3(object.inletVelocity, DEFAULT_INLET_VELOCITY) } : {}),
      ...(object.phase === 'rigid' && object.initialVelocity
        ? { initialVelocity: sanitizeVec3(object.initialVelocity, [0, 0, 0]) }
        : {}),
      ...(rigidMotion ? { rigidMotion } : {}),
      ...(cloth ? { cloth } : {}),
      position,
      rotation,
      orientation,
      bounds: { min, max },
      radius,
      visible: object.mesh.visible,
      ...(triangles ? { triangles } : {}),
      ...(keyframeData ? { keyframes: keyframeData } : {}),
    };
  }

  const selectionLabel = document.getElementById('selection-label');
  const selectionOutlineMaterial = new THREE.LineBasicMaterial({
    color: 0x3ba7ff,
    linewidth: 1,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  let selectionOutline: THREE.LineSegments | null = null;

  function positionEditModeActions() {
    if (!editModeActions || !transformStatus) {
      return;
    }
    const offsetTop = transformStatus.offsetTop + transformStatus.offsetHeight + 8;
    editModeActions.style.top = `${offsetTop}px`;
    editModeActions.style.left = `${transformStatus.offsetLeft}px`;
  }

  function refreshEditModeActions() {
    if (subdivideFacesButton) {
      subdivideFacesButton.disabled = !selectedObject || !editMode;
    }
    if (editModeActions) {
      const visible = Boolean(editMode);
      editModeActions.classList.toggle('visible', visible);
      editModeActions.setAttribute('aria-hidden', visible ? 'false' : 'true');
      positionEditModeActions();
    }
  }

  function refreshSelectionOutline() {
    if (selectionOutline) {
      selectionOutline.parent?.remove(selectionOutline);
      selectionOutline.geometry.dispose();
      selectionOutline = null;
    }
    if (!selectedObject) {
      return;
    }
    const edgeGeometry = new THREE.EdgesGeometry(selectedObject.mesh.geometry);
    const outline = new THREE.LineSegments(edgeGeometry, selectionOutlineMaterial);
    outline.scale.set(1.002, 1.002, 1.002);
    outline.renderOrder = 2;
    selectionOutline = outline;
    selectedObject.mesh.add(outline);
  }

  const centerOfMassMarkerRadius = 0.03;

  function updateCenterOfMassMarker() {
    if (!selectedObject || !selectedObject.mesh.visible) {
      centerOfMassMarker.visible = false;
      return;
    }

    const geometryForCom =
      (selectedObject.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined) ??
      selectedObject.mesh.geometry;
    const centerLocal = getGeometryCenterOfMass(geometryForCom);
    if (!centerLocal) {
      centerOfMassMarker.visible = false;
      return;
    }

    selectedObject.mesh.updateMatrixWorld(true);
    const centerWorld = selectedObject.mesh.localToWorld(centerLocal.clone());
    centerOfMassMarker.position.copy(centerWorld);

    centerOfMassMarker.scale.set(centerOfMassMarkerRadius, centerOfMassMarkerRadius, centerOfMassMarkerRadius);
    centerOfMassMarker.visible = true;
  }

  function updateSelectionVisuals() {
    const selectionCount = selectedObjects.size;
    if (!selectedObject && selectionCount <= 1) {
      refreshSelectionOutline();
      centerOfMassMarker.visible = false;
      if (selectionLabel) {
        selectionLabel.classList.remove('visible');
      }
      if (selectionText) selectionText.textContent = '';
      if (selectionSizeLabel) selectionSizeLabel.textContent = '';
      if (transformStatus) {
        transformStatus.classList.remove('visible');
      }
      if (objectDimX) objectDimX.value = '';
      if (objectDimY) objectDimY.value = '';
      if (objectDimZ) objectDimZ.value = '';
      refreshClothPanelInputs();
      refreshEditModeActions();
      refreshInletPanel();
      return;
    }
    if (selectionCount > 1 || !selectedObject) {
      refreshSelectionOutline();
      centerOfMassMarker.visible = false;
      if (selectionLabel) {
        const selectionPrefix = selectionCount > 1 ? `${selectionCount} objects selected` : 'Object selected';
        if (selectionText) {
          selectionText.textContent = selectionPrefix;
        } else {
          selectionLabel.textContent = selectionPrefix;
        }
        if (selectionSizeLabel) {
          selectionSizeLabel.textContent = '';
        }
        if (objectDimX) objectDimX.value = '';
        if (objectDimY) objectDimY.value = '';
        if (objectDimZ) objectDimZ.value = '';
        selectionLabel.classList.add('visible');
      }
      if (transformStatus) {
        transformStatus.classList.remove('visible');
      }
      refreshClothPanelInputs();
      refreshEditModeActions();
      refreshInletPanel();
      return;
    }
    refreshSelectionOutline();
    updateCenterOfMassMarker();
    const isVisible = selectedObject.mesh.visible;
    if (selectionLabel) {
      const size = getObjectSize(selectedObject);
      const selectionPrefix = `${formatLabel(selectedObject)} — ${selectedObject.phase.toUpperCase()}`;
      const selectionSuffix = `${editMode ? ' — EDIT MODE' : ''}${isVisible ? '' : ' — HIDDEN'}`;
      if (selectionText) {
        selectionText.textContent = `${selectionPrefix}${selectionSuffix}`;
      } else {
        selectionLabel.textContent = `${selectionPrefix}${selectionSuffix} — ${formatDimensions(size)}`;
      }
      if (selectionSizeLabel) {
        selectionSizeLabel.textContent = formatDimensions(size);
      }
      selectionLabel.classList.add('visible');
    }

    if (transformStatus) {
      const position = worldToUserVec3(selectedObject.mesh.position.clone());
      const rotation = getTrackedRotation(selectedObject);
      const scale = selectedObject.mesh.scale;
      const dimensions = getObjectSize(selectedObject);

      if (objectPosX) objectPosX.value = toDisplayUnits(position[0]).toFixed(3);
      if (objectPosY) objectPosY.value = toDisplayUnits(position[1]).toFixed(3);
      if (objectPosZ) objectPosZ.value = toDisplayUnits(position[2]).toFixed(3);

      if (objectRotX) objectRotX.value = THREE.MathUtils.radToDeg(rotation[0]).toFixed(3);
      if (objectRotY) objectRotY.value = THREE.MathUtils.radToDeg(rotation[1]).toFixed(3);
      if (objectRotZ) objectRotZ.value = THREE.MathUtils.radToDeg(rotation[2]).toFixed(3);

      if (objectDimX) objectDimX.value = toDisplayUnits(dimensions[0]).toFixed(3);
      if (objectDimY) objectDimY.value = toDisplayUnits(dimensions[1]).toFixed(3);
      if (objectDimZ) objectDimZ.value = toDisplayUnits(dimensions[2]).toFixed(3);

      if (objectScaleX) objectScaleX.value = scale.x.toFixed(3);
      if (objectScaleY) objectScaleY.value = scale.y.toFixed(3);
      if (objectScaleZ) objectScaleZ.value = scale.z.toFixed(3);

      transformStatus.classList.add('visible');
    }
    refreshClothPanelInputs();
    refreshEditModeActions();
    refreshEditHandleScales();
    refreshInletPanel();
  }

  function parsePinnedVertices(value: string, maxIndex: number) {
    return value
      .split(',')
      .map((token) => token.trim())
      .filter((token) => token.length > 0)
      .map((token) => Number.parseInt(token, 10))
      .filter((index) => Number.isFinite(index) && index >= 0 && index < maxIndex);
  }

  function applyHandleScale(handle: THREE.Mesh, targetSize: number) {
    if (!selectedObject) {
      return;
    }
    selectedObject.mesh.getWorldScale(handleWorldScale);
    const safeX = Math.max(Math.abs(handleWorldScale.x), 1e-4);
    const safeY = Math.max(Math.abs(handleWorldScale.y), 1e-4);
    const safeZ = Math.max(Math.abs(handleWorldScale.z), 1e-4);
    handle.scale.set(targetSize / safeX, targetSize / safeY, targetSize / safeZ);
  }

  function applyHandleVisuals(handle: THREE.Mesh, isPinned: boolean) {
    const index = handle.userData.vertexIndex as number;
    const isSelected = editSelectedVertices.has(index);
    handle.material = isPinned
      ? pinnedEditHandleMaterial
      : isSelected
        ? selectedEditHandleMaterial
        : editHandleMaterial;
    handle.userData.isPinned = isPinned;
    const targetSize = isPinned ? pinnedHandleSize : isSelected ? selectedHandleSize : editHandleSize;
    applyHandleScale(handle, targetSize);
  }

  function refreshEditHandleScales() {
    if (!editVertexHandles || !selectedObject) {
      return;
    }
    selectedObject.mesh.getWorldScale(handleWorldScale);
    const safeX = Math.max(Math.abs(handleWorldScale.x), 1e-4);
    const safeY = Math.max(Math.abs(handleWorldScale.y), 1e-4);
    const safeZ = Math.max(Math.abs(handleWorldScale.z), 1e-4);
    for (const child of editVertexHandles.children) {
      const handle = child as THREE.Mesh;
      const index = handle.userData.vertexIndex as number;
      const isPinned = Boolean(handle.userData.isPinned);
      const isSelected = editSelectedVertices.has(index);
      const targetSize = isPinned ? pinnedHandleSize : isSelected ? selectedHandleSize : editHandleSize;
      handle.scale.set(targetSize / safeX, targetSize / safeY, targetSize / safeZ);
    }
  }

  function refreshPinnedHandleVisuals() {
    if (!editVertexHandles || !selectedObject) {
      return;
    }
    const cloth = selectedObject.phase === 'cloth' ? ensureClothSettings(selectedObject) : null;
    const pinned = new Set(cloth?.pinnedVertexIndices ?? []);
    for (const child of editVertexHandles.children) {
      const handle = child as THREE.Mesh;
      const index = handle.userData.vertexIndex as number;
      applyHandleVisuals(handle, pinned.has(index));
    }
  }

  function updateClothPinnedInput(cloth: ClothSettings) {
    if (clothPinnedInput) {
      clothPinnedInput.value = cloth.pinnedVertexIndices.join(', ');
    }
  }

  function refreshClothPinButton() {
    if (!clothPinButton) {
      return;
    }
    const enabled = Boolean(editMode && selectedObject && selectedObject.phase === 'cloth' && editSelectedVertices.size > 0);
    clothPinButton.disabled = !enabled;
    clothPinButton.textContent = editSelectedVertices.size > 0
      ? `Pin ${editSelectedVertices.size} Selected`
      : 'Pin Selection';
  }

  function clearVertexSelection() {
    if (editSelectedVertices.size === 0) {
      return;
    }
    editSelectedVertices.clear();
    refreshPinnedHandleVisuals();
    refreshClothPinButton();
  }

  function setVertexSelection(index: number, additive: boolean) {
    if (!additive) {
      editSelectedVertices.clear();
    }
    if (editSelectedVertices.has(index)) {
      if (additive) {
        editSelectedVertices.delete(index);
      }
    } else {
      editSelectedVertices.add(index);
    }
    refreshPinnedHandleVisuals();
    refreshClothPinButton();
  }

  function updateClothSettingsFromInputs() {
    const clothObject = clothPanelTarget ?? (selectedObject?.phase === 'cloth' ? selectedObject : null);
    if (!clothObject) {
      return;
    }
    const cloth = ensureClothSettings(clothObject);
    const geometry = clothObject.mesh.geometry as THREE.BufferGeometry;
    const positions = geometry.getAttribute('position');
    const maxIndex = positions ? positions.count : 0;
    if (clothPinnedInput) {
      cloth.pinnedVertexIndices = parsePinnedVertices(clothPinnedInput.value ?? '', maxIndex);
    }
    if (clothMassInput && clothMassInput.value) {
      cloth.massPerVertex = Math.max(1e-6, Number(clothMassInput.value));
    }
    if (clothStretchComplianceInput && clothStretchComplianceInput.value) {
      cloth.stretchCompliance = Math.max(0, Number(clothStretchComplianceInput.value));
    }
    if (clothBendingComplianceInput && clothBendingComplianceInput.value) {
      cloth.bendingCompliance = Math.max(0, Number(clothBendingComplianceInput.value));
    }
    if (clothStretchRelaxInput && clothStretchRelaxInput.value) {
      cloth.stretchRelaxation = Math.max(0, Number(clothStretchRelaxInput.value));
    }
    if (clothVolumeComplianceInput && clothVolumeComplianceInput.value) {
      cloth.volumeCompliance = Math.max(0, Number(clothVolumeComplianceInput.value));
    }
    if (clothPressureInput && clothPressureInput.value) {
      cloth.pressure = Number(clothPressureInput.value);
    }
    if (clothInternalGasDensityInput && clothInternalGasDensityInput.value) {
      cloth.internalGasDensity = Math.max(0, Number(clothInternalGasDensityInput.value));
    }
    if (clothAmbientGasDensityInput && clothAmbientGasDensityInput.value) {
      cloth.ambientGasDensity = Math.max(0, Number(clothAmbientGasDensityInput.value));
    }
    if (clothAngularDampingInput && clothAngularDampingInput.value) {
      cloth.angularDamping = Math.max(0, Number(clothAngularDampingInput.value));
    }
    if (clothBendingRelaxInput && clothBendingRelaxInput.value) {
      cloth.bendingRelaxation = Math.max(0, Number(clothBendingRelaxInput.value));
    }
    if (clothFluidComplianceInput && clothFluidComplianceInput.value) {
      cloth.fluidContactCompliance = Math.max(0, Number(clothFluidComplianceInput.value));
    }
    refreshPinnedHandleVisuals();
    resetClothState(clothObject, true);
    notifySceneChanged();
  }

  function refreshClothPanelInputs() {
    if (!clothPanel) {
      return;
    }
    const clothObjects = objects.filter((object) => object.phase === 'cloth');
    const hasCloth = clothObjects.length > 0;
    clothPanel.classList.toggle('phase-visible', hasCloth);

    const activeCloth = selectedObject && selectedObject.phase === 'cloth' ? selectedObject : null;
    const displayCloth = activeCloth ?? clothObjects[0] ?? null;
    clothPanelTarget = displayCloth;
    const inputsDisabled = !displayCloth;

    const disableClothInputs = (disabled: boolean) => {
      clothPinnedInput && (clothPinnedInput.disabled = disabled);
      clothMassInput && (clothMassInput.disabled = disabled);
      clothStretchComplianceInput && (clothStretchComplianceInput.disabled = disabled);
      clothBendingComplianceInput && (clothBendingComplianceInput.disabled = disabled);
      clothStretchRelaxInput && (clothStretchRelaxInput.disabled = disabled);
      clothVolumeComplianceInput && (clothVolumeComplianceInput.disabled = disabled);
      clothPressureInput && (clothPressureInput.disabled = disabled);
      clothInternalGasDensityInput && (clothInternalGasDensityInput.disabled = disabled);
      clothAmbientGasDensityInput && (clothAmbientGasDensityInput.disabled = disabled);
      clothAngularDampingInput && (clothAngularDampingInput.disabled = disabled);
      clothBendingRelaxInput && (clothBendingRelaxInput.disabled = disabled);
      clothFluidComplianceInput && (clothFluidComplianceInput.disabled = disabled);
    };

    disableClothInputs(inputsDisabled);

    if (!hasCloth || !displayCloth) {
      refreshClothPinButton();
      return;
    }

    const cloth = ensureClothSettings(displayCloth);
    clothPinnedInput && (clothPinnedInput.value = cloth.pinnedVertexIndices.join(', '));
    clothMassInput && (clothMassInput.value = cloth.massPerVertex.toString());
    clothStretchComplianceInput && (clothStretchComplianceInput.value = cloth.stretchCompliance.toString());
    clothBendingComplianceInput && (clothBendingComplianceInput.value = cloth.bendingCompliance.toString());
    clothStretchRelaxInput && (clothStretchRelaxInput.value = cloth.stretchRelaxation.toString());
    clothVolumeComplianceInput && (clothVolumeComplianceInput.value = cloth.volumeCompliance.toString());
    clothPressureInput && (clothPressureInput.value = cloth.pressure.toString());
    clothInternalGasDensityInput && (clothInternalGasDensityInput.value = cloth.internalGasDensity.toString());
    clothAmbientGasDensityInput && (clothAmbientGasDensityInput.value = cloth.ambientGasDensity.toString());
    clothAngularDampingInput && (clothAngularDampingInput.value = cloth.angularDamping.toString());
    clothBendingRelaxInput && (clothBendingRelaxInput.value = cloth.bendingRelaxation.toString());
    clothFluidComplianceInput && (clothFluidComplianceInput.value = cloth.fluidContactCompliance.toString());

    if (activeCloth) {
      refreshPinnedHandleVisuals();
    }
    refreshClothPinButton();
  }

  function clampPinnedVerticesToGeometry(object: EditorObject) {
    if (object.phase !== 'cloth') {
      return;
    }
    const cloth = ensureClothSettings(object);
    const positions = (object.mesh.geometry as THREE.BufferGeometry).getAttribute('position');
    const maxIndex = positions ? positions.count : 0;
    const clamped = cloth.pinnedVertexIndices.filter((index) => index >= 0 && index < maxIndex);
    if (
      clamped.length !== cloth.pinnedVertexIndices.length ||
      !clamped.every((value, i) => value === cloth.pinnedVertexIndices[i])
    ) {
      cloth.pinnedVertexIndices = clamped;
      updateClothPinnedInput(cloth);
      refreshPinnedHandleVisuals();
    }
  }

  function clampSelectionToGeometry(object: EditorObject) {
    const positions = (object.mesh.geometry as THREE.BufferGeometry).getAttribute('position');
    if (!positions || editSelectedVertices.size === 0) {
      return;
    }
    const maxIndex = positions.count;
    let changed = false;
    for (const index of Array.from(editSelectedVertices)) {
      if (index < 0 || index >= maxIndex) {
        editSelectedVertices.delete(index);
        changed = true;
      }
    }
    if (changed) {
      refreshPinnedHandleVisuals();
      refreshClothPinButton();
    }
  }

  function clearEditHelpers() {
    const helperParent = editHelperOwner ?? selectedObject?.mesh ?? null;
    if (editWireframe && helperParent) {
      editWireframe.geometry.dispose();
      editWireframe.material.dispose();
      helperParent.remove(editWireframe);
    }
    if (editVertexHandles && helperParent) {
      helperParent.remove(editVertexHandles);
    }
    editWireframe = null;
    editVertexHandles = null;
    resetVertexDragState();
    editHelperOwner = null;
  }

  function refreshEditHelpersFromGeometry() {
    if (!editMode || !selectedObject) {
      return;
    }
    const geometry = selectedObject.mesh.geometry as THREE.BufferGeometry;
    const positions = geometry.getAttribute('position');
    if (!positions) {
      return;
    }
    const cloth = selectedObject.phase === 'cloth' ? ensureClothSettings(selectedObject) : null;
    const pinned = new Set(cloth?.pinnedVertexIndices ?? []);
    if (editVertexHandles) {
      for (const child of editVertexHandles.children) {
        const handle = child as THREE.Mesh;
        const index = handle.userData.vertexIndex as number;
        handle.position.fromBufferAttribute(positions, index);
        applyHandleVisuals(handle, pinned.has(index));
      }
    }
    if (editWireframe) {
      editWireframe.geometry.dispose();
      editWireframe.geometry = new THREE.WireframeGeometry(geometry);
    }
  }

  function rebuildEditHelpers() {
    clearEditHelpers();
    if (!editMode || !selectedObject) {
      return;
    }
    const positions = (selectedObject.mesh.geometry as THREE.BufferGeometry).getAttribute('position');
    if (!positions) {
      return;
    }
    editHelperOwner = selectedObject.mesh;
    editVertexHandles = new THREE.Group();
    const pinned = selectedObject.phase === 'cloth' ? new Set(ensureClothSettings(selectedObject).pinnedVertexIndices) : null;
    for (let i = 0; i < positions.count; i++) {
      const handle = new THREE.Mesh(editHandleGeometry, editHandleMaterial);
      handle.userData.vertexIndex = i;
      applyHandleVisuals(handle, pinned?.has(i) ?? false);
      handle.position.fromBufferAttribute(positions, i);
      editVertexHandles.add(handle);
    }
    selectedObject.mesh.add(editVertexHandles);

    editWireframe = new THREE.LineSegments(
      new THREE.WireframeGeometry(selectedObject.mesh.geometry),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 })
    );
    editWireframe.renderOrder = 1;
    selectedObject.mesh.add(editWireframe);
    refreshClothPinButton();
  }

  function setEditMode(enabled: boolean) {
    const nextState = enabled && Boolean(selectedObject);
    if (editMode === nextState) {
      return;
    }
    editMode = nextState;
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
    if (!editMode) {
      updateGeometryAfterEdit();
      clearVertexSelection();
      clearEditHelpers();
    } else {
      rebuildEditHelpers();
    }
    updateSelectionVisuals();
  }

  function updateGeometryAfterEdit() {
    if (!selectedObject) {
      return;
    }
    const geometry = selectedObject.mesh.geometry as THREE.BufferGeometry;
    sanitizeGeometryPositions(geometry);
    const positionAttr = geometry.getAttribute('position');
    if (positionAttr) {
      positionAttr.needsUpdate = true;
    }
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    const indexAttr = geometry.getIndex();
    if (indexAttr) {
      indexAttr.needsUpdate = true;
    }
    clampPinnedVerticesToGeometry(selectedObject);
    clampSelectionToGeometry(selectedObject);
    invalidateClothSimulation(selectedObject.id);
    selectedObject.mesh.updateMatrixWorld(true);
    refreshEditHelpersFromGeometry();
    updateSelectionVisuals();
    notifySceneChanged();
  }

  function closeSelectedObjectSurface() {
    if (!selectedObject) {
      alert('Select an object to close its surface.');
      return;
    }
    const geometry = selectedObject.mesh.geometry as THREE.BufferGeometry;
    const positionAttr = geometry.getAttribute('position');
    if (!positionAttr) {
      alert('Selected object has no geometry to close.');
      return;
    }

    const sourceGeometry =
      (selectedObject.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined)?.clone()
      ?? geometry.clone();
    sourceGeometry.computeBoundingBox();
    const bounds = sourceGeometry.boundingBox;
    const maxDim = bounds
      ? Math.max(
        bounds.max.x - bounds.min.x,
        bounds.max.y - bounds.min.y,
        bounds.max.z - bounds.min.z,
      )
      : 1;
    const tolerance = Math.max(1e-6, maxDim * 1e-4);
    const merged = BufferGeometryUtils.mergeVertices(sourceGeometry, tolerance) ?? sourceGeometry;
    const closed = fillGeometryHoles(merged);
    const finalGeometry = closed ?? merged;
    finalGeometry.computeVertexNormals();
    finalGeometry.computeBoundingBox();
    finalGeometry.computeBoundingSphere();

    const oldGeometry = selectedObject.mesh.geometry;
    selectedObject.mesh.geometry = finalGeometry;
    selectedObject.mesh.userData.sourceGeometry = finalGeometry.clone();

    history.push(new GeometryChangeAction(
      'Close Surface',
      selectedObject.id,
      oldGeometry,
      finalGeometry,
      applyGeometry,
    ));

    updateGeometryAfterEdit();
  }

  function fillGeometryHoles(geometry: THREE.BufferGeometry) {
    const positionAttr = geometry.getAttribute('position');
    if (!positionAttr) {
      return null;
    }

    const indexAttr = geometry.getIndex();
    const indices = indexAttr ? Array.from(indexAttr.array) : null;
    const positions = positionAttr.array as Float32Array;
    const vertexCount = positionAttr.count;

    const faces: number[] = [];
    if (indices) {
      faces.push(...indices.map((value) => Number(value)));
    } else {
      for (let i = 0; i < vertexCount; i++) {
        faces.push(i);
      }
    }

    const edgeCounts = new Map<string, number>();
    const addEdge = (a: number, b: number) => {
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      edgeCounts.set(key, (edgeCounts.get(key) ?? 0) + 1);
    };

    for (let i = 0; i + 2 < faces.length; i += 3) {
      const a = faces[i];
      const b = faces[i + 1];
      const c = faces[i + 2];
      addEdge(a, b);
      addEdge(b, c);
      addEdge(c, a);
    }

    const boundaryEdges: Array<[number, number]> = [];
    edgeCounts.forEach((count, key) => {
      if (count === 1) {
        const [a, b] = key.split('_').map((value) => Number.parseInt(value, 10));
        boundaryEdges.push([a, b]);
      }
    });

    if (boundaryEdges.length === 0) {
      return geometry;
    }

    const adjacency = new Map<number, number[]>();
    const addAdj = (a: number, b: number) => {
      const list = adjacency.get(a) ?? [];
      list.push(b);
      adjacency.set(a, list);
    };
    boundaryEdges.forEach(([a, b]) => {
      addAdj(a, b);
      addAdj(b, a);
    });

    const visited = new Set<number>();
    const loops: number[][] = [];
    boundaryEdges.forEach(([start]) => {
      if (visited.has(start)) {
        return;
      }
      const loop: number[] = [];
      let current = start;
      let previous = -1;
      while (!visited.has(current)) {
        visited.add(current);
        loop.push(current);
        const neighbors = adjacency.get(current) ?? [];
        const next = neighbors.find((n) => n !== previous) ?? neighbors[0];
        if (next === undefined) {
          break;
        }
        previous = current;
        current = next;
      }
      if (loop.length >= 3) {
        loops.push(loop);
      }
    });

    if (loops.length === 0) {
      return geometry;
    }

    const newPositions = Array.from(positions);
    const newIndices = faces.slice();
    loops.forEach((loop) => {
      const centroid = new THREE.Vector3();
      loop.forEach((index) => {
        centroid.x += positions[index * 3];
        centroid.y += positions[index * 3 + 1];
        centroid.z += positions[index * 3 + 2];
      });
      centroid.multiplyScalar(1 / loop.length);
      const centroidIndex = newPositions.length / 3;
      newPositions.push(centroid.x, centroid.y, centroid.z);
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        newIndices.push(a, b, centroidIndex);
      }
    });

    const filled = new THREE.BufferGeometry();
    filled.setAttribute('position', new THREE.Float32BufferAttribute(newPositions, 3));
    filled.setIndex(newIndices);
    return filled;
  }

  function subdivideSelectedObjectFaces() {
    if (!selectedObject) {
      return;
    }
    const geometry = selectedObject.mesh.geometry as THREE.BufferGeometry;
    const positionAttr = geometry.getAttribute('position');
    if (!positionAttr) {
      return;
    }
    const indexAttr = geometry.getIndex();
    const faces: [number, number, number][] = [];
    if (indexAttr) {
      for (let i = 0; i < indexAttr.count; i += 3) {
        faces.push([indexAttr.getX(i), indexAttr.getX(i + 1), indexAttr.getX(i + 2)]);
      }
    } else {
      for (let i = 0; i + 2 < positionAttr.count; i += 3) {
        faces.push([i, i + 1, i + 2]);
      }
    }
    if (!faces.length) {
      return;
    }

    const baseVertices: THREE.Vector3[] = [];
    const tempVertex = new THREE.Vector3();
    for (let i = 0; i < positionAttr.count; i++) {
      tempVertex.fromBufferAttribute(positionAttr, i);
      baseVertices.push(tempVertex.clone());
    }

    const midpointCache = new Map<string, number>();
    const getMidpointIndex = (a: number, b: number) => {
      const key = `${Math.min(a, b)}_${Math.max(a, b)}`;
      const existing = midpointCache.get(key);
      if (existing !== undefined) {
        return existing;
      }
      const midpoint = new THREE.Vector3().addVectors(baseVertices[a], baseVertices[b]).multiplyScalar(0.5);
      const index = baseVertices.length;
      baseVertices.push(midpoint);
      midpointCache.set(key, index);
      return index;
    };

    const newIndices: number[] = [];
    for (const [a, b, c] of faces) {
      const ab = getMidpointIndex(a, b);
      const bc = getMidpointIndex(b, c);
      const ca = getMidpointIndex(c, a);
      newIndices.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }

    const positionArray = new Float32Array(baseVertices.length * 3);
    for (let i = 0; i < baseVertices.length; i++) {
      const v = baseVertices[i];
      const offset = i * 3;
      positionArray[offset] = v.x;
      positionArray[offset + 1] = v.y;
      positionArray[offset + 2] = v.z;
    }
    const indexArray = newIndices.length > 65535
      ? new Uint32Array(newIndices)
      : new Uint16Array(newIndices);
    const newGeometry = new THREE.BufferGeometry();
    newGeometry.setAttribute('position', new THREE.BufferAttribute(positionArray, 3));
    newGeometry.setIndex(new THREE.BufferAttribute(indexArray, 1));
    sanitizeGeometryPositions(newGeometry);
    newGeometry.computeVertexNormals();
    newGeometry.computeBoundingBox();
    newGeometry.computeBoundingSphere();

    geometry.dispose();
    selectedObject.mesh.geometry = newGeometry;

    if (editMode) {
      rebuildEditHelpers();
    } else {
      clearEditHelpers();
    }
    updateGeometryAfterEdit();
  }

  type KeyframeChannel = 'position' | 'rotation';

  function setKeyframedHighlight(target: HTMLElement | null, active: boolean) {
    if (!target) {
      return;
    }
    target.classList.toggle('keyframed', active);
  }

  function renderTimelineKeyframeMarks(tracks: KeyframeTrackSet | null, currentFrame: number) {
    if (!timelineKeyframeMarks || !timelineSlider) {
      return;
    }

    timelineKeyframeMarks.replaceChildren();

    if (!tracks) {
      return;
    }

    const minFrame = Number(timelineSlider.min) || 0;
    const maxFrame = Number(timelineSlider.max) || 600;
    const frameSpan = Math.max(1, maxFrame - minFrame);
    if (maxFrame <= minFrame) {
      return;
    }

    const frames = new Set<number>();
    for (const entry of tracks.position) {
      frames.add(entry.frame);
    }
    for (const entry of tracks.rotation) {
      frames.add(entry.frame);
    }

    if (activeKeyframeFrame !== null && !frames.has(activeKeyframeFrame)) {
      activeKeyframeFrame = null;
    }

    const sortedFrames = [...frames].sort((a, b) => a - b);
    for (const frame of sortedFrames) {
      const marker = document.createElement('div');
      marker.className = 'timeline-keyframe-mark';
      if (frame === currentFrame) {
        marker.classList.add('is-current');
      }
      if (activeKeyframeFrame === frame) {
        marker.classList.add('is-active');
      }
      const clamped = Math.max(minFrame, Math.min(frame, maxFrame));
      const percentage = ((clamped - minFrame) / frameSpan) * 100;
      marker.style.left = `${percentage}%`;
      marker.title = `Frame ${frame.toString().padStart(3, '0')}`;
      marker.dataset.frame = frame.toString();
      marker.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!timelineKeyframeMarks) {
          return;
        }
        marker.setPointerCapture(event.pointerId);
        setActiveKeyframeFrame(frame);
        const rect = timelineKeyframeMarks.getBoundingClientRect();
        draggingKeyframe = {
          pointerId: event.pointerId,
          originalFrame: frame,
          targetFrame: frame,
          minFrame,
          maxFrame,
          element: marker,
          trackRect: rect,
        };
        marker.classList.add('is-dragging');
      });
      timelineKeyframeMarks.appendChild(marker);
    }
  }

  function refreshKeyframeHighlightState(frame: number) {
    const tracks = selectedObject ? keyframes.get(selectedObject.id) : null;
    const positionKeyedThisFrame = Boolean(tracks?.position.some((entry) => entry.frame === frame));
    const rotationKeyedThisFrame = Boolean(tracks?.rotation.some((entry) => entry.frame === frame));
    const frameHasKeyframe = positionKeyedThisFrame || rotationKeyedThisFrame;

    setKeyframedHighlight(positionStatus, positionKeyedThisFrame);
    setKeyframedHighlight(rotationStatus, rotationKeyedThisFrame);
    setKeyframedHighlight(timelineFrameLabel, frameHasKeyframe);
    setKeyframedHighlight(timelineSlider, frameHasKeyframe);
    renderTimelineKeyframeMarks(tracks ?? null, frame);

    if (timelineCurrentFrameInput) {
      timelineCurrentFrameInput.value = frame.toString();
    }
  }

  function flashKeyframeFeedback(channel: KeyframeChannel, frame: number) {
    const row = channel === 'position' ? positionStatus : rotationStatus;
    setKeyframedHighlight(row, true);
    setKeyframedHighlight(timelineFrameLabel, true);
    setKeyframedHighlight(timelineSlider, true);
    if (timelineCurrentFrameInput) {
      timelineCurrentFrameInput.value = frame.toString();
    }
  }

  function ensureKeyframeTracks(id: number) {
    if (!keyframes.has(id)) {
      keyframes.set(id, { position: [], rotation: [] });
    }
    return keyframes.get(id)!;
  }

  function deleteKeyframesAtFrame(object: EditorObject, frame: number) {
    const tracks = keyframes.get(object.id);
    if (!tracks) {
      return false;
    }
    const originalCounts = {
      position: tracks.position.length,
      rotation: tracks.rotation.length,
    };
    const oldTracks = {
      position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
      rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
    };

    tracks.position = tracks.position.filter((entry) => entry.frame !== frame);
    tracks.rotation = tracks.rotation.filter((entry) => entry.frame !== frame);
    const changed = originalCounts.position !== tracks.position.length || originalCounts.rotation !== tracks.rotation.length;

    if (changed) {
      history.push(new KeyframeChangeAction(
        'Delete Keyframe',
        object.id,
        applyKeyframes,
        oldTracks,
        {
          position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
          rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
        }
      ));
    }
    return changed;
  }

  function moveKeyframesForObject(object: EditorObject, fromFrame: number, toFrame: number) {
    const tracks = keyframes.get(object.id);
    if (!tracks || fromFrame === toFrame) {
      return false;
    }
    let changed = false;
    const moveTrack = (track: Array<KeyframeTrackEntry>) => {
      const moving = track.filter((entry) => entry.frame === fromFrame);
      if (!moving.length) {
        return track;
      }
      changed = true;
      const withoutFrom = track.filter((entry) => entry.frame !== fromFrame);
      const filtered = withoutFrom.filter((entry) => entry.frame !== toFrame);
      moving.forEach((entry) => filtered.push({ frame: toFrame, value: entry.value }));
      filtered.sort((a, b) => a.frame - b.frame);
      return filtered;
    };

    tracks.position = moveTrack(tracks.position);
    tracks.rotation = moveTrack(tracks.rotation);
    return changed;
  }

  function setActiveKeyframeFrame(frame: number | null) {
    activeKeyframeFrame = frame;
    if (!timelineKeyframeMarks) {
      return;
    }
    const marks = Array.from(timelineKeyframeMarks.querySelectorAll<HTMLDivElement>('.timeline-keyframe-mark'));
    marks.forEach((mark) => {
      const markFrame = Number.parseInt(mark.dataset.frame ?? '', 10);
      mark.classList.toggle('is-active', frame !== null && markFrame === frame);
    });
  }

  function seekTimelineFrame(frame: number) {
    if (!timelineSlider) {
      return;
    }
    const minFrame = Number(timelineSlider.min) || 0;
    const maxFrame = Number(timelineSlider.max) || 600;
    const clamped = Math.max(minFrame, Math.min(frame, maxFrame));
    timelineSlider.value = clamped.toString();
    options.onTimelineSeek?.(clamped);
  }

  function updateKeyframeDrag(event: PointerEvent) {
    if (!draggingKeyframe || draggingKeyframe.pointerId !== event.pointerId) {
      return;
    }
    const { minFrame, maxFrame, trackRect, element } = draggingKeyframe;
    if (trackRect.width <= 0) {
      return;
    }
    const t = Math.min(Math.max((event.clientX - trackRect.left) / trackRect.width, 0), 1);
    const span = Math.max(1, maxFrame - minFrame);
    const frame = Math.round(minFrame + t * span);
    draggingKeyframe.targetFrame = frame;
    const percentage = ((frame - minFrame) / span) * 100;
    element.style.left = `${percentage}%`;
  }

  function finishKeyframeDrag(event: PointerEvent) {
    if (!draggingKeyframe || draggingKeyframe.pointerId !== event.pointerId) {
      return;
    }
    event.preventDefault();
    const { originalFrame, targetFrame: rawTarget, minFrame, maxFrame, element } = draggingKeyframe;
    const targetFrame = Math.max(minFrame, Math.min(rawTarget, maxFrame));
    element.classList.remove('is-dragging');
    if (element.hasPointerCapture(event.pointerId)) {
      element.releasePointerCapture(event.pointerId);
    }
    draggingKeyframe = null;

    if (selectedObject) {
      const tracks = ensureKeyframeTracks(selectedObject.id);
      const oldTracks = {
        position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
        rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
      };

      const moved = moveKeyframesForObject(selectedObject, originalFrame, targetFrame);
      if (moved) {
        history.push(new KeyframeChangeAction(
          'Move Keyframe',
          selectedObject.id,
          applyKeyframes,
          oldTracks,
          {
            position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
            rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
          }
        ));
        notifySceneChanged();
      }
    }

    setActiveKeyframeFrame(targetFrame);
    seekTimelineFrame(targetFrame);
    refreshKeyframeHighlightState(targetFrame);
  }

  function getCurrentFrameIndex() {
    return options.getCurrentFrame?.() ?? pendingFrameForPreview ?? 0;
  }

  function addKeyframeForSelection(channel: KeyframeChannel) {
    if (!selectedObject) {
      return;
    }
    if (selectedObject.phase !== 'rigid' || selectedObject.rigidMotion !== 'fixed') {
      alert('Keyframes are currently supported for rigid bodies set to "Rigid (Fixed)". Switch the phase to animate solids.');
      return;
    }
    const frame = getCurrentFrameIndex();
    const tracks = ensureKeyframeTracks(selectedObject.id);
    const track = tracks[channel];
    const value: Vec3Tuple = channel === 'position'
      ? worldToUserVec3(selectedObject.mesh.position.clone())
      : getTrackedRotation(selectedObject);

    const existingIndex = track.findIndex((key) => key.frame === frame);

    const oldTracks = {
      position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
      rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
    };

    if (existingIndex >= 0) {
      track[existingIndex].value = value;
    } else {
      track.push({ frame, value });
      track.sort((a, b) => a.frame - b.frame);
    }

    history.push(new KeyframeChangeAction(
      'Add Keyframe',
      selectedObject.id,
      applyKeyframes,
      oldTracks,
      {
        position: tracks.position.map(k => ({ ...k, value: [...k.value] as Vec3Tuple })),
        rotation: tracks.rotation.map(k => ({ ...k, value: [...k.value] as Vec3Tuple }))
      }
    ));

    flashKeyframeFeedback(channel, frame);
    refreshKeyframeHighlightState(frame);
  }

  function sampleTrack(track: Array<{ frame: number; value: Vec3Tuple }>, frame: number, channel: KeyframeChannel): Vec3Tuple | null {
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

    if (next.frame === previous.frame) {
      return previous.value;
    }

    const t = (frame - previous.frame) / Math.max(1, next.frame - previous.frame);
    const interpolate = (a: number, b: number) => lerp(a, b, t);
    return [
      interpolate(previous.value[0], next.value[0]),
      interpolate(previous.value[1], next.value[1]),
      interpolate(previous.value[2], next.value[2]),
    ];
  }

  function applyKeyframesAtFrame(frame: number, notify = false) {
    let changed = false;
    for (const object of objects) {
      const tracks = keyframes.get(object.id);
      if (!tracks) {
        continue;
      }
      const position = sampleTrack(tracks.position, frame, 'position');
      const rotation = sampleTrack(tracks.rotation, frame, 'rotation');
      if (position) {
        object.mesh.position.set(position[0], position[1], position[2]);
        changed = true;
      }
      if (rotation) {
        object.mesh.rotation.set(rotation[0], rotation[1], rotation[2]);
        resetRotationTrack(object);
        changed = true;
      }
    }

    if (changed) {
      transformControls.update();
      if (notify) {
        notifySceneChanged();
      } else {
        updateSelectionVisuals();
        requestListRefresh();
      }
    }

    if (selectedObject) {
      refreshKeyframeHighlightState(frame);
    }
  }

  function notifySceneChanged(silent = false) {
    syncDomainOverlayFromObjects();
    const snapshots = objects.map(buildSnapshot);
    if (!silent) {
      options.onSceneChanged?.(snapshots);
    }
    updateSelectionVisuals();
    refreshDomainOverlayVisibility();
    requestListRefresh();
  }

  function refreshLighting() {
    for (const light of navigatorLights) {
      scene.remove(light);
    }
    navigatorLights = [];

    if (navigatorShadingMode === 'material') {
      const ambient = new THREE.AmbientLight(0xffffff, 0.45);
      const key = new THREE.DirectionalLight(0xffffff, 0.85);
      key.position.set(4, 6, 8);
      const rim = new THREE.DirectionalLight(0x7ec8ff, 0.35);
      rim.position.set(-3, -4, 4.5);

      navigatorLights.push(ambient, key, rim);
      navigatorLights.forEach((light) => scene.add(light));
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.0;
    } else {
      renderer.toneMapping = THREE.NoToneMapping;
    }
  }

  function rebuildObjectMaterials() {
    for (const object of objects) {
      const previousMaterial = object.mesh.material as THREE.Material;
      object.mesh.material = createMaterial();
      applyPhaseColor(object);
      if (typeof previousMaterial.dispose === 'function') {
        previousMaterial.dispose();
      }
    }

    updateSelectionVisuals();
  }

  function syncShadingControls() {
    navigatorShadingButtons?.forEach((button) => {
      const mode = button.dataset.shadingMode as NavigatorShadingMode | undefined;
      const isActive = mode === navigatorShadingMode;
      button.classList.toggle('active', isActive);
      button.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });

    if (objectOpacityInput) {
      objectOpacityInput.value = (navigatorObjectOpacityByPhase.get(activeObjectOpacityPhase) ?? DEFAULT_OBJECT_OPACITY).toFixed(2);
    }
    if (objectOpacityValue) {
      objectOpacityValue.textContent = formatOpacityValue(
        navigatorObjectOpacityByPhase.get(activeObjectOpacityPhase) ?? DEFAULT_OBJECT_OPACITY,
      );
    }
    if (particleOpacityInput) {
      particleOpacityInput.value = (navigatorParticleOpacityByPhase.get(activeParticleOpacityPhase) ?? DEFAULT_PARTICLE_OPACITY).toFixed(2);
    }
    if (particleOpacityValue) {
      particleOpacityValue.textContent = formatOpacityValue(
        navigatorParticleOpacityByPhase.get(activeParticleOpacityPhase) ?? DEFAULT_PARTICLE_OPACITY,
      );
    }
    if (meshOpacityInput) {
      meshOpacityInput.value = (navigatorMeshOpacityByPhase.get(activeMeshOpacityPhase) ?? DEFAULT_MESH_OPACITY).toFixed(2);
    }
    if (meshOpacityValue) {
      meshOpacityValue.textContent = formatOpacityValue(
        navigatorMeshOpacityByPhase.get(activeMeshOpacityPhase) ?? DEFAULT_MESH_OPACITY,
      );
    }

    objectOpacityPhaseButtons.forEach((button, phase) => {
      const value = navigatorObjectOpacityByPhase.get(phase) ?? DEFAULT_OBJECT_OPACITY;
      const valueLabel = objectOpacityPhaseValues.get(phase);
      if (valueLabel) {
        valueLabel.textContent = formatOpacityValue(value);
      }
      button.classList.toggle('active', phase === activeObjectOpacityPhase);
    });

    particleOpacityPhaseButtons.forEach((button, phase) => {
      const value = navigatorParticleOpacityByPhase.get(phase) ?? DEFAULT_PARTICLE_OPACITY;
      const valueLabel = particleOpacityPhaseValues.get(phase);
      if (valueLabel) {
        valueLabel.textContent = formatOpacityValue(value);
      }
      button.classList.toggle('active', phase === activeParticleOpacityPhase);
    });

    meshOpacityPhaseButtons.forEach((button, phase) => {
      const value = navigatorMeshOpacityByPhase.get(phase) ?? DEFAULT_MESH_OPACITY;
      const valueLabel = meshOpacityPhaseValues.get(phase);
      if (valueLabel) {
        valueLabel.textContent = formatOpacityValue(value);
      }
      button.classList.toggle('active', phase === activeMeshOpacityPhase);
    });
  }

  const clampOpacity = (value: number, fallback: number) => {
    if (!Number.isFinite(value)) {
      return fallback;
    }
    return Math.min(1, Math.max(0, value));
  };

  const getParticleTargetOpacity = (phase: NavigatorParticlePhase) => {
    return navigatorParticleOpacityByPhase.get(phase) ?? DEFAULT_PARTICLE_OPACITY;
  };

  const getMeshTargetOpacity = (phase: ScenePhase) => {
    return navigatorMeshOpacityByPhase.get(phase) ?? DEFAULT_MESH_OPACITY;
  };

  const applyParticlePhaseVisibility = () => {
    let anyVisible = false;
    particleLayers.forEach(({ points }, phase) => {
      const hidden = navigatorHiddenParticlePhases.has(phase);
      points.visible = !hidden;
      if (!hidden) {
        anyVisible = true;
      }
    });
    if (navigatorGranularMesh) {
      const hidden = navigatorHiddenParticlePhases.has('dem');
      navigatorGranularMesh.visible = !hidden;
      if (!hidden) {
        anyVisible = true;
      }
    }
    if (particleGroup) {
      particleGroup.visible = anyVisible;
    }
  };

  function setNavigatorObjectOpacity(phase: ScenePhase, value: number) {
    const currentOpacity = navigatorObjectOpacityByPhase.get(phase) ?? DEFAULT_OBJECT_OPACITY;
    const nextOpacity = clampOpacity(value, currentOpacity);
    if (currentOpacity === nextOpacity) {
      return;
    }
    navigatorObjectOpacityByPhase.set(phase, nextOpacity);
    rebuildObjectMaterials();
    syncShadingControls();
  }

  function applyParticleOpacityState(material: THREE.PointsMaterial, phase: NavigatorParticlePhase) {
    const targetOpacity = getParticleTargetOpacity(phase);
    const isOpaque = targetOpacity >= 0.999;
    material.opacity = targetOpacity;
    material.transparent = !isOpaque;
    material.depthWrite = isOpaque;
    material.alphaTest = isOpaque ? 0 : 0.2;
    material.needsUpdate = true;
  }

  function applyGranularMeshOpacity() {
    if (!navigatorGranularMaterial) {
      return;
    }
    const targetOpacity = getMeshTargetOpacity('dem');
    const isOpaque = targetOpacity >= 0.999;
    navigatorGranularMaterial.opacity = targetOpacity;
    navigatorGranularMaterial.transparent = !isOpaque;
    navigatorGranularMaterial.depthWrite = isOpaque;
    navigatorGranularMaterial.needsUpdate = true;
  }

  function applyFluidSurfaceOpacity() {
    if (!navigatorFluidSurfaceMesh) {
      return;
    }
    const targetOpacity = getMeshTargetOpacity('fluid');
    const material = navigatorFluidSurfaceMesh.material as THREE.MeshStandardMaterial;
    const isOpaque = targetOpacity >= 0.999;
    material.opacity = targetOpacity;
    material.transparent = !isOpaque;
    material.depthWrite = isOpaque;
    material.needsUpdate = true;
  }

  function setNavigatorParticleOpacity(phase: ScenePhase, value: number) {
    const currentOpacity = navigatorParticleOpacityByPhase.get(phase) ?? DEFAULT_PARTICLE_OPACITY;
    const nextOpacity = clampOpacity(value, currentOpacity);
    navigatorParticleOpacityByPhase.set(phase, nextOpacity);
    particleLayers.forEach(({ material }, phase) => {
      applyParticleOpacityState(material, phase);
    });
    applyGranularMeshOpacity();
    syncShadingControls();
  }

  function setNavigatorMeshOpacity(phase: ScenePhase, value: number) {
    const currentOpacity = navigatorMeshOpacityByPhase.get(phase) ?? DEFAULT_MESH_OPACITY;
    const nextOpacity = clampOpacity(value, currentOpacity);
    navigatorMeshOpacityByPhase.set(phase, nextOpacity);
    applyFluidSurfaceOpacity();
    applyGranularMeshOpacity();
    syncShadingControls();
  }

  function toggleNavigatorParticlePhase(phase: NavigatorParticlePhase) {
    if (navigatorHiddenParticlePhases.has(phase)) {
      navigatorHiddenParticlePhases.delete(phase);
    } else {
      navigatorHiddenParticlePhases.add(phase);
    }
    applyParticlePhaseVisibility();
    requestListRefresh();
  }

  function setNavigatorShadingMode(mode: NavigatorShadingMode) {
    if (!mode || navigatorShadingMode === mode) {
      return;
    }

    navigatorShadingMode = mode;
    refreshLighting();
    applyRendererQuality();
    updateCanvasSize();
    rebuildObjectMaterials();
    syncShadingControls();
  }

  function disposeNavigatorGranularMesh() {
    if (navigatorGranularMesh) {
      if (particleGroup) {
        particleGroup.remove(navigatorGranularMesh);
      } else {
        scene.remove(navigatorGranularMesh);
      }
      navigatorGranularMesh.dispose();
      navigatorGranularMesh = null;
    }
    if (navigatorGranularGeometry) {
      navigatorGranularGeometry.dispose();
      navigatorGranularGeometry = null;
    }
    if (navigatorGranularMaterial) {
      navigatorGranularMaterial.dispose();
      navigatorGranularMaterial = null;
    }
    navigatorGranularMeshCapacity = 0;
  }



  function disposeNavigatorParticles() {
    particleLayers.forEach(({ points, geometry, material }) => {
      if (particleGroup) {
        particleGroup.remove(points);
      }
      geometry.dispose();
      material.dispose();
    });
    particleLayers.clear();
    if (particleGroup) {
      scene.remove(particleGroup);
      particleGroup = null;
    }
    disposeNavigatorFluidSurface();
    disposeNavigatorGranularMesh();
  }

  function updateRigidBodies(bodies: RigidBodyTransformPayload[] | null) {
    if (!bodies || bodies.length === 0) {
      rigidBodyRestTransforms.forEach((rest, id) => {
        const object = objects.find((entry) => entry.id === id);
        if (!object) {
          return;
        }
        object.mesh.position.copy(rest.position);
        object.mesh.quaternion.copy(rest.quaternion);
      });
      rigidBodyRestTransforms.clear();
      return;
    }

    bodies.forEach((body) => {
      const object = objects.find((entry) => entry.id === body.id);
      if (!object || object.phase !== 'rigid' || object.rigidMotion === 'fixed') {
        return;
      }
      if (!rigidBodyRestTransforms.has(object.id)) {
        rigidBodyRestTransforms.set(object.id, {
          position: object.mesh.position.clone(),
          quaternion: object.mesh.quaternion.clone(),
        });
      }
      object.mesh.position.set(body.position[0], body.position[1], body.position[2]);
      object.mesh.quaternion.set(
        body.orientation[0],
        body.orientation[1],
        body.orientation[2],
        body.orientation[3]
      );
    });
  }

  function ensureNavigatorGranularMesh(count: number, hasColorData: boolean) {
    if (count <= 0) {
      disposeNavigatorGranularMesh();
      return null;
    }
    const needsNewMesh = !navigatorGranularMesh
      || !navigatorGranularGeometry
      || !navigatorGranularMaterial
      || count > navigatorGranularMeshCapacity
      || navigatorGranularMaterial.vertexColors !== hasColorData;

    if (needsNewMesh) {
      disposeNavigatorGranularMesh();
      navigatorGranularGeometry = new THREE.IcosahedronGeometry(navigatorGranularRadius, 1);
      navigatorGranularMaterial = new THREE.MeshStandardMaterial({
        color: 0xffc857,
        emissive: 0xff9f1c,
        emissiveIntensity: 0.35,
        roughness: 0.3,
        metalness: 0.15,
        transparent: true,
        opacity: getMeshTargetOpacity('dem'),
      });
      navigatorGranularMaterial.vertexColors = hasColorData;
      navigatorGranularMesh = new THREE.InstancedMesh(navigatorGranularGeometry, navigatorGranularMaterial, count);
      navigatorGranularMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      navigatorGranularMesh.name = 'navigator-granular-mesh';
      navigatorGranularMesh.renderOrder = 2;
      navigatorGranularMesh.frustumCulled = false;
      navigatorGranularMeshCapacity = count;

      if (!particleGroup) {
        particleGroup = new THREE.Group();
        particleGroup.name = 'navigator-particles';
        particleGroup.renderOrder = 2;
        scene.add(particleGroup);
      }
      particleGroup.add(navigatorGranularMesh);
    }

    return navigatorGranularMesh;
  }

  function updateNavigatorGranularMesh(positions: number[], colors: number[] | null, hasColorData: boolean) {
    const count = Math.floor(positions.length / 3);
    const mesh = ensureNavigatorGranularMesh(count, hasColorData);
    if (!mesh) {
      return;
    }
    const tempMatrix = new THREE.Matrix4();
    const tempPosition = new THREE.Vector3();
    const tempColor = new THREE.Color();

    for (let i = 0; i < count; i++) {
      const base = i * 3;
      tempPosition.set(positions[base], positions[base + 1], positions[base + 2]);
      tempMatrix.makeTranslation(tempPosition.x, tempPosition.y, tempPosition.z);
      mesh.setMatrixAt(i, tempMatrix);
      if (hasColorData && colors) {
        tempColor.setRGB(colors[base], colors[base + 1], colors[base + 2]);
        mesh.setColorAt(i, tempColor);
      }
    }
    mesh.count = count;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
    applyGranularMeshOpacity();
    const hidden = navigatorHiddenParticlePhases.has('dem');
    mesh.visible = !hidden;
  }

  function updateNavigatorParticles(particles: NavigatorParticlePayload | null) {
    if (!particles || particles.positions.length === 0) {
      disposeNavigatorParticles();
      navigatorFluidSamples = null;
      return;
    }

    const { positions, colors, samplePhases } = particles;
    if (particles.particleSpacing && Number.isFinite(particles.particleSpacing)) {
      const spacingRadius = particles.particleSpacing * 0.5;
      if (navigatorGranularRadius !== spacingRadius) {
        navigatorGranularRadius = spacingRadius;
        disposeNavigatorGranularMesh();
      }
    } else if (particles.fluidRadius && Number.isFinite(particles.fluidRadius)) {
      if (navigatorGranularRadius !== particles.fluidRadius) {
        navigatorGranularRadius = particles.fluidRadius;
        disposeNavigatorGranularMesh();
      }
    }
    if (particles.fluidPositions && particles.fluidPositions.length > 0 && particles.fluidRadius) {
      navigatorFluidSamples = { positions: particles.fluidPositions, radius: particles.fluidRadius };
    } else {
      navigatorFluidSamples = null;
    }
    const hasColorData = !!colors && colors.length === positions.length;
    const useGranularMesh = navigatorRealtimeEnabled && navigatorGranularMeshEnabled;
    const samplesPerPhase: Record<NavigatorParticlePhase, number[]> = {
      fluid: [],
      dem: [],
      rigid: [],

    };
    const colorsPerPhase: Record<NavigatorParticlePhase, number[] | null> = {
      fluid: hasColorData ? [] : null,
      dem: hasColorData ? [] : null,
      rigid: hasColorData ? [] : null,

    };
    const totalSamples = Math.floor(positions.length / 3);

    for (let i = 0; i < totalSamples; i++) {
      const base = i * 3;
      const phaseCode = samplePhases?.[i];
      const phase = (phaseCode !== undefined && navigatorParticlePhaseCodes[phaseCode]) || 'fluid';
      samplesPerPhase[phase].push(positions[base], positions[base + 1], positions[base + 2]);
      const targetColors = colorsPerPhase[phase];
      if (hasColorData && targetColors) {
        targetColors.push(colors![base], colors![base + 1], colors![base + 2]);
      }
    }

    if (!particleGroup) {
      particleGroup = new THREE.Group();
      particleGroup.name = 'navigator-particles';
      particleGroup.renderOrder = 2;
      scene.add(particleGroup);
    }

    const activePhases = new Set<NavigatorParticlePhase>();
    let hasGranularSamples = false;

    navigatorParticlePhases.forEach((phase) => {
      const phasePositions = samplesPerPhase[phase];
      if (phasePositions.length === 0) {
        return;
      }

      const phaseColors = colorsPerPhase[phase];
      if (phase === 'dem' && useGranularMesh) {
        updateNavigatorGranularMesh(phasePositions, phaseColors, hasColorData);
        hasGranularSamples = true;
        return;
      }

      activePhases.add(phase);
      const existing = particleLayers.get(phase);
      const geometry = existing?.geometry ?? new THREE.BufferGeometry();
      const positionAttr = new THREE.Float32BufferAttribute(new Float32Array(phasePositions), 3);
      positionAttr.needsUpdate = true;
      geometry.setAttribute('position', positionAttr);

      if (phaseColors && phaseColors.length === phasePositions.length) {
        const colorAttr = new THREE.Float32BufferAttribute(new Float32Array(phaseColors), 3);
        colorAttr.needsUpdate = true;
        geometry.setAttribute('color', colorAttr);
      } else {
        geometry.deleteAttribute('color');
      }
      geometry.setDrawRange(0, phasePositions.length / 3);

      const material = existing?.material ??
        new THREE.PointsMaterial({
          color: 0x66c0ff,
          size: 0.045,
          sizeAttenuation: true,
          transparent: true,
          opacity: navigatorParticleOpacityByPhase.get(phase) ?? DEFAULT_PARTICLE_OPACITY,
          depthWrite: false,
          depthTest: true,
          blending: THREE.NormalBlending,
          vertexColors: hasColorData,
          alphaTest: 0.2,
        });

      material.vertexColors = hasColorData;
      if (!hasColorData) {
        material.color.set(0x7ee0ff);
      }
      applyParticleOpacityState(material, phase);

      let points = existing?.points;
      if (!points) {
        points = new THREE.Points(geometry, material);
        points.name = `navigator-particles-${phase}`;
        points.renderOrder = 2;
        points.frustumCulled = false;
        particleLayers.set(phase, { geometry, material, points });
        particleGroup?.add(points);
      } else {
        points.geometry = geometry;
        points.material = material;
        points.frustumCulled = false;
      }

      points.visible = true;
    });

    particleLayers.forEach((layer, phase) => {
      if (activePhases.has(phase)) {
        return;
      }
      if (particleGroup) {
        particleGroup.remove(layer.points);
      }
      layer.geometry.dispose();
      layer.material.dispose();
      particleLayers.delete(phase);
    });

    if (!useGranularMesh || !hasGranularSamples) {
      disposeNavigatorGranularMesh();
    }

    if (particleGroup) {
      particleGroup.traverse((child: any) => {
        child.renderOrder = 2;
      });
    }

    applyParticlePhaseVisibility();
    updateNavigatorFluidSurface(navigatorFluidSamples);
  }

  function disposeNavigatorFluidSurface() {
    if (navigatorFluidSurfaceMesh) {
      scene.remove(navigatorFluidSurfaceMesh);
      navigatorFluidSurfaceMesh.geometry.dispose();
      (navigatorFluidSurfaceMesh.material as THREE.Material).dispose();
      navigatorFluidSurfaceMesh = null;
    }
    if (navigatorFluidSurfaceGeometry) {
      navigatorFluidSurfaceGeometry.dispose();
      navigatorFluidSurfaceGeometry = null;
    }
  }

  function ensureFluidSurfaceWorker() {
    if (navigatorFluidSurfaceWorker) {
      return navigatorFluidSurfaceWorker;
    }
    navigatorFluidSurfaceWorker = new Worker(
      new URL('./surface/mesh/worker.ts', import.meta.url),
      { type: 'module' },
    );
    navigatorFluidSurfaceWorker.addEventListener(
      'message',
      (event: MessageEvent<{ requestId: number; vertices: Float32Array | null }>) => {
        const { requestId, vertices } = event.data;
        if (requestId === navigatorFluidSurfacePendingId) {
          navigatorFluidSurfaceInFlight = false;
          applyNavigatorFluidSurfaceVertices(vertices);
          return;
        }
        const resolver = fluidSurfaceRequestResolvers.get(requestId);
        if (resolver) {
          fluidSurfaceRequestResolvers.delete(requestId);
          resolver(vertices);
        }
      },
    );
    return navigatorFluidSurfaceWorker;
  }

  function applyNavigatorFluidSurfaceVertices(vertices: Float32Array | null) {
    if (!vertices || vertices.length === 0) {
      disposeNavigatorFluidSurface();
      return;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    geometry.computeBoundingBox();

    if (!navigatorFluidSurfaceMesh) {
      const material = new THREE.MeshStandardMaterial({
        color: 0x5bc7ff,
        transparent: true,
        opacity: navigatorMeshOpacityByPhase.get('fluid') ?? DEFAULT_MESH_OPACITY,
        roughness: 0.4,
        metalness: 0.1,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      navigatorFluidSurfaceMesh = new THREE.Mesh(geometry, material);
      navigatorFluidSurfaceMesh.name = 'navigator-fluid-surface';
      navigatorFluidSurfaceMesh.renderOrder = 1;
      navigatorFluidSurfaceMesh.frustumCulled = false;
      scene.add(navigatorFluidSurfaceMesh);
    } else {
      navigatorFluidSurfaceMesh.geometry.dispose();
      navigatorFluidSurfaceMesh.geometry = geometry;
    }

    if (navigatorFluidSurfaceGeometry) {
      navigatorFluidSurfaceGeometry.dispose();
    }
    navigatorFluidSurfaceGeometry = geometry;
    applyFluidSurfaceOpacity();
  }

  function ensureFluidSurfaceGpu() {
    if (!options.webgpuDevice) {
      return null;
    }
    if (!navigatorFluidSurfaceGpu) {
      navigatorFluidSurfaceGpu = new FluidSurfaceMeshGPU(options.webgpuDevice);
    }
    return navigatorFluidSurfaceGpu;
  }

  async function requestFluidSurfaceVertices(
    samples: { positions: Float32Array; radius: number },
  ): Promise<Float32Array | null> {
    const positionsCopy = new Float32Array(samples.positions);
    const gpu = fluidSurfaceSettings.backend === 'cpu' ? null : ensureFluidSurfaceGpu();
    if (gpu) {
      try {
        return await gpu.generateMesh(positionsCopy, samples.radius, fluidSurfaceSettings);
      } catch (error) {
        console.error('Fluid surface GPU mesh failed:', error);
      }
    }

    if (fluidSurfaceSettings.backend === 'gpu' && !options.webgpuDevice) {
      console.warn('Fluid surface GPU backend requested, but WebGPU is unavailable. Falling back to CPU.');
    }

    const requestId = navigatorFluidSurfaceRequestId + 1;
    navigatorFluidSurfaceRequestId = requestId;
    const worker = ensureFluidSurfaceWorker();
    return new Promise((resolve) => {
      fluidSurfaceRequestResolvers.set(requestId, resolve);
      worker.postMessage(
        {
          requestId,
          positions: positionsCopy,
          radius: samples.radius,
          settings: fluidSurfaceSettings,
        },
        [positionsCopy.buffer],
      );
    });
  }

  function updateNavigatorFluidSurface(
    samples: { positions: Float32Array; radius: number } | null,
    force = false,
  ) {
    if (!fluidSurfaceSettings.enabled || !samples || samples.positions.length === 0) {
      disposeNavigatorFluidSurface();
      return;
    }

    const now = performance.now();
    if (!force && now - navigatorFluidSurfaceUpdateTime < FLUID_SURFACE_UPDATE_INTERVAL_MS) {
      return;
    }
    navigatorFluidSurfaceUpdateTime = now;

    if (navigatorFluidSurfaceInFlight && !force) {
      return;
    }

    const requestId = navigatorFluidSurfaceRequestId + 1;
    navigatorFluidSurfaceRequestId = requestId;
    navigatorFluidSurfacePendingId = requestId;
    navigatorFluidSurfaceInFlight = true;

    const positionsCopy = new Float32Array(samples.positions);
    const gpu = fluidSurfaceSettings.backend === 'cpu' ? null : ensureFluidSurfaceGpu();
    if (gpu) {
      gpu.generateMesh(positionsCopy, samples.radius, fluidSurfaceSettings)
        .then((vertices) => {
          if (requestId !== navigatorFluidSurfacePendingId) {
            return;
          }
          navigatorFluidSurfaceInFlight = false;
          applyNavigatorFluidSurfaceVertices(vertices);
        })
        .catch((error) => {
          console.error('Fluid surface GPU mesh failed:', error);
          navigatorFluidSurfaceInFlight = false;
        });
      return;
    }

    if (fluidSurfaceSettings.backend === 'gpu' && !options.webgpuDevice) {
      console.warn('Fluid surface GPU backend requested, but WebGPU is unavailable. Falling back to CPU.');
    }

    const worker = ensureFluidSurfaceWorker();
    worker.postMessage(
      {
        requestId,
        positions: positionsCopy,
        radius: samples.radius,
        settings: fluidSurfaceSettings,
      },
      [positionsCopy.buffer],
    );
  }

  function extractFirstMesh(object: THREE.Object3D): THREE.Mesh | null {
    if ((object as THREE.Mesh).isMesh) {
      return object as THREE.Mesh;
    }
    for (const child of object.children) {
      const mesh = extractFirstMesh(child);
      if (mesh) {
        return mesh;
      }
    }
    return null;
  }

  function normalizeGeometry(geometry: THREE.BufferGeometry) {
    sanitizeGeometryPositions(geometry);
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    const boundingBox = geometry.boundingBox;
    if (boundingBox) {
      const size = new THREE.Vector3();
      boundingBox.getSize(size);
      const maxDimension = Math.max(size.x, size.y, size.z);
      if (Number.isFinite(maxDimension) && maxDimension > 0) {
        const scale = 1 / maxDimension;
        geometry.scale(scale, scale, scale);
      }
    }
    geometry.center();
  }

  function buildVoxelizedGeometry(
    sourceGeometry: THREE.BufferGeometry,
    targetResolution = 28,
    maxVoxels = 3500,
  ) {
    const positionAttr = sourceGeometry.getAttribute('position');
    sourceGeometry.computeBoundingBox();
    const boundingBox = sourceGeometry.boundingBox;

    if (!positionAttr || !boundingBox) {
      return sourceGeometry.clone();
    }

    const size = new THREE.Vector3();
    boundingBox.getSize(size);
    const maxDimension = Math.max(size.x, size.y, size.z);
    if (!Number.isFinite(maxDimension) || maxDimension <= 0) {
      return sourceGeometry.clone();
    }

    const cellSize = maxDimension / targetResolution;
    const offset = boundingBox.min.clone();
    const dynamicBudget = Math.min(
      60000,
      Math.max(maxVoxels, Math.round(targetResolution * targetResolution * 2.4)),
    );
    let occupied = new Set<string>();

    const addOccupancy = (x: number, y: number, z: number) => {
      const ix = Math.floor((x - offset.x) / cellSize);
      const iy = Math.floor((y - offset.y) / cellSize);
      const iz = Math.floor((z - offset.z) / cellSize);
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
      const steps = Math.max(1, Math.ceil(length / (cellSize * 0.65)));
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
      if (area <= 0 || !Number.isFinite(area)) {
        return;
      }

      const targetSampleSpacing = cellSize * 0.75;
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

    const indexAttr = sourceGeometry.index;
    if (indexAttr) {
      for (let i = 0; i < indexAttr.count; i += 3) {
        const a = indexAttr.getX(i);
        const b = indexAttr.getX(i + 1);
        const c = indexAttr.getX(i + 2);

        const ax = positionAttr.getX(a);
        const ay = positionAttr.getY(a);
        const az = positionAttr.getZ(a);
        const bx = positionAttr.getX(b);
        const by = positionAttr.getY(b);
        const bz = positionAttr.getZ(b);
        const cx = positionAttr.getX(c);
        const cy = positionAttr.getY(c);
        const cz = positionAttr.getZ(c);

        addTriangleSamples(ax, ay, az, bx, by, bz, cx, cy, cz);
      }
    } else {
      for (let i = 0; i < positionAttr.count; i += 3) {
        const ax = positionAttr.getX(i);
        const ay = positionAttr.getY(i);
        const az = positionAttr.getZ(i);
        const bx = positionAttr.getX(i + 1);
        const by = positionAttr.getY(i + 1);
        const bz = positionAttr.getZ(i + 1);
        const cx = positionAttr.getX(i + 2);
        const cy = positionAttr.getY(i + 2);
        const cz = positionAttr.getZ(i + 2);

        addTriangleSamples(ax, ay, az, bx, by, bz, cx, cy, cz);
      }
    }

    if (occupied.size > dynamicBudget) {
      const keys = Array.from(occupied);
      const keepEvery = Math.ceil(keys.length / dynamicBudget);
      occupied = new Set(keys.filter((_, index) => index % keepEvery === 0));
    }

    const baseCube = new THREE.BoxGeometry(cellSize, cellSize, cellSize);
    const voxelGeometries: THREE.BufferGeometry[] = [];
    occupied.forEach((key) => {
      const [ix, iy, iz] = key.split(',').map((v) => parseInt(v, 10));
      const cube = baseCube.clone();
      cube.translate(
        offset.x + ix * cellSize + cellSize * 0.5,
        offset.y + iy * cellSize + cellSize * 0.5,
        offset.z + iz * cellSize + cellSize * 0.5,
      );
      voxelGeometries.push(cube);
    });
    baseCube.dispose();

    const merged = BufferGeometryUtils.mergeGeometries(voxelGeometries, false);
    voxelGeometries.forEach((geometry) => geometry.dispose());
    if (!merged) {
      return sourceGeometry.clone();
    }

    sanitizeGeometryPositions(merged);
    merged.computeVertexNormals();
    merged.computeBoundingSphere();
    merged.computeBoundingBox();

    return merged;
  }

  function getVoxelSizeForMesh(mesh: THREE.Mesh) {
    const storedSize = (mesh.userData.voxelSize as number | undefined) ?? 0;
    if (Number.isFinite(storedSize) && storedSize > 0) {
      return storedSize;
    }

    const geometry = mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined;
    const targetGeometry = geometry ?? mesh.geometry;
    targetGeometry.computeBoundingBox();
    const boundingBox = targetGeometry.boundingBox;

    if (!boundingBox) {
      return 0.05;
    }

    const size = new THREE.Vector3();
    boundingBox.getSize(size);
    const maxDimension = Math.max(size.x, size.y, size.z);
    if (!Number.isFinite(maxDimension) || maxDimension <= 0) {
      return 0.05;
    }

    const defaultResolution = 28;
    return maxDimension / defaultResolution;
  }

  function prepareCadGeometries(rawGeometry: THREE.BufferGeometry) {
    const sourceGeometry = rawGeometry.clone();
    sanitizeGeometryPositions(sourceGeometry);
    const unitScale = getSimulationUnitScale();
    if (Number.isFinite(unitScale) && unitScale > 0 && unitScale !== 1) {
      sourceGeometry.scale(unitScale, unitScale, unitScale);
    }
    sourceGeometry.computeVertexNormals();
    sourceGeometry.computeBoundingBox();
    sourceGeometry.computeBoundingSphere();

    const displayGeometry = sourceGeometry.clone();
    return { sourceGeometry, displayGeometry };
  }

  function buildStarGeometry() {
    const spikes = 5;
    const outerRadius = 0.5;
    const innerRadius = 0.225;
    const shape = new THREE.Shape();
    for (let i = 0; i < spikes * 2; i++) {
      const radius = i % 2 === 0 ? outerRadius : innerRadius;
      const angle = (i / (spikes * 2)) * Math.PI * 2;
      const x = Math.cos(angle) * radius;
      const y = Math.sin(angle) * radius;
      if (i === 0) {
        shape.moveTo(x, y);
      } else {
        shape.lineTo(x, y);
      }
    }
    shape.closePath();
    const geometry = new THREE.ExtrudeGeometry(shape, {
      depth: 1.0,
      bevelEnabled: false,
    });
    geometry.center();
    return geometry;
  }

  function buildStairsGeometry() {
    const steps = 6;
    const totalDepth = 1.0;
    const width = 1.0;
    const totalHeight = 1.0;
    const stepDepth = totalDepth / steps;
    const stepHeight = totalHeight / steps;
    const stepGeometries: THREE.BufferGeometry[] = [];

    for (let i = 0; i < steps; i++) {
      const geometry = new THREE.BoxGeometry(stepDepth, width, stepHeight);
      const offsetX = -totalDepth * 0.5 + stepDepth * (i + 0.5);
      const offsetZ = -totalHeight * 0.5 + stepHeight * (i + 0.5);
      geometry.translate(offsetX, 0, offsetZ);
      stepGeometries.push(geometry);
    }

    const merged = BufferGeometryUtils.mergeGeometries(stepGeometries, false);
    return merged ?? stepGeometries[0];
  }


  function buildGeometry(primitive: Primitive) {
    switch (primitive) {
      case 'sphere':
        return new THREE.SphereGeometry(0.5, 48, 32);
      case 'cylinder': {
        const geometry = new THREE.CylinderGeometry(0.5, 0.5, 1.0, 48);
        geometry.rotateX(Math.PI / 2);
        return geometry;
      }
      case 'icosphere':
        return new THREE.IcosahedronGeometry(0.5, 3);
      case 'cone': {
        const geometry = new THREE.ConeGeometry(0.5, 1.0, 48);
        geometry.rotateX(Math.PI / 2);
        return geometry;
      }
      case 'capsule': {
        const geometry = new THREE.CapsuleGeometry(0.25, 0.5, 4, 16);
        geometry.rotateX(Math.PI / 2);
        return geometry;
      }
      case 'torus':
        return new THREE.TorusGeometry(0.4, 0.1, 16, 48);
      case 'tube': {
        const geometry = new THREE.CylinderGeometry(0.5, 0.5, 1.0, 48, 1, false);
        geometry.rotateX(Math.PI / 2);
        return geometry;
      }
      case 'plane':
        return new THREE.BoxGeometry(1.0, 1.0, 0.02);
      case 'star':
        return buildStarGeometry();
      case 'stairs':
        return buildStairsGeometry();
      case 'mesh':
      case 'box':
      default:
        return new THREE.BoxGeometry(1.0, 1.0, 1.0);
    }
  }

  function addShape(primitiveOverride?: Primitive) {
    if (!primitiveSelect && !primitiveOverride) {
      return;
    }

    const primitive = primitiveOverride ?? (primitiveSelect?.value as Primitive) ?? 'box';
    if (primitiveSelect && primitiveSelect.value !== primitive) {
      primitiveSelect.value = primitive;
    }
    const geometry = buildGeometry(primitive);
    sanitizeGeometryPositions(geometry);
    const material = createMaterial();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    if (!geometry.boundingSphere) {
      geometry.computeBoundingSphere();
    }
    mesh.position.set(0, 0, 0);

    scene.add(mesh);

    const id = nextId++;
    const editorObject: EditorObject = {
      id,
      primitive,
      phase: 'fluid',
      name: buildDefaultName(primitive, id),
      rigidMotion: 'dynamic',
      initialVelocity: [0, 0, 0],
      visible: true,
      mesh,
    };
    applyPhaseColor(editorObject);
    objects.push(editorObject);
    selectObject(editorObject);
    notifySceneChanged();

    history.push(new AddObjectAction(
      buildSnapshot(editorObject),
      applyAddObject,
      applyRemoveObject
    ));
  }

  function closeHotkeyMenu() {
    if (!hotkeyAddMenu) {
      return;
    }
    hotkeyAddMenu.classList.remove('visible');
    hotkeyAddMenu.innerHTML = '';
  }

  function openHotkeyMenu() {
    if (!hotkeyAddMenu) {
      return;
    }
    hotkeyAddMenu.innerHTML = '';
    const menu = document.createElement('div');
    menu.className = 'hotkey-menu';
    quickAddOptions.forEach((option) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.primitive = option.primitive;
      button.setAttribute('role', 'menuitem');
      button.innerHTML = `${option.label}<span class="description">${option.description}</span>`;
      button.addEventListener('click', () => {
        addShape(option.primitive);
        closeHotkeyMenu();
      });
      menu.appendChild(button);
    });
    hotkeyAddMenu.appendChild(menu);
    hotkeyAddMenu.classList.add('visible');
    const rect = hotkeyAddMenu.getBoundingClientRect();
    const clampedX = Math.min(window.innerWidth - rect.width - 8, Math.max(8, pointerScreenPosition.x));
    const clampedY = Math.min(window.innerHeight - rect.height - 8, Math.max(8, pointerScreenPosition.y));
    hotkeyAddMenu.style.left = `${clampedX}px`;
    hotkeyAddMenu.style.top = `${clampedY}px`;
  }

  function addImportedGeometry(geometry: THREE.BufferGeometry, sourceName: string) {
    const { displayGeometry, sourceGeometry } = prepareCadGeometries(geometry);
    const material = createMaterial();
    const mesh = new THREE.Mesh(displayGeometry, material);
    mesh.userData.sourceGeometry = sourceGeometry;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.name = sourceName;

    scene.add(mesh);

    const id = nextId++;
    const editorObject: EditorObject = {
      id,
      primitive: 'mesh',
      phase: 'rigid',
      name: sourceName || buildDefaultName('mesh', id),
      rigidMotion: 'fixed',
      initialVelocity: [0, 0, 0],
      visible: true,
      mesh,
    };

    applyPhaseColor(editorObject);
    objects.push(editorObject);
    selectObject(editorObject);
    notifySceneChanged();

    history.push(new AddObjectAction(
      buildSnapshot(editorObject),
      applyAddObject,
      applyRemoveObject
    ));
  }

  function remeshCadPreview(targetObject?: EditorObject, options?: { voxelSize?: number }) {
    const object = targetObject ?? selectedObject;
    if (!object) {
      alert('Select an object to voxelize.');
      return;
    }

    const sourceGeometry =
      (object.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined)?.clone() ??
      object.mesh.geometry.clone();

    sourceGeometry.computeBoundingBox();
    const boundingBox = sourceGeometry.boundingBox;
    const bboxSize = new THREE.Vector3();
    const maxDimension = boundingBox
      ? Math.max(...boundingBox.getSize(bboxSize).toArray())
      : null;

    const defaultVoxelSize = getVoxelSizeForMesh(object.mesh);
    const requestedVoxelSize = options?.voxelSize;
    const effectiveVoxelSize = Number.isFinite(requestedVoxelSize) && requestedVoxelSize! > 0
      ? requestedVoxelSize!
      : defaultVoxelSize;

    const targetResolution =
      maxDimension && effectiveVoxelSize > 0
        ? Math.max(1, Math.round(maxDimension / effectiveVoxelSize))
        : 28;

    const remeshed = buildVoxelizedGeometry(sourceGeometry, targetResolution, 4000);
    if (!remeshed) {
      alert('Unable to remesh the selected CAD preview.');
      return;
    }

    const oldGeometry = object.mesh.geometry;
    const oldSourceGeometry = object.mesh.userData.sourceGeometry;

    object.mesh.geometry.dispose();
    object.mesh.geometry = remeshed;
    object.mesh.userData.sourceGeometry = sourceGeometry;
    object.mesh.userData.voxelSize = effectiveVoxelSize;
    object.mesh.geometry.computeBoundingSphere();
    object.mesh.geometry.computeBoundingBox();

    history.push(new GeometryChangeAction(
      'Voxelize Mesh',
      object.id,
      oldGeometry,
      remeshed,
      applyGeometry
    ));

    requestListRefresh();
    notifySceneChanged();
  }

  async function importCadFile(file: File) {
    const extension = file.name.toLowerCase().split('.').pop() ?? '';

    const parseGltf = async (arrayBuffer: ArrayBuffer) =>
      new Promise<THREE.BufferGeometry>((resolve, reject) => {
        const loader = new GLTFLoader();
        loader.parse(arrayBuffer, '', (gltf: any) => {
          const mesh = extractFirstMesh(gltf.scene);
          if (!mesh || !(mesh.geometry instanceof THREE.BufferGeometry)) {
            reject(new Error('No mesh geometry found in GLTF/GLB file'));
            return;
          }
          resolve(mesh.geometry.clone());
        }, reject);
      });

    const parseFbx = async (arrayBuffer: ArrayBuffer) => {
      const loader = new FBXLoader();
      const parsed = loader.parse(arrayBuffer, '');
      const mesh = extractFirstMesh(parsed);
      if (!mesh || !(mesh.geometry instanceof THREE.BufferGeometry)) {
        throw new Error('No mesh geometry found in FBX file');
      }
      return mesh.geometry.clone();
    };

    try {
      if (extension === 'obj') {
        const textContent = await file.text();
        const loader = new OBJLoader();
        const parsed = loader.parse(textContent);
        const mesh = extractFirstMesh(parsed);
        if (!mesh || !(mesh.geometry instanceof THREE.BufferGeometry)) {
          throw new Error('No mesh geometry found in OBJ file');
        }
        addImportedGeometry(mesh.geometry.clone(), file.name);
      } else if (extension === 'stl') {
        const arrayBuffer = await file.arrayBuffer();
        const loader = new STLLoader();
        const geometry = loader.parse(arrayBuffer);
        addImportedGeometry(geometry, file.name);
      } else if (extension === 'fbx') {
        const arrayBuffer = await file.arrayBuffer();
        const geometry = await parseFbx(arrayBuffer);
        addImportedGeometry(geometry, file.name);
      } else if (extension === 'ply') {
        const arrayBuffer = await file.arrayBuffer();
        const loader = new PLYLoader();
        const geometry = loader.parse(arrayBuffer);
        addImportedGeometry(geometry, file.name);
      } else if (extension === 'gltf' || extension === 'glb') {
        const arrayBuffer = await file.arrayBuffer();
        const geometry = await parseGltf(arrayBuffer);
        addImportedGeometry(geometry, file.name);
      } else if (extension === 'usd' || extension === 'usdz') {
        const arrayBuffer = await file.arrayBuffer();
        const loader = new USDZLoader();
        const group = await loader.parse(arrayBuffer);
        const mesh = extractFirstMesh(group);
        if (!mesh || !(mesh.geometry instanceof THREE.BufferGeometry)) {
          throw new Error('No mesh found in USDZ');
        }
        addImportedGeometry(mesh.geometry.clone(), file.name);
      } else if (extension === 'step' || extension === 'stp') {
        throw new Error('STEP files are not yet supported directly in the browser. Please convert to GLB, OBJ, or STL.');
      } else if (extension === 'abc') {
        alert('Alembic (.abc) is not yet supported. Please convert to GLB/GLTF, FBX, OBJ, STL, or PLY.');
      } else {
        alert(`Unsupported CAD format: ${extension}. Please choose an OBJ, STL, FBX, GLB/GLTF, USDZ, or PLY file.`);
      }
    } catch (error) {
      console.error('Failed to import CAD file', error);
      alert('Unable to import the selected CAD file. Please verify the file contents.');
    }
  }

  function toggleObjectVisibility(object: EditorObject, forceVisible?: boolean) {
    const nextVisible = forceVisible ?? !object.mesh.visible;
    object.mesh.visible = nextVisible;
    object.visible = nextVisible;
    if (selectedObject?.id === object.id) {
      if (nextVisible) {
        transformControls.attach(object.mesh);
      } else {
        transformControls.detach();
      }
      transformControls.visible = nextVisible;
    }
    updateSelectionVisuals();
    requestListRefresh();
    notifySceneChanged();
  }

  function duplicateSelection() {
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }
    const maxDimension = Math.max(
      0.2,
      ...targets.map((object) => Math.max(...getObjectSize(object), 0.2))
    );
    const offset = new THREE.Vector3(maxDimension * 0.15, maxDimension * 0.15, 0);
    const duplicates = targets.map((target) => buildDuplicateData(target, offset));
    const newObjects = duplicates.map((data) => addDuplicateObject(data));

    const actionLabel = targets.length > 1 ? 'Duplicate Objects' : 'Duplicate Object';
    history.push({
      label: actionLabel,
      undo: () => {
        duplicates.forEach((data) => {
          keyframes.delete(data.id);
          applyRemoveObject(data.id);
        });
      },
      redo: () => {
        duplicates.forEach((data) => addDuplicateObject(data));
        notifySceneChanged();
      },
    });

    if (newObjects.length > 0) {
      selectObject(newObjects[0], false);
      for (let i = 1; i < newObjects.length; i += 1) {
        selectObject(newObjects[i], true);
      }
    }
    notifySceneChanged();
  }

  function setSelectionOriginToCenterOfMass() {
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }

    const updates: Array<{
      id: number;
      beforeState: ReturnType<typeof getObjectTransformState>;
      afterState: ReturnType<typeof getObjectTransformState>;
      beforeGeometry: THREE.BufferGeometry;
      afterGeometry: THREE.BufferGeometry;
      beforeSourceGeometry?: THREE.BufferGeometry;
      afterSourceGeometry?: THREE.BufferGeometry;
    }> = [];

    targets.forEach((target) => {
      const geometryForCom =
        (target.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined) ??
        target.mesh.geometry;
      const centerLocal = getGeometryCenterOfMass(geometryForCom);
      if (!centerLocal) {
        return;
      }

      const beforeState = getObjectTransformState(target.id);
      const beforeGeometry = target.mesh.geometry.clone();
      const beforeSourceGeometry = (target.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined)?.clone();

      const afterGeometry = target.mesh.geometry.clone();
      afterGeometry.translate(-centerLocal.x, -centerLocal.y, -centerLocal.z);
      const afterSourceGeometry = (target.mesh.userData.sourceGeometry as THREE.BufferGeometry | undefined)?.clone();
      if (afterSourceGeometry) {
        afterSourceGeometry.translate(-centerLocal.x, -centerLocal.y, -centerLocal.z);
      }

      const offset = centerLocal.clone().multiply(target.mesh.scale).applyQuaternion(target.mesh.quaternion);
      target.mesh.position.add(offset);
      applyGeometry(target.id, afterGeometry);
      if (afterSourceGeometry) {
        target.mesh.userData.sourceGeometry = afterSourceGeometry;
      }

      const afterState = getObjectTransformState(target.id);
      updates.push({
        id: target.id,
        beforeState,
        afterState,
        beforeGeometry,
        afterGeometry,
        beforeSourceGeometry,
        afterSourceGeometry,
      });
    });

    if (updates.length === 0) {
      return;
    }

    const actionLabel = updates.length > 1 ? 'Center Origins (COM)' : 'Center Origin (COM)';
    history.push({
      label: actionLabel,
      undo: () => {
        updates.forEach((entry) => {
          applyGeometry(entry.id, entry.beforeGeometry.clone());
          if (entry.beforeSourceGeometry) {
            const object = objects.find((candidate) => candidate.id === entry.id);
            if (object) {
              object.mesh.userData.sourceGeometry = entry.beforeSourceGeometry.clone();
            }
          }
          applyTransformState(entry.id, entry.beforeState);
        });
        if (selectedObject) {
          transformControls.update();
        }
        updateSelectionVisuals();
      },
      redo: () => {
        updates.forEach((entry) => {
          applyGeometry(entry.id, entry.afterGeometry.clone());
          if (entry.afterSourceGeometry) {
            const object = objects.find((candidate) => candidate.id === entry.id);
            if (object) {
              object.mesh.userData.sourceGeometry = entry.afterSourceGeometry.clone();
            }
          }
          applyTransformState(entry.id, entry.afterState);
        });
        if (selectedObject) {
          transformControls.update();
        }
        updateSelectionVisuals();
      },
    });

    notifySceneChanged();
  }

  function removeObject(object: EditorObject) {
    const index = objects.findIndex((candidate) => candidate.id === object.id);
    if (index === -1) {
      return;
    }
    if (keyboardTransform) {
      finishKeyboardTransform(true);
    }
    endDirectDrag();
    objects.splice(index, 1);
    scene.remove(object.mesh);
    object.mesh.geometry.dispose();
    if (Array.isArray(object.mesh.material)) {
      object.mesh.material.forEach((mat: THREE.Material) => mat.dispose());
    } else {
      (object.mesh.material as THREE.Material).dispose();
    }
    selectedObjects.delete(object.id);
    if (selectedObject && selectedObject.id === object.id) {
      selectedObject = null;
    }
    refreshPrimarySelection();
    if (selectedObject && selectedObjects.size === 1) {
      transformControls.attach(selectedObject.mesh);
      transformControls.visible = selectedObject.mesh.visible;
    } else {
      transformControls.detach();
      transformControls.visible = false;
    }
    updateSelectionVisuals();
    requestListRefresh();
    keyframes.delete(object.id);
    refreshKeyframeHighlightState(getCurrentFrameIndex());
    notifySceneChanged();

    history.push(new RemoveObjectAction(
      buildSnapshot(object),
      applyAddObject,
      applyRemoveObject
    ));
  }

  addButton?.addEventListener('click', (event) => {
    event.preventDefault();
    addShape();
    closeHotkeyMenu();
  });

  importCadButton?.addEventListener('click', (event) => {
    event.preventDefault();
    cadFileInput?.click();
  });

  cadFileInput?.addEventListener('change', (event) => {
    const target = event.target as HTMLInputElement;
    if (target.files) {
      for (let i = 0; i < target.files.length; i++) {
        importCadFile(target.files[i]);
      }
    }
    target.value = '';
  });


  const presetFiles = (import.meta as any).glob('./preset_scenes/**/initial_condition.json', { query: '?url', import: 'default', eager: true });
  const objectFiles = (import.meta as any).glob('./preset_scenes/**/(*.obj|*.ply|*.stl|*.glb|*.gltf)', { query: '?url', import: 'default', eager: true });

  interface LoadedPreset {
    id: string;
    label: string;
    description: string;
    jsonUrl: string;
    basePath: string;
  }

  let loadedPresets: LoadedPreset[] = [];

  async function loadPresetDefinitions() {
    loadedPresets = [];
    if (!presetSelect) return;

    presetSelect.innerHTML = '<option value="" disabled selected>Select a preset...</option>';

    for (const path in presetFiles) {
      const parts = path.split('/');
      const folderName = parts[parts.length - 2];
      const jsonUrl = presetFiles[path];

      const presetId = folderName.toLowerCase().replace(/\s+/g, '-');

      const preset: LoadedPreset = {
        id: presetId,
        label: folderName.charAt(0).toUpperCase() + folderName.slice(1),
        description: `Load scene from ${folderName}`,
        jsonUrl: jsonUrl,
        basePath: path.substring(0, path.lastIndexOf('/') + 1)
      };

      loadedPresets.push(preset);

      const option = document.createElement('option');
      option.value = presetId;
      option.textContent = preset.label;
      presetSelect.appendChild(option);
    }
  }

  async function loadObjectFromUrl(url: string, filename: string): Promise<THREE.Object3D | null> {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to fetch ${url}`);
      const blob = await response.blob();
      const file = new File([blob], filename, { type: blob.type });

      const text = await file.text();
      const loader = new OBJLoader();
      const group = loader.parse(text);
      return group;
    } catch (e) {
      console.error(`Failed to load object ${filename}:`, e);
      return null;
    }
  }

  async function applySelectedPreset() {
    if (!presetSelect) return;
    const presetId = presetSelect.value;
    const preset = loadedPresets.find(p => p.id === presetId);
    if (!preset) return;

    if (presetDescription) {
      presetDescription.textContent = "Loading...";
    }

    try {
      const response = await fetch(preset.jsonUrl);
      if (!response.ok) throw new Error("Failed to load preset JSON");
      const data = await response.json();

      clearAllObjects();

      const domainData = data["Domain"];
      let translationVector = [0, 0, 0];
      if (domainData) {
        translationVector = domainData["translation_vector"] || [0, 0, 0];
        const [width, height, depth] = domainData["domainEnd"] || [0, 0, 0];
        const size: Vec3Tuple = [width, height, depth];

        const center: Vec3Tuple = domainData["rigid_rest_cm"]
          ? [
            domainData["rigid_rest_cm"][0] - translationVector[0],
            domainData["rigid_rest_cm"][1] - translationVector[1],
            domainData["rigid_rest_cm"][2] - translationVector[2]
          ]
          : [
            (width * 0.5) - translationVector[0],
            (height * 0.5) - translationVector[1],
            (depth * 0.5) - translationVector[2]
          ];

        const domainDescriptor: SceneDomainDescriptor = { size, center };
        const domainSnapshot = createDomainSnapshot(domainDescriptor);
        addSnapshotToScene(domainSnapshot);
      } else {
        seedDefaultDomain();
      }

      const processObjectList = async (list: any[], phase: ScenePhase) => {
        for (const objData of list) {
          const geoFileName = objData["geometryFile"];
          if (!geoFileName) continue;

          const fileKey = preset.basePath + geoFileName;
          const fileUrl = objectFiles[fileKey];

          if (!fileUrl) {
            console.warn(`Could not find file URL for ${fileKey}`);
            continue;
          }

          const group = await loadObjectFromUrl(fileUrl, geoFileName);
          if (!group) continue;

          let mesh: THREE.Mesh | null = null;
          group.traverse((child: THREE.Object3D) => {
            if (child instanceof THREE.Mesh) mesh = child;
          });
          if (!mesh) continue;

          mesh.geometry.center();
          const material = createMaterial();
          mesh.material = material;

          const name = objData["blenderName"] ? objData["blenderName"].replace(/^DF\./, '') : geoFileName.replace(/\.obj$/, '');

          const rest_cm = objData["rigid_rest_cm"] || objData["keyframed_rest_cm"] || [0, 0, 0];
          const rotation_deg = objData["rigid_rest_rotation_degrees"] || objData["keyframed_rest_rotation_degrees"] || [0, 0, 0];
          const scale = objData["rigid_rest_scale"] || objData["keyframed_rest_scale"] || [1, 1, 1];

          mesh.position.set(
            rest_cm[0] - translationVector[0],
            rest_cm[1] - translationVector[1],
            rest_cm[2] - translationVector[2]
          );
          mesh.rotation.set(
            THREE.MathUtils.degToRad(rotation_deg[0]),
            THREE.MathUtils.degToRad(rotation_deg[1]),
            THREE.MathUtils.degToRad(rotation_deg[2])
          );
          mesh.scale.set(scale[0], scale[1], scale[2]);

          const id = nextId++;
          const editorObject: EditorObject = {
            id,
            primitive: 'mesh',
            phase: phase,
            name: name,
            rigidMotion: objData["isDynamic"] ? 'dynamic' : 'fixed',
            visible: true,
            mesh,
            isInlet: !!objData["isInlet"],
            inletVelocity: objData["velocity"] || DEFAULT_INLET_VELOCITY,
            initialVelocity: objData["velocity"] || [0.0, 0.0, 0.0],
          };

          if (phase === 'rigid' && objData["density"]) {
            editorObject.mesh.userData.rigidDensity = objData["density"];
          }

          applyPhaseColor(editorObject);
          scene.add(mesh);
          objects.push(editorObject);

          if (objData["keyframes"] && Array.isArray(objData["keyframes"])) {
            const tracks: KeyframeTrackSet = { position: [], rotation: [] };
            for (const kf of objData["keyframes"]) {
              const f = kf.frame;
              const loc = kf.location;
              const rot = kf.rotation_degrees;
              tracks.position.push({
                frame: f,
                value: [loc[0] - translationVector[0], loc[1] - translationVector[1], loc[2] - translationVector[2]]
              });
              tracks.rotation.push({
                frame: f,
                value: [THREE.MathUtils.degToRad(rot[0]), THREE.MathUtils.degToRad(rot[1]), THREE.MathUtils.degToRad(rot[2])]
              });
            }
            keyframes.set(editorObject.id, tracks);
          }
        }
      };

      if (data["FluidBlocks"]) await processObjectList(data["FluidBlocks"], 'fluid');
      if (data["RigidBodies"]) await processObjectList(data["RigidBodies"], 'rigid');
      if (data["KeyframedObstacles"]) await processObjectList(data["KeyframedObstacles"], 'rigid');
      if (data["GrainObjects"]) await processObjectList(data["GrainObjects"], 'dem');
      if (data["OutletObjects"]) await processObjectList(data["OutletObjects"], 'outlet');
      if (data["InletObjects"]) {
        for (const obj of data["InletObjects"]) {
          const phase = obj.isFluid ? 'fluid' : 'dem';
          await processObjectList([obj], phase);
        }
      }

      applyMeshSettingsFromData(data["MeshSettings"]);
      refreshDomainOverlayVisibility();
      requestListRefresh();
      notifySceneChanged();
      applyKeyframesAtFrame(getCurrentFrameIndex(), false);
      refreshKeyframeHighlightState(getCurrentFrameIndex());
      options.onPresetLoaded?.(data);
      if (presetDescription) presetDescription.textContent = preset.description;

    } catch (e) {
      console.error("Error loading preset:", e);
      if (presetDescription) presetDescription.textContent = "Error loading preset.";
    }
  }

  const updatePresetDescription = () => {
    if (!presetSelect || !presetDescription) {
      return;
    }
    const presetId = presetSelect.value;
    const preset = loadedPresets.find(p => p.id === presetId);
    presetDescription.textContent = preset ? preset.description : 'Select a preset to preview.';
  };

  presetSelect?.addEventListener('change', updatePresetDescription);
  applyPresetButton?.addEventListener('click', (event) => {
    event.preventDefault();
    applySelectedPreset();
  });

  loadPresetDefinitions();


  function disposeObject(object: EditorObject) {
    invalidateClothSimulation(object.id);
    scene.remove(object.mesh);
    object.mesh.geometry.dispose();
    if (Array.isArray(object.mesh.material)) {
      object.mesh.material.forEach((mat: THREE.Material) => mat.dispose());
    } else {
      (object.mesh.material as THREE.Material).dispose();
    }
  }

  function clearAllObjects() {
    for (const object of objects) {
      disposeObject(object);
    }
    objects.length = 0;
    selectedObject = null;
    selectedObjects.clear();
    rotationTracker.clear();
    setEditMode(false);
    transformControls.detach();
    transformControls.visible = false;
    nextId = 1;
    keyframes.clear();
    refreshKeyframeHighlightState(getCurrentFrameIndex());
    history.clear();
  }

  function addSnapshotToScene(snapshot: SceneShapeSnapshot) {
    const geometry = buildGeometry(snapshot.primitive);
    const material = createMaterial();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const defaultBounds = { min: [-0.5, -0.5, -0.5] as Vec3Tuple, max: [0.5, 0.5, 0.5] as Vec3Tuple };
    const bounds = snapshot.bounds ?? defaultBounds;
    const boundsMin = sanitizeVec3(bounds.min as Vec3Tuple, defaultBounds.min);
    const boundsMax = sanitizeVec3(bounds.max as Vec3Tuple, defaultBounds.max);

    const dimensions: Vec3Tuple = [
      Math.max(0.01, boundsMax[0] - boundsMin[0]),
      Math.max(0.01, boundsMax[1] - boundsMin[1]),
      Math.max(0.01, boundsMax[2] - boundsMin[2]),
    ];

    const defaultPosition: Vec3Tuple = [
      (boundsMin[0] + boundsMax[0]) * 0.5,
      (boundsMin[1] + boundsMax[1]) * 0.5,
      (boundsMin[2] + boundsMax[2]) * 0.5,
    ];
    const position = sanitizeVec3(snapshot.position, defaultPosition);
    const rotation = sanitizeVec3(snapshot.rotation as Vec3Tuple | undefined, [0, 0, 0]);

    const baseScale = snapshot.primitive === 'sphere' ? 1.0 : 1.0;
    mesh.scale.set(
      dimensions[0] / baseScale,
      dimensions[1] / baseScale,
      dimensions[2] / baseScale,
    );

    const radius = snapshot.radius ?? Math.max(...dimensions) * 0.5;
    if (snapshot.primitive === 'sphere') {
      const targetDiameter = Math.max(0.01, radius * 2);
      const sphereScale = targetDiameter / baseScale;
      mesh.scale.set(sphereScale, sphereScale, sphereScale);
    }

    mesh.position.set(position[0], position[1], position[2]);
    mesh.rotation.set(rotation[0], rotation[1], rotation[2]);
    const isVisible = snapshot.visible ?? true;
    mesh.visible = isVisible;
    scene.add(mesh);

    const id = snapshot.id ?? nextId++;
    const editorObject: EditorObject = {
      id,
      primitive: snapshot.primitive,
      phase: snapshot.phase,
      name: snapshot.name ?? (snapshot.phase === 'domain'
        ? 'Domain'
        : buildDefaultName(snapshot.primitive, id)),
      isInlet: snapshot.isInlet ?? false,
      inletVelocity: sanitizeVec3(snapshot.inletVelocity as Vec3Tuple | undefined, DEFAULT_INLET_VELOCITY),
      initialVelocity: sanitizeVec3(snapshot.initialVelocity as Vec3Tuple | undefined, [0, 0, 0]),
      rigidMotion: snapshot.rigidMotion ?? (snapshot.phase === 'rigid' ? 'dynamic' : undefined),
      visible: isVisible,
      clothSettings: snapshot.cloth
        ? {
          pinnedVertexIndices: snapshot.cloth.pinnedVertexIndices ?? [],
          massPerVertex: snapshot.cloth.massPerVertex,
          stretchCompliance: snapshot.cloth.stretchCompliance,
          bendingCompliance: snapshot.cloth.bendingCompliance,
          stretchRelaxation: snapshot.cloth.stretchRelaxation,
          bendingRelaxation: snapshot.cloth.bendingRelaxation,
          fluidContactCompliance: snapshot.cloth.fluidContactCompliance,
          volumeCompliance: snapshot.cloth.volumeCompliance ?? DEFAULT_CLOTH_SETTINGS.volumeCompliance,
          pressure: snapshot.cloth.pressure ?? DEFAULT_CLOTH_SETTINGS.pressure,
          internalGasDensity: snapshot.cloth.internalGasDensity ?? DEFAULT_CLOTH_SETTINGS.internalGasDensity,
          ambientGasDensity: snapshot.cloth.ambientGasDensity ?? DEFAULT_CLOTH_SETTINGS.ambientGasDensity,
          angularDamping: snapshot.cloth.angularDamping ?? DEFAULT_CLOTH_SETTINGS.angularDamping,
        }
        : undefined,
      mesh,
    };

    nextId = Math.max(nextId, editorObject.id + 1);
    resetRotationTrack(editorObject);
    applyPhaseColor(editorObject);
    if (snapshot.keyframes) {
      const tracks = ensureKeyframeTracks(editorObject.id);
      tracks.position = snapshot.keyframes.position?.map((entry) => ({
        frame: entry.frame,
        value: sanitizeVec3(entry.value as Vec3Tuple, [0, 0, 0]),
      })) ?? [];
      tracks.rotation = snapshot.keyframes.rotation?.map((entry) => ({
        frame: entry.frame,
        value: sanitizeVec3(entry.value as Vec3Tuple, [0, 0, 0]),
      })) ?? [];
    }
    objects.push(editorObject);
  }

  const transformControls = new TransformControls(camera, canvas);
  const isTransformControlsObject3D = transformControls.isObject3D === true;
  if (!isTransformControlsObject3D) {
    console.warn('TransformControls is not an Object3D. Check Three.js module resolution/dedupe.');
  }
  transformControls.setMode('translate');
  transformControls.setSize(0.9);
  transformControls.setSpace('world');
  if ('setRotationSpace' in transformControls) {
    transformControls.setRotationSpace('world');
  } else {
    (transformControls as unknown as { rotationSpace?: string }).rotationSpace = 'world';
  }
  function updateInteractionLocks() {
    const keyboardActive = Boolean(keyboardTransform);
    const vertexDragging = Boolean(vertexDragHandle);
    controls.enabled = !transformDragging && !isDirectDragging && !keyboardActive && !vertexDragging;
  }
  transformControls.addEventListener('dragging-changed', (event: any) => {
    transformDragging = event.value;
    updateInteractionLocks();

    if (event.value) {
      const targets = getSelectionTargets();
      if (targets.length > 0) {
        dragStartTransformState = new Map(targets.map(t => [t.id, getObjectTransformState(t.id)]));
      }
    } else {
      if (dragStartTransformState) {
        const targets = getSelectionTargets();
        targets.forEach(target => {
          const before = dragStartTransformState?.get(target.id);
          if (before) {
            const after = getObjectTransformState(target.id);
            const changed =
              before.position.some((v, i) => Math.abs(v - after.position[i]) > 1e-5) ||
              before.rotation.some((v, i) => Math.abs(v - after.rotation[i]) > 1e-5) ||
              before.scale.some((v, i) => Math.abs(v - after.scale[i]) > 1e-5);

            if (changed) {
              history.push(new TransformAction(target.id, before, after, applyTransformState));
            }
          }
        });
        dragStartTransformState = null;
      }
    }
  });
  transformControls.addEventListener('objectChange', () => {
    const mode = 'getMode' in transformControls ? transformControls.getMode() : (transformControls as unknown as { mode?: string }).mode;
    if (pivotPoint === 'world') {
      const targets = getSelectionTargets();
      targets.forEach(target => {
        target.mesh.applyMatrix4(pivotObject.matrixWorld);
        updateRotationTrack(target);
      });
      pivotObject.position.set(0, 0, 0);
      pivotObject.rotation.set(0, 0, 0);
      pivotObject.scale.set(1, 1, 1);
      pivotObject.updateMatrixWorld(true);
    }

    if (selectedObject && mode === 'rotate') {
      updateRotationTrack(selectedObject);
    }
    if (selectedObject && !isFiniteVector(selectedObject.mesh.position)) {
      selectedObject.mesh.position.set(0, 0, 0);
      transformControls.update();
    }
    notifySceneChanged();
  });
  if (isTransformControlsObject3D) {
    scene.add(transformControls);
  }

  const axisIndices: Record<AxisKey, number> = { x: 0, y: 1, z: 2 };
  const axisVectors: Record<AxisKey, THREE.Vector3> = {
    x: new THREE.Vector3(1, 0, 0),
    y: new THREE.Vector3(0, 1, 0),
    z: new THREE.Vector3(0, 0, 1),
  };
  const rotationDelta = new THREE.Quaternion();
  const axisScreenDirection = new THREE.Vector2();
  const axisProjectStart = new THREE.Vector3();
  const axisProjectEnd = new THREE.Vector3();

  const getAxisScreenDirection = (axis: AxisKey, center: THREE.Vector3, rect: DOMRect, out: THREE.Vector2) => {
    axisProjectStart.copy(center).project(camera);
    axisProjectEnd.copy(center).add(axisVectors[axis]).project(camera);
    const startX = (axisProjectStart.x * 0.5 + 0.5) * rect.width;
    const startY = (-axisProjectStart.y * 0.5 + 0.5) * rect.height;
    const endX = (axisProjectEnd.x * 0.5 + 0.5) * rect.width;
    const endY = (-axisProjectEnd.y * 0.5 + 0.5) * rect.height;
    out.set(endX - startX, endY - startY);
    if (out.lengthSq() < 1e-6) {
      return false;
    }
    out.normalize();
    return true;
  };

  const handleKeyboardPointerMove = (event: PointerEvent) => {
    if (!keyboardTransform || getSelectionTargets().length === 0) {
      return;
    }
    if (!keyboardTransform.startPointer) {
      keyboardTransform.startPointer = { x: event.clientX, y: event.clientY };
      if (keyboardTransform.mode === 'translate' && keyboardTransform.axis === 'screen') {
        const rect = canvas!.getBoundingClientRect();
        pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        if (keyboardTransform.dragPlane && raycaster.ray.intersectPlane(keyboardTransform.dragPlane, dragIntersection)) {
          keyboardTransform.startPlaneIntersection = dragIntersection.clone();
        }
      }
      return;
    }
    if (keyboardTransform.mode === 'translate' && keyboardTransform.axis === 'screen') {
      const rect = canvas!.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      if (!keyboardTransform.dragPlane || !raycaster.ray.intersectPlane(keyboardTransform.dragPlane, dragIntersection)) {
        return;
      }
      if (!keyboardTransform.startPlaneIntersection) {
        keyboardTransform.startPlaneIntersection = dragIntersection.clone();
        return;
      }
      const delta = dragIntersection.clone().sub(keyboardTransform.startPlaneIntersection);
      applyKeyboardTransformVector(delta);
      return;
    }
    const dx = event.clientX - keyboardTransform.startPointer.x;
    const dy = event.clientY - keyboardTransform.startPointer.y;
    const scale = keyboardTransform.mode === 'translate'
      ? 0.01
      : keyboardTransform.mode === 'scale'
        ? 0.005
        : 0.01;
    let movement = (dx - dy) * scale;
    if (
      (keyboardTransform.mode === 'translate' || keyboardTransform.mode === 'scale') &&
      (keyboardTransform.axis === 'x' || keyboardTransform.axis === 'y' || keyboardTransform.axis === 'z')
    ) {
      const rect = canvas!.getBoundingClientRect();
      if (getAxisScreenDirection(keyboardTransform.axis, keyboardTransform.startCenter, rect, axisScreenDirection)) {
        const projected = dx * axisScreenDirection.x + dy * axisScreenDirection.y;
        movement = projected * scale;
      }
    }
    applyKeyboardTransformDelta(movement);
  };

  function applyKeyboardTransformDelta(delta: number) {
    const kt = keyboardTransform;
    if (!kt) {
      return;
    }
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }
    if (kt.mode === 'translate') {
      const axis = kt.axis;
      if (axis === 'x' || axis === 'y' || axis === 'z') {
        const axisIndex = axisIndices[axis];
        targets.forEach((target) => {
          const base = kt.startPositions.get(target.id);
          if (!base) {
            return;
          }
          target.mesh.position.setComponent(axisIndex, base.getComponent(axisIndex) + delta);
        });
      }
    } else if (kt.mode === 'scale') {
      const factor = Math.max(0.001, 1 + delta);
      targets.forEach((target) => {
        const baseScale = kt.startScales.get(target.id);
        const basePos = kt.startPositions.get(target.id);
        if (!baseScale || !basePos) {
          return;
        }
        if (kt.axis === 'uniform') {
          target.mesh.scale.set(
            Math.max(0.001, baseScale.x * factor),
            Math.max(0.001, baseScale.y * factor),
            Math.max(0.001, baseScale.z * factor)
          );
          if (pivotPoint === 'world') {
            target.mesh.position.copy(basePos).multiplyScalar(factor);
          }
        } else if (kt.axis.startsWith('exclude')) {
          const excluded = kt.axis.replace('exclude', '').toLowerCase() as AxisKey;
          (['x', 'y', 'z'] as AxisKey[]).forEach((axis) => {
            if (axis === excluded) {
              return;
            }
            const axisIndex = axisIndices[axis];
            const startValue = baseScale.getComponent(axisIndex);
            target.mesh.scale.setComponent(axisIndex, Math.max(0.001, startValue * factor));
            if (pivotPoint === 'world') {
              target.mesh.position.setComponent(axisIndex, basePos.getComponent(axisIndex) * factor);
            }
          });
        } else {
          const axis = kt.axis;
          if (axis === 'x' || axis === 'y' || axis === 'z') {
            const axisIndex = axisIndices[axis];
            const startValue = baseScale.getComponent(axisIndex);
            target.mesh.scale.setComponent(axisIndex, Math.max(0.001, startValue * factor));
            if (pivotPoint === 'world') {
              target.mesh.position.setComponent(axisIndex, basePos.getComponent(axisIndex) * factor);
            }
          }
        }
      });
    } else {
      const axis = kt.axis;
      if (axis === 'x' || axis === 'y' || axis === 'z') {
        const axisVec = axisVectors[axis];
        if (pivotPoint === 'world') {
          pivotObject.position.set(0, 0, 0);
          pivotObject.rotation.set(0, 0, 0);
          pivotObject.scale.set(1, 1, 1);
          pivotObject.updateMatrixWorld(true);

          pivotObject.rotateOnWorldAxis(axisVec, delta);
          pivotObject.updateMatrixWorld(true);

          targets.forEach((target) => {
            const basePos = kt.startPositions.get(target.id);
            const baseQuat = kt.startQuaternions.get(target.id);
            if (!basePos || !baseQuat) return;

            target.mesh.position.copy(basePos).applyMatrix4(pivotObject.matrixWorld);
            target.mesh.quaternion.copy(baseQuat).premultiply(pivotObject.quaternion);
            target.mesh.rotation.setFromQuaternion(target.mesh.quaternion);
            updateRotationTrack(target);
          });
        } else {
          rotationDelta.setFromAxisAngle(axisVec, delta);
          targets.forEach((target) => {
            const baseQuaternion = kt.startQuaternions.get(target.id);
            if (!baseQuaternion) {
              return;
            }
            target.mesh.quaternion.copy(rotationDelta).multiply(baseQuaternion);
            target.mesh.rotation.setFromQuaternion(target.mesh.quaternion);
            updateRotationTrack(target);
          });
        }
      }
    }
    transformControls.update();
    notifySceneChanged();
  }

  function applyKeyboardTransformVector(delta: THREE.Vector3) {
    const kt = keyboardTransform;
    if (!kt) {
      return;
    }
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }
    targets.forEach((target) => {
      const base = kt.startPositions.get(target.id);
      if (!base) {
        return;
      }
      target.mesh.position.copy(base).add(delta);
    });
    transformControls.update();
    notifySceneChanged();
  }

  function beginKeyboardTransform(mode: 'translate' | 'scale' | 'rotate', axis: TransformAxis) {
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }
    if (keyboardTransform) {
      finishKeyboardTransform(true);
    }
    const startCenter = new THREE.Vector3();
    targets.forEach((target) => {
      startCenter.add(target.mesh.position);
    });
    startCenter.multiplyScalar(1 / targets.length);
    const dragPlane = mode === 'translate' && axis === 'screen'
      ? new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(cameraDirection).normalize(), startCenter)
      : null;
    keyboardTransform = {
      mode,
      axis,
      startPointer: null,
      startCenter,
      dragPlane,
      startPlaneIntersection: null,
      startPositions: new Map(targets.map((target) => [target.id, target.mesh.position.clone()])),
      startScales: new Map(targets.map((target) => [target.id, target.mesh.scale.clone()])),
      startQuaternions: new Map(targets.map((target) => [target.id, target.mesh.quaternion.clone()])),
    };
    dragStartTransformState = new Map(targets.map(t => [t.id, getObjectTransformState(t.id)]));
    pendingHotkey = null;
    transformControls.enabled = false;
    updateInteractionLocks();
    window.addEventListener('pointermove', handleKeyboardPointerMove);
  }

  function startPendingAxis(axis: AxisKey) {
    if (!pendingHotkey) {
      return;
    }
    beginKeyboardTransform(pendingHotkey, axis);
  }

  function setKeyboardAxis(axis: TransformAxis) {
    if (!keyboardTransform) {
      return;
    }
    const targets = getSelectionTargets();
    if (targets.length === 0) {
      return;
    }
    const kt = keyboardTransform;
    if (!kt) {
      return;
    }
    kt.axis = axis;
    kt.startPointer = null;
    kt.startPlaneIntersection = null;
    kt.dragPlane = kt.mode === 'translate' && kt.axis === 'screen'
      ? new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(cameraDirection).normalize(), kt.startCenter)
      : null;
    targets.forEach((target) => {
      const startPosition = kt.startPositions.get(target.id);
      const startScale = kt.startScales.get(target.id);
      const startQuaternion = kt.startQuaternions.get(target.id);
      if (startPosition) {
        target.mesh.position.copy(startPosition);
      }
      if (startScale) {
        target.mesh.scale.copy(startScale);
      }
      if (startQuaternion) {
        target.mesh.quaternion.copy(startQuaternion);
        target.mesh.rotation.setFromQuaternion(target.mesh.quaternion);
      }
    });
    if (selectedObject) {
      anchorRotationTrack(selectedObject);
    }
    transformControls.update();
    notifySceneChanged();
  }

  function finishKeyboardTransform(commit: boolean) {
    if (!keyboardTransform) {
      pendingHotkey = null;
      return;
    }
    window.removeEventListener('pointermove', handleKeyboardPointerMove);
    transformControls.enabled = true;
    if (!commit) {
      const targets = getSelectionTargets();
      const kt = keyboardTransform;
      if (!kt) return;
      targets.forEach((target) => {
        const startPosition = kt.startPositions.get(target.id);
        const startScale = kt.startScales.get(target.id);
        const startQuaternion = kt.startQuaternions.get(target.id);
        if (startPosition) {
          target.mesh.position.copy(startPosition);
        }
        if (startScale) {
          target.mesh.scale.copy(startScale);
        }
        if (startQuaternion) {
          target.mesh.quaternion.copy(startQuaternion);
          target.mesh.rotation.setFromQuaternion(target.mesh.quaternion);
        }
      });
      if (selectedObject) {
        anchorRotationTrack(selectedObject);
      }
      transformControls.update();
      notifySceneChanged();

      if (commit && dragStartTransformState) {
        const targets = getSelectionTargets();
        targets.forEach(target => {
          const before = dragStartTransformState?.get(target.id);
          if (before) {
            const after = getObjectTransformState(target.id);
            const changed =
              before.position.some((v, i) => Math.abs(v - after.position[i]) > 1e-5) ||
              before.rotation.some((v, i) => Math.abs(v - after.rotation[i]) > 1e-5) ||
              before.scale.some((v, i) => Math.abs(v - after.scale[i]) > 1e-5);

            if (changed) {
              history.push(new TransformAction(target.id, before, after, applyTransformState));
            }
          }
        });
      }
      dragStartTransformState = null;
    }
    keyboardTransform = null;
    pendingHotkey = null;
    updateInteractionLocks();
  }

  const raycaster = new THREE.Raycaster();
  raycaster.params.Line.threshold = 0.05;
  const pointer = new THREE.Vector2();
  const boxSelectStart = new THREE.Vector2();
  const boxSelectCurrent = new THREE.Vector2();
  let boxSelectPointerId: number | null = null;
  let isBoxSelecting = false;
  let boxSelectActive = false;
  let boxSelectAdditive = false;

  const updateSelectionBox = () => {
    if (!selectionBox || !viewportArea) {
      return;
    }
    const rect = viewportArea.getBoundingClientRect();
    const left = Math.min(boxSelectStart.x, boxSelectCurrent.x) - rect.left;
    const top = Math.min(boxSelectStart.y, boxSelectCurrent.y) - rect.top;
    const width = Math.abs(boxSelectStart.x - boxSelectCurrent.x);
    const height = Math.abs(boxSelectStart.y - boxSelectCurrent.y);
    selectionBox.style.left = `${left}px`;
    selectionBox.style.top = `${top}px`;
    selectionBox.style.width = `${width}px`;
    selectionBox.style.height = `${height}px`;
  };

  const hideSelectionBox = () => {
    if (selectionBox) {
      selectionBox.style.display = 'none';
    }
  };

  const showSelectionBox = () => {
    if (selectionBox) {
      selectionBox.style.display = 'block';
    }
  };

  const cancelPointerInteractions = (event?: PointerEvent) => {
    if (isBoxSelecting) {
      isBoxSelecting = false;
      boxSelectActive = false;
      hideSelectionBox();
      if (boxSelectPointerId !== null && canvas) {
        try {
          canvas.releasePointerCapture(boxSelectPointerId);
        } catch (error) {
        }
      }
      boxSelectPointerId = null;
      controls.enabled = true;
    }
    if (!event || (directDragPointerId !== null && event.pointerId === directDragPointerId)) {
      endDirectDrag();
    }
    if (!event || (vertexDragPointerId !== null && event.pointerId === vertexDragPointerId)) {
      resetVertexDragState();
    }
    updateInteractionLocks();
  };

  const applySelectionSet = (nextSelection: Set<number>, desiredPrimary: EditorObject | null = selectedObject) => {
    if (keyboardTransform) {
      finishKeyboardTransform(true);
    }
    pendingHotkey = null;
    const isSameSelection = nextSelection.size === selectedObjects.size
      && Array.from(nextSelection).every((id) => selectedObjects.has(id));
    const primaryCandidate = desiredPrimary && nextSelection.has(desiredPrimary.id) ? desiredPrimary : null;
    if (isSameSelection && selectedObject === primaryCandidate) {
      return;
    }
    selectedObjects = nextSelection;
    clearVertexSelection();
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
    endDirectDrag();
    selectedObject = primaryCandidate;
    selectedObject = refreshPrimarySelection();
    setActiveKeyframeFrame(null);
    setActiveKeyframeFrame(null);
    const selectionCount = selectedObjects.size;
    if (!selectedObject || selectionCount !== 1) {
      transformControls.detach();
      transformControls.visible = false;
      if (editMode) {
        setEditMode(false);
      }
    } else {
      if (pivotPoint === 'world') {
        pivotObject.position.set(0, 0, 0);
        pivotObject.rotation.set(0, 0, 0);
        pivotObject.scale.set(1, 1, 1);
        pivotObject.updateMatrixWorld(true);

        transformControls.attach(pivotObject);
      } else {
        transformControls.attach(selectedObject.mesh);
      }
      transformControls.visible = selectedObject.mesh.visible;
    }
    if (editMode) {
      rebuildEditHelpers();
    } else {
      clearEditHelpers();
    }
    updateSelectionVisuals();
    updateListView();
    refreshKeyframeHighlightState(getCurrentFrameIndex());
  };

  function resetVertexDragState() {
    vertexDragHandle = null;
    vertexDragPointerId = null;
    vertexDragAxis = null;
    vertexDragStartPosition.set(0, 0, 0);
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
  }

  function endDirectDrag() {
    if (!isDirectDragging) {
      return;
    }
    if (directDragPointerId !== null) {
      canvas!.releasePointerCapture(directDragPointerId);
    }
    isDirectDragging = false;
    directDragPointerId = null;
    updateInteractionLocks();

    if (dragStartTransformState && selectedObject) {
      const before = dragStartTransformState.get(selectedObject.id);
      if (before) {
        const after = getObjectTransformState(selectedObject.id);
        const changed =
          before.position.some((v, i) => Math.abs(v - after.position[i]) > 1e-5) ||
          before.rotation.some((v, i) => Math.abs(v - after.rotation[i]) > 1e-5) ||
          before.scale.some((v, i) => Math.abs(v - after.scale[i]) > 1e-5);

        if (changed) {
          history.push(new TransformAction(selectedObject.id, before, after, applyTransformState));
        }
      }
      dragStartTransformState = null;
    }
  }

  function startDirectDrag(event: PointerEvent, hitPoint: THREE.Vector3) {
    if (!selectedObject || keyboardTransform) {
      return;
    }
    camera.getWorldDirection(cameraDirection).normalize();
    dragPlane.setFromNormalAndCoplanarPoint(cameraDirection, hitPoint);
    dragOffset.copy(hitPoint).sub(selectedObject.mesh.position);
    if (!isFiniteVector(dragOffset)) {
      dragOffset.set(0, 0, 0);
    }
    isDirectDragging = true;
    directDragPointerId = event.pointerId;
    canvas!.setPointerCapture(event.pointerId);
    updateInteractionLocks();

    dragStartTransformState = new Map([[selectedObject.id, getObjectTransformState(selectedObject.id)]]);
  }

  function startVertexDrag(event: PointerEvent, hitPoint: THREE.Vector3, handle: THREE.Mesh) {
    if (!selectedObject || keyboardTransform || !vertexMoveHotkey) {
      return;
    }
    camera.getWorldDirection(cameraDirection).normalize();
    dragPlane.setFromNormalAndCoplanarPoint(cameraDirection, hitPoint);
    const worldPosition = new THREE.Vector3();
    handle.getWorldPosition(worldPosition);
    editDragOffset.copy(hitPoint).sub(worldPosition);
    vertexDragHandle = handle;
    vertexDragPointerId = event.pointerId;
    vertexDragAxis = vertexMoveHotkeyAxis;
    const localPosition = selectedObject.mesh.worldToLocal(hitPoint.clone());
    vertexDragStartPosition.copy(localPosition);
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
    canvas!.setPointerCapture(event.pointerId);
    updateInteractionLocks();
  }

  function updateDirectDrag(event: PointerEvent) {
    if (!isDirectDragging || !selectedObject || event.pointerId !== directDragPointerId) {
      return;
    }
    const rect = canvas!.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    if (!raycaster.ray.intersectPlane(dragPlane, dragIntersection)) {
      return;
    }
    dragPosition.copy(dragIntersection).sub(dragOffset);
    if (!isFiniteVector(dragPosition)) {
      return;
    }
    selectedObject.mesh.position.copy(dragPosition);
    transformControls.update();
    notifySceneChanged();
  }

  function updateVertexDrag(event: PointerEvent) {
    if (!editMode || !selectedObject || !vertexDragHandle || vertexDragPointerId !== event.pointerId) {
      return;
    }
    const rect = canvas!.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    if (!raycaster.ray.intersectPlane(dragPlane, editDragIntersection)) {
      return;
    }
    const worldPosition = editDragIntersection.clone().sub(editDragOffset);
    const localPosition = selectedObject.mesh.worldToLocal(worldPosition.clone());
    if (vertexDragAxis) {
      const clamped = localPosition.clone();
      clamped.x = vertexDragAxis === 'x' ? localPosition.x : vertexDragStartPosition.x;
      clamped.y = vertexDragAxis === 'y' ? localPosition.y : vertexDragStartPosition.y;
      clamped.z = vertexDragAxis === 'z' ? localPosition.z : vertexDragStartPosition.z;
      localPosition.copy(clamped);
    }
    const index = vertexDragHandle.userData.vertexIndex as number;
    const geometry = selectedObject.mesh.geometry as THREE.BufferGeometry;
    const positions = geometry.getAttribute('position');
    if (!positions) {
      return;
    }
    positions.setXYZ(index, localPosition.x, localPosition.y, localPosition.z);
    positions.needsUpdate = true;
    vertexDragHandle.position.copy(localPosition);
    updateGeometryAfterEdit();
  }

  function selectObject(object: EditorObject | null, additive = false) {
    const nextSelection = additive ? new Set(selectedObjects) : new Set<number>();
    if (object) {
      if (additive && nextSelection.has(object.id)) {
        nextSelection.delete(object.id);
      } else {
        nextSelection.add(object.id);
      }
    }
    applySelectionSet(nextSelection, object);
  }

  function selectAllObjects() {
    if (objects.length === 0) {
      return;
    }
    if (keyboardTransform) {
      finishKeyboardTransform(true);
    }
    pendingHotkey = null;
    clearVertexSelection();
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
    endDirectDrag();
    selectedObjects = new Set(objects.map((object) => object.id));
    selectedObject = refreshPrimarySelection();
    transformControls.detach();
    transformControls.visible = false;
    if (editMode) {
      setEditMode(false);
    }
    setActiveKeyframeFrame(null);
    updateSelectionVisuals();
    updateListView();
    refreshKeyframeHighlightState(getCurrentFrameIndex());
  }

  const updatePointerScreenPosition = (event: PointerEvent) => {
    pointerScreenPosition.x = event.clientX;
    pointerScreenPosition.y = event.clientY;
  };

  const pickObjectAtPointer = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const pickTargets = objects.flatMap((obj) => {
      if (obj.phase === 'domain' && obj.edgeHelper) {
        return [obj.edgeHelper];
      }
      return [obj.mesh];
    });
    const intersects = raycaster.intersectObjects(pickTargets, false);
    if (intersects.length === 0) {
      return null;
    }

    let picked: { object: EditorObject; hit: THREE.Intersection } | null = null;
    for (const hit of intersects) {
      const candidate = objects.find((obj) =>
        obj.mesh === hit.object ||
        obj.mesh === hit.object.parent ||
        obj.edgeHelper === hit.object
      );
      if (!candidate) {
        continue;
      }
      if (!picked) {
        picked = { object: candidate, hit };
      }
      if (candidate.phase !== 'domain') {
        picked = { object: candidate, hit };
        break;
      }
    }
    return picked;
  };

  const applyBoxSelection = () => {
    const rect = canvas.getBoundingClientRect();
    const minX = Math.min(boxSelectStart.x, boxSelectCurrent.x);
    const maxX = Math.max(boxSelectStart.x, boxSelectCurrent.x);
    const minY = Math.min(boxSelectStart.y, boxSelectCurrent.y);
    const maxY = Math.max(boxSelectStart.y, boxSelectCurrent.y);
    const nextSelection = boxSelectAdditive ? new Set(selectedObjects) : new Set<number>();
    const center = new THREE.Vector3();
    const projected = new THREE.Vector3();
    const box = new THREE.Box3();
    objects.forEach((object) => {
      if (!object.mesh.visible) {
        return;
      }
      box.setFromObject(object.mesh);
      box.getCenter(center);
      if (!isFiniteVector(center)) {
        return;
      }
      projected.copy(center).project(camera);
      const screenX = (projected.x * 0.5 + 0.5) * rect.width + rect.left;
      const screenY = (-projected.y * 0.5 + 0.5) * rect.height + rect.top;
      if (screenX >= minX && screenX <= maxX && screenY >= minY && screenY <= maxY) {
        nextSelection.add(object.id);
      }
    });
    const desiredPrimary = boxSelectAdditive
      ? selectedObject
      : (selectedObject && nextSelection.has(selectedObject.id) ? selectedObject : null);
    applySelectionSet(nextSelection, desiredPrimary);
  };

  canvas.addEventListener('pointerenter', (event) => {
    pointerOverViewport = true;
    updatePointerScreenPosition(event);
    closeHotkeyMenu();
  });

  canvas.addEventListener('pointerleave', () => {
    pointerOverViewport = false;
  });

  canvas.addEventListener('pointercancel', (event) => {
    cancelPointerInteractions(event);
  });

  canvas.addEventListener('lostpointercapture', (event) => {
    cancelPointerInteractions(event as PointerEvent);
  });

  viewportArea?.addEventListener('pointerenter', (event) => {
    pointerOverViewport = true;
    updatePointerScreenPosition(event as PointerEvent);
  });

  viewportArea?.addEventListener('pointerleave', () => {
    pointerOverViewport = false;
  });

  window.addEventListener('blur', () => {
    cancelPointerInteractions();
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      cancelPointerInteractions();
    }
  });

  canvas.addEventListener('pointerdown', (event) => {
    updatePointerScreenPosition(event);
    pointerOverViewport = true;
    closeHotkeyMenu();
    if (keyboardTransform) {
      finishKeyboardTransform(true);
      return;
    }
    if (editMode && editVertexHandles && selectedObject) {
      const rect = canvas.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const vertexHits = raycaster.intersectObjects(editVertexHandles.children, false);
      if (vertexHits.length > 0) {
        const hit = vertexHits[0];
        const hitIndex = (hit.object as THREE.Mesh).userData.vertexIndex as number;
        setVertexSelection(hitIndex, event.shiftKey);
        startVertexDrag(event, hit.point, hit.object as THREE.Mesh);
        return;
      }
    }
    vertexMoveHotkey = false;
    vertexMoveHotkeyAxis = null;
    if (event.button !== 0 || !event.shiftKey) {
      return;
    }
    boxSelectPointerId = event.pointerId;
    isBoxSelecting = true;
    boxSelectActive = false;
    boxSelectAdditive = true;
    boxSelectStart.set(event.clientX, event.clientY);
    boxSelectCurrent.copy(boxSelectStart);
    hideSelectionBox();
    controls.enabled = false;
    canvas.setPointerCapture(event.pointerId);
  });

  canvas.addEventListener('pointermove', (event) => {
    updatePointerScreenPosition(event);
    updateDirectDrag(event);
    updateVertexDrag(event);
    if (isBoxSelecting && boxSelectPointerId === event.pointerId) {
      boxSelectCurrent.set(event.clientX, event.clientY);
      if (!boxSelectActive) {
        const distance = boxSelectStart.distanceTo(boxSelectCurrent);
        if (distance > 4) {
          boxSelectActive = true;
          showSelectionBox();
        }
      }
      if (boxSelectActive) {
        updateSelectionBox();
      }
    }
  });

  window.addEventListener('pointermove', updateKeyframeDrag);

  canvas.addEventListener('pointerup', (event) => {
    if (isBoxSelecting && boxSelectPointerId === event.pointerId) {
      if (boxSelectActive) {
        applyBoxSelection();
      } else {
        const picked = pickObjectAtPointer(event);
        if (picked) {
          selectObject(picked.object, true);
        } else {
          endDirectDrag();
          if (!editMode) {
            selectObject(null);
          }
        }
      }
      isBoxSelecting = false;
      boxSelectActive = false;
      boxSelectPointerId = null;
      hideSelectionBox();
      controls.enabled = true;
      canvas.releasePointerCapture(event.pointerId);
    } else if (event.button === 0 && !event.shiftKey) {
      const picked = pickObjectAtPointer(event);
      if (picked) {
        selectObject(picked.object, false);
      } else if (!editMode) {
        selectObject(null);
      }
    }
    endDirectDrag();
    resetVertexDragState();
    updateInteractionLocks();
  });

  const interactiveTags = new Set(['INPUT', 'SELECT', 'TEXTAREA']);
  window.addEventListener('keydown', (event) => {
    const target = event.target as HTMLElement | null;
    if (target && interactiveTags.has(target.tagName)) {
      return;
    }
    if (event.metaKey || event.ctrlKey || event.altKey) {
      return;
    }
    const key = event.key.toLowerCase();
    if (key === 'a' && !event.shiftKey) {
      if (pointerOverViewport) {
        event.preventDefault();
        selectAllObjects();
      }
      return;
    }
    if (key === 'a' && event.shiftKey) {
      if (pointerOverViewport) {
        event.preventDefault();
        openHotkeyMenu();
      }
      return;
    }
    if (key === 'd' && selectedObjects.size > 0) {
      event.preventDefault();
      duplicateSelection();
      return;
    }
    if (key === 'h' && selectedObjects.size > 0) {
      event.preventDefault();
      const targets = objects.filter((object) => selectedObjects.has(object.id));
      if (targets.length === 0) {
        return;
      }
      const shouldShow = targets.some((object) => !object.mesh.visible);
      targets.forEach((object) => toggleObjectVisibility(object, shouldShow));
      return;
    }
    if (key === 'g' && editMode && selectedObject) {
      vertexMoveHotkey = true;
      vertexMoveHotkeyAxis = null;
      event.preventDefault();
      return;
    }
    if ((key === 'x' || key === 'y' || key === 'z') && vertexMoveHotkey) {
      vertexMoveHotkeyAxis = key as AxisKey;
      event.preventDefault();
      return;
    }
    if (key === 'g' && selectedObject) {
      transformControls.setMode('translate');
      beginKeyboardTransform('translate', 'screen');
      event.preventDefault();
      return;
    }
    if (key === 's' && selectedObject) {
      transformControls.setMode('scale');
      beginKeyboardTransform('scale', 'uniform');
      event.preventDefault();
      return;
    }
    if (key === 'r' && selectedObject) {
      transformControls.setMode('rotate');
      beginKeyboardTransform('rotate', 'z');
      event.preventDefault();
      return;
    }
    if ((key === 'x' || key === 'y' || key === 'z') && selectedObject) {
      event.preventDefault();
      const axis = key as AxisKey;
      const targetAxis: TransformAxis = keyboardTransform?.mode === 'scale' && event.shiftKey
        ? (`exclude${axis.toUpperCase()}` as TransformAxis)
        : axis;
      if (pendingHotkey) {
        startPendingAxis(axis);
      } else if (keyboardTransform) {
        setKeyboardAxis(targetAxis);
      }
      return;
    }
    if (key === 'i' && selectedObject && keyframeHoverTarget) {
      event.preventDefault();
      addKeyframeForSelection(keyframeHoverTarget);
      notifySceneChanged();
      return;
    }
    if (key === 'enter' && keyboardTransform) {
      event.preventDefault();
      finishKeyboardTransform(true);
      return;
    }
    if (key === 'delete' && activeKeyframeFrame !== null && selectedObject) {
      event.preventDefault();
      const removed = deleteKeyframesAtFrame(selectedObject, activeKeyframeFrame);
      if (removed) {
        notifySceneChanged();
        refreshKeyframeHighlightState(getCurrentFrameIndex());
        setActiveKeyframeFrame(null);
      }
      return;
    }
    if (key === 'delete' && selectedObjects.size > 0) {
      event.preventDefault();
      const targets = objects.filter((object) => selectedObjects.has(object.id));
      targets.forEach((object) => removeObject(object));
      if (selectedObjects.size === 0) {
        selectObject(null);
      }
      return;
    }
    if (key === 'tab') {
      event.preventDefault();
      setEditMode(!editMode);
      return;
    }
    if (key === 'escape') {
      event.preventDefault();
      closeHotkeyMenu();
      closeShadingPanel();
      if (keyboardTransform) {
        finishKeyboardTransform(false);
      } else {
        pendingHotkey = null;
        vertexMoveHotkey = false;
        vertexMoveHotkeyAxis = null;
      }
    }
  });

  window.addEventListener('pointerup', (event) => {
    finishKeyframeDrag(event);
    if (keyboardTransform) {
      finishKeyboardTransform(true);
    }
    endDirectDrag();
    resetVertexDragState();
    updateInteractionLocks();
  });

  window.addEventListener('pointercancel', finishKeyframeDrag);

  window.addEventListener('pointerdown', (event) => {
    if (hotkeyAddMenu?.classList.contains('visible') && !hotkeyAddMenu.contains(event.target as Node)) {
      closeHotkeyMenu();
    }
    if (
      shadingVisibilityPanel?.classList.contains('visible') &&
      !navigatorShadingToggle?.contains(event.target as Node)
    ) {
      closeShadingPanel();
    }
    if (activeKeyframeFrame !== null) {
      const target = event.target as HTMLElement | null;
      const clickedMark = target?.closest('.timeline-keyframe-mark');
      if (!clickedMark) {
        setActiveKeyframeFrame(null);
      }
    }
  });

  window.addEventListener('blur', () => {
    if (keyboardTransform) {
      finishKeyboardTransform(false);
    }
    pendingHotkey = null;
    closeHotkeyMenu();
    endDirectDrag();
    resetVertexDragState();
    updateInteractionLocks();
  });

  const domainEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineDashedMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.85,
      dashSize: 0.12,
      gapSize: 0.08,
    }),
  );
  domainEdges.visible = false;
  domainEdges.computeLineDistances();
  scene.add(domainEdges);

  let domainOverlayHasBounds = false;

  function applyDomainDescriptorToObject(domain: SceneDomainDescriptor) {
    let domainObject = objects.find((object) => object.phase === 'domain');
    if (!domainObject) {
      seedDefaultDomain();
      domainObject = objects.find((object) => object.phase === 'domain');
      if (!domainObject) {
        return;
      }
    }
    const [width, height, depth] = domain.size;
    const center = domain.center ?? [0, 0, height * 0.5];
    const rotation = domain.rotation ?? getTrackedRotation(domainObject);
    const geometry = domainObject.mesh.geometry as THREE.BufferGeometry;
    if (!geometry.boundingBox) {
      geometry.computeBoundingBox();
    }
    const baseSize = geometry.boundingBox?.getSize(new THREE.Vector3()) ?? new THREE.Vector3(1, 1, 1);
    const safeSize = new THREE.Vector3(
      Math.max(baseSize.x, 1e-3),
      Math.max(baseSize.y, 1e-3),
      Math.max(baseSize.z, 1e-3),
    );
    domainObject.mesh.scale.set(width / safeSize.x, height / safeSize.y, depth / safeSize.z);
    domainObject.mesh.position.set(center[0], center[1], center[2]);
    domainObject.mesh.rotation.set(rotation[0], rotation[1], rotation[2]);
    resetRotationTrack(domainObject);
    domainObject.mesh.updateMatrixWorld();
  }

  function buildDomainDescriptorFromObject(object: EditorObject): SceneDomainDescriptor {
    const bounds = new THREE.Box3().setFromObject(object.mesh);
    const min = worldToUserVec3(bounds.min.clone());
    const max = worldToUserVec3(bounds.max.clone());
    const size: Vec3Tuple = [
      Math.max(0, max[0] - min[0]),
      Math.max(0, max[1] - min[1]),
      Math.max(0, max[2] - min[2]),
    ];
    const center: Vec3Tuple = [
      (min[0] + max[0]) * 0.5,
      (min[1] + max[1]) * 0.5,
      (min[2] + max[2]) * 0.5,
    ];
    const rotation = getTrackedRotation(object);
    return { size, center, rotation };
  }

  function syncDomainOverlayFromObjects() {
    let domainObject = objects.find((object) => object.phase === 'domain');
    if (!domainObject) {
      seedDefaultDomain();
      domainObject = objects.find((object) => object.phase === 'domain');
    }
    if (!domainObject) {
      domainOverlayHasBounds = false;
      refreshDomainOverlayVisibility();
      return;
    }
    const descriptor = buildDomainDescriptorFromObject(domainObject);
    updateDomainVisual(descriptor, false);
  }

  function refreshDomainOverlayVisibility() {
    if (!domainOverlayHasBounds) {
      domainEdges.visible = false;
      return;
    }
    domainEdges.visible = true;
  }

  function updateClothDomainBounds() {
    const halfExtents = currentDomainSize.some((value) => value <= 0)
      ? null
      : (currentDomainSize.map((value) => value * 0.5) as Vec3Tuple);
    clothSimulations.forEach((simulation) => {
      simulation.solver.setDomainBounds(halfExtents, currentDomainCenter);
    });
  }

  function updateDomainVisual(domain: SceneDomainDescriptor, syncDomainObject = true) {
    const [width, height, depth] = domain.size;
    currentDomainSize = [width, height, depth];
    const center = domain.center ?? [0, 0, height * 0.5];
    const rotation = domain.rotation ?? currentDomainRotation;
    currentDomainCenter = [center[0], center[1], center[2]];
    currentDomainRotation = [rotation[0], rotation[1], rotation[2]];
    if (width <= 0 || height <= 0 || depth <= 0) {
      domainOverlayHasBounds = false;
      domainEdges.visible = false;
      updateClothDomainBounds();
      return;
    }
    if (syncDomainObject) {
      applyDomainDescriptorToObject({ ...domain, rotation });
    }
    domainOverlayHasBounds = true;
    const nextGeometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(width, height, depth));
    domainEdges.geometry.dispose();
    domainEdges.geometry = nextGeometry;
    domainEdges.computeLineDistances();
    domainEdges.scale.set(1, 1, 1);
    domainEdges.position.set(center[0], center[1], center[2]);
    domainEdges.rotation.set(rotation[0], rotation[1], rotation[2]);
    updateClothDomainBounds();
    refreshDomainOverlayVisibility();
  }

  function updateDomainLabelPosition() {
    if (!domainLabel || !canvas) {
      return;
    }
    const domainObject = objects.find((object) => object.phase === 'domain');
    if (!domainObject) {
      domainLabel.classList.remove('visible');
      return;
    }
    domainLabelBounds.setFromObject(domainObject.mesh);
    if (!isFiniteVector(domainLabelBounds.min) || !isFiniteVector(domainLabelBounds.max)) {
      domainLabel.classList.remove('visible');
      return;
    }
    domainLabelTarget.set(domainLabelBounds.max.x, domainLabelBounds.max.y, domainLabelBounds.max.z);
    domainLabelWork.copy(domainLabelTarget).project(camera);
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      domainLabel.classList.remove('visible');
      return;
    }
    const x = (domainLabelWork.x * 0.5 + 0.5) * rect.width;
    const y = (-domainLabelWork.y * 0.5 + 0.5) * rect.height;
    domainLabel.style.left = `${x}px`;
    domainLabel.style.top = `${y}px`;
    domainLabel.classList.add('visible');
  }

  const updateGizmoLabels = () => {
    if (!navigatorGizmo || !gizmoRenderer) {
      return;
    }
    const width = navigatorGizmo.clientWidth;
    const height = navigatorGizmo.clientHeight;
    if (width <= 0 || height <= 0) {
      return;
    }
    const projectLabel = (label: HTMLSpanElement | null, target: THREE.Vector3) => {
      if (!label) {
        return;
      }
      gizmoLabelWork.copy(gizmoOrigin).add(target).project(gizmoCamera);
      const x = (gizmoLabelWork.x * 0.5 + 0.5) * width;
      const y = (-gizmoLabelWork.y * 0.5 + 0.5) * height;
      label.style.left = `${x}px`;
      label.style.top = `${y}px`;
      label.style.opacity = '1';
    };

    projectLabel(gizmoLabelX, gizmoLabelTargetX);
    projectLabel(gizmoLabelY, gizmoLabelTargetY);
    projectLabel(gizmoLabelZ, gizmoLabelTargetZ);
  };

  let lastAnimateTimestamp = performance.now();
  let fpsAccumulatorMs = 0;
  let fpsFrameCount = 0;

  window.addEventListener('resize', () => {
    updateCanvasSize();
    positionEditModeActions();
    refreshEditHandleScales();
  });
  seedDefaultDomain();
  updateCanvasSize();
  positionEditModeActions();
  refreshEditHandleScales();
  notifySceneChanged();

  function animate(now: number) {
    requestAnimationFrame(animate);

    const deltaMs = Math.max(0, now - lastAnimateTimestamp);
    lastAnimateTimestamp = now;
    fpsAccumulatorMs += deltaMs;
    fpsFrameCount += 1;

    if (fpsAccumulatorMs >= 500) {
      const fps = (fpsFrameCount * 1000) / fpsAccumulatorMs;
      options.onFpsUpdate?.(fps);
      fpsAccumulatorMs = 0;
      fpsFrameCount = 0;
    }

    const targetFrame = options.getCurrentFrame ? options.getCurrentFrame() : 0;
    if (navigatorRealtimeEnabled) {
      stepClothSimulations(targetFrame);
    }
    controls.update();
    renderer.render(scene, camera);
    updateDomainLabelPosition();

    if (gizmoRenderer) {
      gizmoDirection.copy(camera.position).sub(controls.target);
      const gizmoViewOffset = gizmoDirection.normalize().multiplyScalar(2);
      gizmoCamera.position.copy(gizmoOrigin).add(gizmoViewOffset);
      gizmoCamera.up.copy(camera.up);
      gizmoCamera.lookAt(gizmoOrigin);
      gizmoRenderer.render(gizmoScene, gizmoCamera);
      updateGizmoLabels();
    }
  }
  animate(performance.now());

  const cadPresetSelect = document.getElementById('cad-preset-select') as HTMLSelectElement | null;
  const cadImportButton = document.getElementById('import-cad-preset') as HTMLButtonElement | null;

  function populateCadPresets() {
    if (!cadPresetSelect) return;

    cadPresetSelect.innerHTML = '<option value="" disabled selected>Select a model...</option>';

    const keys = Object.keys(cadFiles).sort();

    keys.forEach((key) => {
      const filename = key.split('/').pop() ?? key;
      const option = document.createElement('option');
      option.value = cadFiles[key] as string;
      option.textContent = filename;
      option.dataset.filename = filename;
      cadPresetSelect.appendChild(option);
    });

    if (cadImportButton) {
      const newButton = cadImportButton.cloneNode(true) as HTMLButtonElement;
      cadImportButton.parentNode?.replaceChild(newButton, cadImportButton);
      const freshButton = document.getElementById('import-cad-preset') as HTMLButtonElement;

      cadPresetSelect.addEventListener('change', () => {
        freshButton.disabled = !cadPresetSelect.value;
      });

      freshButton.addEventListener('click', () => {
        const url = cadPresetSelect.value;
        const selectedOption = cadPresetSelect.selectedOptions[0];
        const name = selectedOption?.dataset.filename ?? 'Imported CAD';
        if (url) {
          importCadFromUrl(url, name);
        }
      });
    }
  }

  async function importCadFromUrl(url: string, filename: string) {
    const btn = document.getElementById('import-cad-preset') as HTMLButtonElement;
    if (btn) {
      btn.textContent = 'Downloading...';
      btn.disabled = true;
    }

    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to fetch ${url}`);
      const blob = await response.blob();
      const file = new File([blob], filename, { type: blob.type });

      await importCadFile(file);

    } finally {
      if (btn) {
        btn.textContent = 'Import CAD';
        btn.disabled = false;
      }
    }
  }

  async function exportNavigatorMeshes(
    directoryHandle: FileSystemDirectoryHandle,
    options: {
      frameNumber: number;
      fluidPositions: Float32Array | null;
      fluidRadius: number;
      demPositions: Float32Array | null;
      demRadius: number;
    },
  ): Promise<void> {
    const { frameNumber, fluidPositions, fluidRadius, demPositions, demRadius } = options;
    const exporter = new OBJExporter();
    const frameLabel = String(frameNumber).padStart(4, '0');

    const writeObjFile = async (fileName: string, objContent: string) => {
      const fileHandle = await directoryHandle.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(objContent);
      await writable.close();
    };

    if (fluidSurfaceSettings.enabled && fluidPositions && fluidPositions.length > 0) {
      const vertices = await requestFluidSurfaceVertices({ positions: fluidPositions, radius: fluidRadius });
      if (vertices && vertices.length > 0) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
        geometry.computeVertexNormals();
        const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x5bc7ff }));
        const objContent = exporter.parse(mesh);
        await writeObjFile(`fluid_surface_frame_${frameLabel}.obj`, objContent);
        geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    }

    if (demPositions && demPositions.length > 0) {
      const baseRadius = Number.isFinite(demRadius) && demRadius > 0 ? demRadius : DEFAULT_GRANULAR_RADIUS;
      const baseGeometry = new THREE.IcosahedronGeometry(baseRadius, 1);
      const geometries: THREE.BufferGeometry[] = [];
      for (let i = 0; i < demPositions.length; i += 3) {
        const geom = baseGeometry.clone();
        geom.translate(demPositions[i], demPositions[i + 1], demPositions[i + 2]);
        geometries.push(geom);
      }
      const merged = BufferGeometryUtils.mergeGeometries(geometries, false);
      geometries.forEach((geom) => geom.dispose());
      baseGeometry.dispose();
      if (merged) {
        merged.computeVertexNormals();
        const mesh = new THREE.Mesh(merged, new THREE.MeshStandardMaterial({ color: 0xf7c325 }));
        const objContent = exporter.parse(mesh);
        await writeObjFile(`granular_mesh_frame_${frameLabel}.obj`, objContent);
        merged.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    }
  }

  populateCadPresets();

  return {
    updateDomain: updateDomainVisual,
    updateParticles: updateNavigatorParticles,
    updateRigidBodies,
    setNavigatorRealtimeEnabled(enabled: boolean) {
      navigatorRealtimeEnabled = enabled;
      if (!enabled) {
        disposeNavigatorGranularMesh();
      }
    },
    setNavigatorTheme(theme: Partial<NavigatorThemeSettings>) {
      applyNavigatorTheme(theme);
    },
    fitNavigatorToScene: () => {
      fitNavigatorToScene();
    },
    setGravity(gravity: Vec3Tuple) {
      clothGravity = sanitizeVec3(gravity, DEFAULT_GRAVITY);
      clothSimulations.forEach((simulation) => {
        simulation.solver.setGravity(clothGravity);
      });
    },
    exportNavigatorMeshes,

    setTimelineFrame(frame: number) {
      pendingFrameForPreview = frame;
      applyKeyframesAtFrame(frame, false);
      if (navigatorRealtimeEnabled) {
        stepClothSimulations(frame);
      }
      refreshKeyframeHighlightState(frame);
    },
    replaceScene(shapes: SceneShapeSnapshot[]) {
      clearAllObjects();
      shapes.forEach((shape) => addSnapshotToScene(shape));
      seedDefaultDomain();
      refreshDomainOverlayVisibility();
      requestListRefresh();
      notifySceneChanged();
    },
    undo: () => history.undo(),
    redo: () => history.redo(),

    getSceneObjectNames: () => objects.map(o => formatLabel(o)),

    getObjectProperties: (name: string) => {
      const object = objects.find(o => formatLabel(o) === name);
      if (!object) return [];
      const props = [
        'position.x', 'position.y', 'position.z',
        'rotation.x', 'rotation.y', 'rotation.z',
        'scale.x', 'scale.y', 'scale.z'
      ];
      if (object.phase === 'rigid') {
        props.push('rigidDensity');
      }
      if (object.phase === 'dem') {
      }
      return props;
    },

    setObjectProperty: (name: string, property: string, value: number) => {
      const object = objects.find(o => formatLabel(o) === name);
      if (!object) return;

      const [group, axis] = property.split('.');

      if (group === 'position' && axis) {
        object.mesh.position[axis as 'x' | 'y' | 'z'] = value;
        notifySceneChanged();
      } else if (group === 'rotation' && axis) {
        object.mesh.rotation[axis as 'x' | 'y' | 'z'] = value;
        resetRotationTrack(object);
        notifySceneChanged();
      } else if (group === 'scale' && axis) {
        object.mesh.scale[axis as 'x' | 'y' | 'z'] = value;
        notifySceneChanged();
      } else if (property === 'rigidDensity') {
        object.mesh.userData.rigidDensity = value;
        notifySceneChanged();
      }
    },
    async exportScene(directoryHandle: FileSystemDirectoryHandle, simSettings: any): Promise<void> {
      const data: any = {
        "Domain": {},
        "FluidBlocks": [],
        "RigidBodies": [],
        "KeyframedObstacles": [],
        "InletObjects": [],
        "OutletObjects": [],
        "GrainObjects": [],
        "MeshSettings": {
          "fluidSurface": {
            "enabled": fluidSurfaceSettings.enabled,
            "backend": fluidSurfaceSettings.backend,
            "targetCells": fluidSurfaceSettings.targetCells,
            "adaptiveCells": fluidSurfaceSettings.adaptiveCells,
            "maxGridPoints": fluidSurfaceSettings.maxGridPoints,
            "influenceRadiusMultiplier": fluidSurfaceSettings.influenceRadiusMultiplier,
            "minCellSizeMultiplier": fluidSurfaceSettings.minCellSizeMultiplier,
            "isoLevel": fluidSurfaceSettings.isoLevel
          },
          "granularMeshEnabled": navigatorGranularMeshEnabled
        }
      };

      const exporter = new OBJExporter();
      const domainShape = objects.find(o => o.phase === 'domain');
      let translationVector = [0, 0, 0];
      let domainBox = new THREE.Box3();

      if (domainShape) {
        domainBox.setFromObject(domainShape.mesh);
        translationVector = [-domainBox.min.x, -domainBox.min.y, -domainBox.min.z];

        data["Domain"] = {
          "geometryFile": "domain.obj",
          "operating_system": "win32",
          "domainStart": [0.0, 0.0, 0.0],
          "domainStart_1": [0.0, 0.0, 0.0],
          "domainStart_2": [0.0, 0.0, 0.0],
          "domainEnd": [
            domainBox.max.x - domainBox.min.x,
            domainBox.max.y - domainBox.min.y,
            domainBox.max.z - domainBox.min.z
          ],
          "translation_vector": translationVector,
          "rigid_rest_cm": [
            domainShape.mesh.position.x + translationVector[0],
            domainShape.mesh.position.y + translationVector[1],
            domainShape.mesh.position.z + translationVector[2]
          ],
          "rigid_rest_rotation_degrees": [
            THREE.MathUtils.radToDeg(domainShape.mesh.rotation.x),
            THREE.MathUtils.radToDeg(domainShape.mesh.rotation.y),
            THREE.MathUtils.radToDeg(domainShape.mesh.rotation.z)
          ],
          "rigid_rest_scale": [domainShape.mesh.scale.x, domainShape.mesh.scale.y, domainShape.mesh.scale.z],
          "timestep_per_frame": 1,
          "resolution": simSettings.resolution || 100,
          "gravitation": [0.0, 0.0, -9.8],
          "timeStepSize": simSettings.timeStep || 0.001,
          "stiffness": simSettings.stiffness || 50000.0,
          "exponent": simSettings.eosExponent || 2,
          "BCs": "0",
          "viscosity": simSettings.viscosity || 0.02,
          "surface_tension": simSettings.surfaceTension || 1.0,
          "fluid_density_reference": simSettings.density || 1000,
          "fluid_density": simSettings.density || 1000.0,
          "liquid_drag_coefficient": 0.1,
          "particles_delete_at_boundary": false,
          "boundary_collision_factor": 0.0,
          "rotation_factor": 10.0,
          "rigid_rigid_overlap_threshold": 10.0,
          "velocity_stddev_multiplier": 100.0,
          "max_velocity_change_factor": 10000.0,
          "start_frame": 1,
          "end_frame": 250,
          "fps": simSettings.fps || 24,
          "export_fluid_velocity": true,
          "export_rigid_pressure_force": false,
          "export_rigid_viscous_force": false,
          "exportVtk": true,
          "keyframed_motion_path": "keyframed_motion",
          "max_ww_particles_num": 500000,
          "wc_coverage": 0.3,
          "tau_wc_width": 10.0,
          "tau_k_min": 1e-4,
          "tau_k_max": 1.0,
          "wc_intensity": 1.0,
          "ww_generation_radius_factor": 10.0,
          "particle_lifetime_wc_frame_based": 50.0,
          "viscosity_model": 0,
          "reference_shear_rate": 10.0,
          "flow_behavior_index": 1.0,
          "R_gas": 287.0,
          "gas_density_reference": 1.225,
          "gas_density": 1.0,
          "ambient_pressure": 101325.0,
          "gas_viscosity": 0.01,
          "pressure_scale": 0.001,
          "drag_coefficient": 1.0,
          "diffusion_coefficient": 0.01,
          "vorticity_epsilon": 0.5,
          "smagorinsky_coefficient": 0.16,
          "delta_T": 1.0,
          "dissipation_factor": 0.99,
          "particle_deactivation_threshold": 0.0,
          "particles_delete_at_boundary_gas": false,
          "grain_density": 1000.0,
          "radius_std": 10.0,
          "dem_stiffness": 50.0,
          "dem_damping_coefficient": 0.01,
          "dem_friction_coefficient": 0.1,
          "bond_modulus": 1000.0,
          "bond_damping_coefficient": 0.01,
          "bond_tensile_strength": 0.0,
          "bond_shear_strength": 0.0,
          "dem_boundary_friction_coefficient": 0.1,
          "dem_boundary_bouncing_coefficient": 0.1,
          "rigid_bouncing_coefficient": 0.1,
          "rigid_friction_coefficient": 0.1,
          "rigid_damping_coefficient": 0.1
        };
      }

      for (const obj of objects) {
        const objName = (obj.name || `object_${obj.id}`).replace(/\s+/g, '_');
        const objFileName = `${objName}.obj`;

        const tempMesh = new THREE.Mesh(obj.mesh.geometry, obj.mesh.material);
        const objContent = exporter.parse(tempMesh);
        const fileHandle = await directoryHandle.getFileHandle(objFileName, { create: true });
        const writable = await fileHandle.createWritable();
        await writable.write(objContent);
        await writable.close();

        if (obj.phase === 'domain') continue;

        const box = new THREE.Box3().setFromObject(obj.mesh);
        const sizevec = new THREE.Vector3();
        box.getSize(sizevec);
        const dimensions = [sizevec.x, sizevec.y, sizevec.z];
        const rest_cm = [
          obj.mesh.position.x + translationVector[0],
          obj.mesh.position.y + translationVector[1],
          obj.mesh.position.z + translationVector[2]
        ];

        const rotation_deg = [
          THREE.MathUtils.radToDeg(obj.mesh.rotation.x),
          THREE.MathUtils.radToDeg(obj.mesh.rotation.y),
          THREE.MathUtils.radToDeg(obj.mesh.rotation.z)
        ];

        if (obj.phase === 'rigid') {
          const objKeyframes = keyframes.get(obj.id);
          const isKeyframed = (objKeyframes?.position?.length ?? 0) > 0 || (objKeyframes?.rotation?.length ?? 0) > 0;

          if (isKeyframed) {
            const mat3 = new THREE.Matrix3().setFromMatrix4(obj.mesh.matrixWorld);
            const keyframed_rest_rot_mat = [
              [mat3.elements[0], mat3.elements[3], mat3.elements[6]],
              [mat3.elements[1], mat3.elements[4], mat3.elements[7]],
              [mat3.elements[2], mat3.elements[5], mat3.elements[8]]
            ];

            const allFrames = new Set<number>();
            objKeyframes?.position.forEach(k => allFrames.add(k.frame));
            objKeyframes?.rotation.forEach(k => allFrames.add(k.frame));
            const sortedFrames = Array.from(allFrames).sort((a, b) => a - b);

            const exportedKeyframes = sortedFrames.map(f => {
              const pos = sampleTrack(objKeyframes!.position, f, 'position') || [obj.mesh.position.x, obj.mesh.position.y, obj.mesh.position.z];
              const rot = sampleTrack(objKeyframes!.rotation, f, 'rotation') || [obj.mesh.rotation.x, obj.mesh.rotation.y, obj.mesh.rotation.z];
              return {
                "frame": f,
                "location": [
                  pos[0] + translationVector[0],
                  pos[1] + translationVector[1],
                  pos[2] + translationVector[2]
                ],
                "rotation_degrees": [
                  THREE.MathUtils.radToDeg(rot[0]),
                  THREE.MathUtils.radToDeg(rot[1]),
                  THREE.MathUtils.radToDeg(rot[2])
                ],
                "scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z]
              };
            });

            data["KeyframedObstacles"].push({
              "objectId": obj.id,
              "blenderName": `DF.${objName}`,
              "geometryFile": objFileName,
              "voxelized_points_path": `${objName}_voxelized_points.txt`,
              "density": 1000.0,
              "solve_cm_keyframed": false,
              "solve_cm_in_X": false,
              "solve_cm_in_Y": false,
              "solve_cm_in_Z": false,
              "solve_R_keyframed": false,
              "solve_none_keyframed": true,
              "skip_re_export": false,
              "keyframed_rest_cm": rest_cm,
              "keyframed_rest_rot_mat": keyframed_rest_rot_mat,
              "keyframed_rest_rotation_degrees": rotation_deg,
              "keyframed_rest_scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z],
              "keyframes": exportedKeyframes
            });
          } else {
            data["RigidBodies"].push({
              "objectId": obj.id,
              "blenderName": `DF.${objName}`,
              "geometryFile": objFileName,
              "voxelized_points_path": `${objName}_voxelized_points.txt`,
              "velocity": obj.initialVelocity || [0.0, 0.0, 0.0],
              "density": (obj.mesh.userData.rigidDensity as number) || 500.0,
              "isDynamic": obj.rigidMotion === 'dynamic',
              "dimensions": dimensions,
              "rigid_rest_cm": rest_cm,
              "rigid_rest_rotation_degrees": rotation_deg,
              "rigid_rest_scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z],
              "pin_com": false,
              "no_rotation_in_X": false,
              "no_rotation_in_Y": false,
              "no_rotation_in_Z": false,
              "radius": Math.max(...dimensions) * 0.5
            });
          }
        } else if (obj.phase === 'fluid') {
          const common = {
            "objectId": obj.id,
            "blenderName": `DF.${objName}`,
            "geometryFile": objFileName,
            "voxelized_points_path": `${objName}_voxelized_points.txt`,
            "rigid_rest_cm": rest_cm,
            "rigid_rest_rotation_degrees": rotation_deg,
            "rigid_rest_scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z]
          };
          if (obj.isInlet) {
            data["InletObjects"].push({ ...common, "velocity": obj.inletVelocity || DEFAULT_INLET_VELOCITY, "density": 1000.0, "isFluid": true });
          } else {
            data["FluidBlocks"].push({ ...common, "velocity": [0.0, 0.0, 0.0], "density": 1000.0, "isDynamic": true, "material": "LIQUID" });
          }
        } else if (obj.phase === 'dem') {
          const common = {
            "objectId": obj.id,
            "blenderName": `DF.${objName}`,
            "geometryFile": objFileName,
            "voxelized_points_path": `${objName}_voxelized_points.txt`,
            "rigid_rest_cm": rest_cm,
            "rigid_rest_rotation_degrees": rotation_deg,
            "rigid_rest_scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z]
          };
          if (obj.isInlet) {
            data["InletObjects"].push({ ...common, "velocity": obj.inletVelocity || DEFAULT_INLET_VELOCITY, "density": 1000.0, "isFluid": false });
          } else {
            data["GrainObjects"].push({ ...common, "velocity": [0.0, 0.0, 0.0], "density": 1000.0, "isDynamic": true });
          }
        } else if (obj.phase === 'outlet') {
          data["OutletObjects"].push({
            "objectId": obj.id,
            "blenderName": `DF.${objName}`,
            "geometryFile": objFileName,
            "rigid_rest_cm": rest_cm,
            "rigid_rest_rotation_degrees": rotation_deg,
            "rigid_rest_scale": [obj.mesh.scale.x, obj.mesh.scale.y, obj.mesh.scale.z]
          });
        }
      }

      const jsonContent = JSON.stringify(data, null, 4);
      const jsonFileHandle = await directoryHandle.getFileHandle('initial_condition.json', { create: true });
      const jsonWritable = await jsonFileHandle.createWritable();
      await jsonWritable.write(jsonContent);
      await jsonWritable.close();
    },

    async importScene(directoryHandle: FileSystemDirectoryHandle, data: any): Promise<void> {
      clearAllObjects();

      const domainData = data["Domain"];
      let translationVector = [0, 0, 0];
      if (domainData) {
        translationVector = domainData["translation_vector"] || [0, 0, 0];
      }

      const loader = new OBJLoader();

      const loadObject = async (objData: any, phase: ScenePhase) => {
        const geoFile = objData["geometryFile"];
        if (!geoFile) return;

        try {
          const fileHandle = await directoryHandle.getFileHandle(geoFile);
          const file = await fileHandle.getFile();
          const text = await file.text();
          const group = loader.parse(text);
          let mesh: THREE.Mesh | null = null;
          group.traverse((child: THREE.Object3D) => {
            if (child instanceof THREE.Mesh) mesh = child;
          });

          if (!mesh) return;

          mesh.geometry.center();

          const material = createMaterial();
          mesh.material = material;

          const blenderName = objData["blenderName"];
          const name = blenderName ? blenderName.replace(/^DF\./, '') : geoFile.replace(/\.obj$/, '');

          const rest_cm = objData["rigid_rest_cm"] || objData["keyframed_rest_cm"] || [0, 0, 0];
          const rotation_deg = objData["rigid_rest_rotation_degrees"] || objData["keyframed_rest_rotation_degrees"] || [0, 0, 0];
          const scale = objData["rigid_rest_scale"] || objData["keyframed_rest_scale"] || [1, 1, 1];

          mesh.position.set(
            rest_cm[0] - translationVector[0],
            rest_cm[1] - translationVector[1],
            rest_cm[2] - translationVector[2]
          );
          mesh.rotation.set(
            THREE.MathUtils.degToRad(rotation_deg[0]),
            THREE.MathUtils.degToRad(rotation_deg[1]),
            THREE.MathUtils.degToRad(rotation_deg[2])
          );
          mesh.scale.set(scale[0], scale[1], scale[2]);

          const id = nextId++;
          const editorObject: EditorObject = {
            id,
            primitive: 'mesh',
            phase: phase,
            name: name,
            rigidMotion: objData["isDynamic"] ? 'dynamic' : 'fixed',
            visible: true,
            mesh,
            isInlet: !!objData["isInlet"],
            inletVelocity: objData["velocity"] || DEFAULT_INLET_VELOCITY,
            initialVelocity: objData["velocity"] || [0.0, 0.0, 0.0],
          };

          if (phase === 'rigid' && objData["density"]) {
            editorObject.mesh.userData.rigidDensity = objData["density"];
          }

          applyPhaseColor(editorObject);
          scene.add(mesh);
          objects.push(editorObject);

          if (objData["keyframes"] && Array.isArray(objData["keyframes"])) {
            const tracks: KeyframeTrackSet = { position: [], rotation: [] };
            for (const kf of objData["keyframes"]) {
              const f = kf.frame;
              const loc = kf.location;
              const rot = kf.rotation_degrees;
              tracks.position.push({
                frame: f,
                value: [loc[0] - translationVector[0], loc[1] - translationVector[1], loc[2] - translationVector[2]]
              });
              tracks.rotation.push({
                frame: f,
                value: [THREE.MathUtils.degToRad(rot[0]), THREE.MathUtils.degToRad(rot[1]), THREE.MathUtils.degToRad(rot[2])]
              });
            }
            keyframes.set(editorObject.id, tracks);
          }
        } catch (err) {
          console.error(`Failed to load ${geoFile}:`, err);
        }
      };

      if (domainData) {
        await loadObject(domainData, 'domain');
      }

      for (const obj of data["FluidBlocks"] || []) await loadObject(obj, 'fluid');
      for (const obj of data["RigidBodies"] || []) await loadObject(obj, 'rigid');
      for (const obj of data["KeyframedObstacles"] || []) await loadObject(obj, 'rigid');
      for (const obj of data["GrainObjects"] || []) await loadObject(obj, 'dem');
      for (const obj of data["OutletObjects"] || []) await loadObject(obj, 'outlet');
      for (const obj of data["InletObjects"] || []) {
        const phase = obj.isFluid ? 'fluid' : 'dem';
        await loadObject({ ...obj, isInlet: true }, phase);
      }

      applyMeshSettingsFromData(data["MeshSettings"]);
      notifySceneChanged();
    },

    setPivotPoint: (origin: 'object' | 'world') => {
      pivotPoint = origin;
      if (selectedObject) {
        const current = selectedObject;
        selectObject(null);
        selectObject(current);
      }
    },

    moveSelectionToOrigin: () => {
      const targets = getSelectionTargets();
      if (targets.length === 0) return;

      const beforeStates = new Map(targets.map(t => [t.id, getObjectTransformState(t.id)]));
      const box = new THREE.Box3();
      targets.forEach(target => {
        box.expandByObject(target.mesh);
      });

      const center = new THREE.Vector3();
      box.getCenter(center);

      targets.forEach(target => {
        target.mesh.position.sub(center);
        if (target === selectedObject) {
          anchorRotationTrack(target);
        }
      });

      const afterStates = new Map(targets.map(t => [t.id, getObjectTransformState(t.id)]));
      targets.forEach(target => {
        const before = beforeStates.get(target.id)!;
        const after = afterStates.get(target.id)!;
        history.push(new TransformAction(target.id, before, after, applyTransformState));
      });

      if (selectedObject) {
        transformControls.update();
      }
      notifySceneChanged();
    },

    setSelectionOriginToCenterOfMass: () => {
      setSelectionOriginToCenterOfMass();
    },

    setCameraProjection: (mode: 'perspective' | 'orthographic') => {
      applyProjectionMode(mode);
    },
    closeSelectionSurface: () => {
      closeSelectedObjectSurface();
    },
    voxelizeSelection: (voxelSize?: number) => {
      const object = selectedObject;
      if (!object) {
        alert('Select an object to voxelize.');
        return;
      }
      remeshCadPreview(object, { voxelSize });
    },
  };
}
