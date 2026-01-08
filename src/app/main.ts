
import { DEFAULT_ADAPTIVE_TIME_STEP, DEFAULT_EOS_EXPONENT, DEFAULT_KERNEL, DEFAULT_NEAR_STIFFNESS, DEFAULT_PRESSURE_COUPLING, DEFAULT_REST_DENSITY, DEFAULT_STIFFNESS, DEFAULT_SURFACE_TENSION, DEFAULT_VISCOSITY, DEFAULT_VISCOSITY_COUPLING, FORCE_COMPONENT_STRIDE_BYTES, FORCE_COMPONENT_STRIDE_FLOATS, MAX_TIME_STEP, MIN_TIME_STEP, POSVEL_STRIDE_BYTES, POSVEL_STRIDE_FLOATS, FluidSimulator, FLUID_KERNEL_NAME_TO_TYPE, FluidKernelName, resolveKernelName, fluidParticleStructSize } from '@dori/core'
import { numParticlesMax } from '@dori/core'
import {
        initSceneEditor,
        SceneEditorHandle,
        SceneShapeSnapshot,
} from './scene-editor'

import { ShapeVolume, buildRigidBodiesForFrame, buildScenePhaseParticles, isPointInsideVolume, resolveInletVelocity, SceneDomainState, shapeTriangles } from './scene-sync'
import { applyKeyframesToShape, eulerToQuaternion } from './keyframe-utils'
import { DEFAULT_RIGID_ANGULAR_DAMPING, DEFAULT_RIGID_FRICTION, DEFAULT_RIGID_LINEAR_DAMPING, DEFAULT_RIGID_RESTITUTION, RIGID_BODY_STRIDE, RigidBodySimulator, RigidBodySeed } from '@dori/core'
import {
        DEMSimulator,
        DEFAULT_DEM_DAMPING,
        DEFAULT_DEM_FRICTION,
        DEFAULT_DEM_NORMAL_STIFFNESS,
        DEFAULT_DEM_PARTICLE_DENSITY,
        DEFAULT_DEM_RIGID_DAMPING,
        DEFAULT_DEM_RIGID_FRICTION,
        DEFAULT_DEM_RIGID_STIFFNESS,
} from '@dori/core'
import '@dori/core'
import { getSimulationUnitKey, getSimulationUnitScale } from './units'


type Vec3 = [number, number, number]
type SceneObjectExport = Omit<SceneShapeSnapshot, 'triangles'> & { dimensions: Vec3 }
type DemSimulationSettings = {
        stiffness: number
        damping: number
        friction: number
        density: number
        pressureCoupling?: number
        viscosityCoupling?: number
}
type SimulationSettingsExport = {
        density: number
        viscosity: number
        stiffness: number
        nearStiffness: number
        surfaceTension: number
        stepSeconds: number
        gravity: Vec3
        adaptiveTimeStep?: boolean
        eosExponent?: number
        kernel?: FluidKernelName
        fps?: number
        coupling?: CouplingSettings
        pressureCoupling?: number
        viscosityCoupling?: number
        rigidDensity?: number
        rigidFriction?: number
        dem?: DemSimulationSettings
}
type CouplingSettings = {
        pressureCoupling: number
        viscosityCoupling: number
        demRigidStiffness: number
        demRigidDamping: number
        demRigidFriction: number
}
interface SceneFileExport {
        metadata: {
                savedAt: string
                sceneResolution: number
                totalParticles: number
        }
        domain: {
                size: Vec3
                center: Vec3
        }
        simulation?: SimulationSettingsExport
        objects: SceneObjectExport[]
}

const normalizeHalfSize = (half: number[]): Vec3 => [
        half[0] || 1,
        half[1] || 1,
        half[2] || 1,
]
const toHalfSize = (size: number[]): Vec3 => [
        (size[0] || 0) * 0.5,
        (size[1] || 0) * 0.5,
        (size[2] || 0) * 0.5,
]
const toSimulationUnits = (value: number) => value
const toEditorUnits = (value: number) => value
const DEFAULT_GRAVITY: Vec3 = [0, 0, -9.8]
const toSimulationVec3 = (vec: Vec3): Vec3 => [
        toSimulationUnits(vec[0]),
        toSimulationUnits(vec[1]),
        toSimulationUnits(vec[2]),
]
const toEditorVec3 = (vec: Vec3): Vec3 => [
        toEditorUnits(vec[0]),
        toEditorUnits(vec[1]),
        toEditorUnits(vec[2]),
]
const resolveRenderDiameter = (half: number[]) => {
        const [hx, hy, hz] = normalizeHalfSize(half)
        const minHalf = Math.min(hx, hy, hz)
        const renderRadius = minHalf * 0.04
        return renderRadius * 2
}

const simHalfToEditorHalf = (half: number[]): Vec3 => [
        half[0] ?? 0,
        half[1] ?? 0,
        half[2] ?? 0,
]

const buildCameraTarget = (halfSize: number[]): Vec3 => {
        const editorHalf = simHalfToEditorHalf(halfSize)
        return [0, 0, -editorHalf[2] + 0.1]
}

/// <reference types="@webgpu/types" />
async function init() {
        const canvas = document.getElementById('fluidCanvas') as HTMLCanvasElement | null

        if (!canvas) {
                throw new Error('Fluid canvas element not found')
        }

        const buildWebgpuSupportMessage = (detail: string) => [
                `WebGPU is not available (${detail}).`,
                'Supported browsers: Chrome 113+, Edge 113+, Firefox Nightly, and Safari 17+ (experimental).',
                'To enable:',
                '• Chrome/Edge: open chrome://flags/#enable-unsafe-webgpu or edge://flags/#enable-unsafe-webgpu and restart.',
                '• Firefox Nightly: set dom.webgpu.enabled = true in about:config.',
                '• Safari: enable WebGPU in Develop → Experimental Features.',
        ].join('\n')

        const showWebgpuError = (detail: string, error?: unknown) => {
                console.error('WebGPU is not available:', detail, error);
                alert(buildWebgpuSupportMessage(detail));
        };

        if (!navigator.gpu) {
                showWebgpuError('navigator.gpu is missing');
                throw new Error('WebGPU is not available');
        }

        const savedGpuName = localStorage.getItem('doriflow-gpu-preference');

        const getAdapterInfo = async (adapter: GPUAdapter) => {
                const adapterAny = adapter as any;
                if (adapterAny.info) return adapterAny.info;
                if (typeof adapterAny.requestAdapterInfo === 'function') {
                        try {
                                return await adapterAny.requestAdapterInfo();
                        } catch (error) {
                                console.warn('Failed to request adapter info', error);
                        }
                }
                return undefined;
        };

        const getAdapterName = (info?: any) => {
                if (!info || typeof info !== 'object') return 'Unknown GPU';
                if (info?.device) return info.device;
                let vendor = (info.vendor || 'GPU').toLowerCase();
                if (vendor === 'nvidia') vendor = 'NVIDIA';
                else if (vendor === 'intel') vendor = 'Intel';
                else if (vendor === 'amd') vendor = 'AMD';
                else vendor = vendor.charAt(0).toUpperCase() + vendor.slice(1);

                let name = vendor;
                if (info.architecture) {
                        const arch = info.architecture.charAt(0).toUpperCase() + info.architecture.slice(1);
                        name += ` (${arch})`;
                }
                if (info?.description && info.description !== '' && info.description !== info.device) {
                        name += ` - ${info.description}`;
                }
                return name;
        };

        const foundAdapters: { adapter: GPUAdapter, info: any, name: string }[] = [];
        const uniqueNames = new Set<string>();

        const probe = async (pref: GPUPowerPreference) => {
                try {
                        const adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
                        if (adapter) {
                                const info = await getAdapterInfo(adapter);
                                const name = getAdapterName(info);
                                if (!uniqueNames.has(name)) {
                                        uniqueNames.add(name);
                                        foundAdapters.push({ adapter, info, name });
                                }
                        }
                } catch (error) {
                        console.warn(`Failed to request adapter (${pref})`, error);
                }
        };

        await probe('low-power');
        await probe('high-performance');
        if (foundAdapters.length === 0) {
                try {
                        const adapter = await navigator.gpu.requestAdapter();
                        if (adapter) {
                                const info = await getAdapterInfo(adapter);
                                const name = getAdapterName(info);
                                foundAdapters.push({ adapter, info, name });
                                uniqueNames.add(name);
                        }
                } catch (error) {
                        console.warn('Failed to request default adapter', error);
                }
        }

        if (foundAdapters.length === 0) {
                showWebgpuError('no compatible GPU adapter found');
                throw new Error('No compatible GPU adapter found');
        }

        let activeAdapter: GPUAdapter = foundAdapters[0].adapter;
        if (foundAdapters.length > 1) {
                activeAdapter = foundAdapters[foundAdapters.length - 1].adapter;
        }

        if (savedGpuName) {
                const match = foundAdapters.find(a => a.name === savedGpuName);
                if (match) {
                        activeAdapter = match.adapter;
                }
        }

        const adapter = activeAdapter;
        const activeInfo = await getAdapterInfo(adapter);
        const activeName = getAdapterName(activeInfo);
        console.log(`Using GPU: ${activeName}`);

        console.log('Adapter limits:', adapter.limits)

        let device: GPUDevice;
        try {
                device = await adapter.requestDevice({
                        requiredLimits: {
                                maxBufferSize: adapter.limits.maxBufferSize,
                                maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
                        },
                } as GPUDeviceDescriptor)
        } catch (error) {
                showWebgpuError('failed to request GPU device', error);
                throw error;
        }
        const context = canvas.getContext('webgpu') as GPUCanvasContext
        if (!context) {
                showWebgpuError('failed to get WebGPU canvas context');
                throw new Error('WebGPU canvas context unavailable');
        }

        let devicePixelRatio = 0.7
        canvas.width = devicePixelRatio * canvas.clientWidth

        const presentationFormat = navigator.gpu.getPreferredCanvasFormat()

        context.configure({
                device,
                format: presentationFormat,
        })

        return { canvas, device, presentationFormat, context, foundAdapters, activeName }
}

async function main() {


        let initResult: Awaited<ReturnType<typeof init>>;
        try {
                initResult = await init();
        } catch (error) {
                console.error('Failed to initialize WebGPU', error);
                return;
        }
        const { canvas, device, presentationFormat, context, foundAdapters, activeName } = initResult;
        console.log("initialization done")





        const particlesBuffer = device.createBuffer({
                label: 'particles buffer',
                size: fluidParticleStructSize * numParticlesMax,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        })
        const particlesRenderBuffer = device.createBuffer({
                label: 'position buffer',
                size: POSVEL_STRIDE_BYTES * numParticlesMax,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        })
        const posvelReadback = device.createBuffer({
                label: 'posvel readback buffer',
                size: POSVEL_STRIDE_BYTES * numParticlesMax,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
        let rigidBodyReadback: GPUBuffer | null = null
        let rigidBodyReadbackSize = 0
        const forceComponentReadback = device.createBuffer({
                label: 'force component readback buffer',
                size: FORCE_COMPONENT_STRIDE_BYTES * numParticlesMax,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })



        console.log("buffer allocating done")

        const fluidFov = 45 * Math.PI / 180
        const initialDomainSize: Vec3 = [4, 4, 4]
        const initialSimulationDomainSize = toSimulationVec3(initialDomainSize)
        const initialDomainHalfSize: Vec3 = [
                initialSimulationDomainSize[0] * 0.5,
                initialSimulationDomainSize[1] * 0.5,
                initialSimulationDomainSize[2] * 0.5,
        ]
        const fluidDiameter = resolveRenderDiameter(initialDomainHalfSize)
        let navigatorFluidRadius = fluidDiameter * 0.5
        const fluidZoomRate = 0.05
        const fluidSimulator = new FluidSimulator(particlesBuffer, particlesRenderBuffer, fluidDiameter, device)

        const rigidSimulator = new RigidBodySimulator(particlesRenderBuffer, device)
        const demSimulator = new DEMSimulator(particlesBuffer, particlesRenderBuffer, fluidDiameter, device)
        rigidSimulator.setDomainSize(initialSimulationDomainSize)

        const refreshCouplingResources = () => {
                const fluidNeighbors = fluidSimulator.getNeighborViews()
                const demNeighbors = demSimulator.getNeighborViews()
                const rigidNeighbors = rigidSimulator.getFluidNeighborResources()
                rigidSimulator.setNeighborResources({
                        ...fluidNeighbors,
                        demSortedBuffer: demNeighbors.sortedParticlesBuffer,
                        demPrefixSumBuffer: demNeighbors.cellCountsBuffer,
                        demEnvironmentBuffer: demNeighbors.gridEnvironmentBuffer,
                        demParamsBuffer: demNeighbors.simulationParametersBuffer,
                })
                fluidSimulator.attachDemNeighbors(demNeighbors)
                fluidSimulator.attachRigidNeighbors(rigidNeighbors)
                demSimulator.setCouplingResources({
                        fluidSortedBuffer: fluidNeighbors.sortedParticlesBuffer,
                        fluidPrefixSum: fluidNeighbors.cellCountsBuffer,
                        fluidEnvironment: fluidNeighbors.gridEnvironmentBuffer,
                        fluidParameters: fluidNeighbors.fluidParametersBuffer,
                        rigidParameters: rigidSimulator.getParamsBuffer(),
                })
        }
        refreshCouplingResources()
        rigidSimulator.setStepSeconds(fluidSimulator.stepSeconds)
        demSimulator.setStepSeconds(fluidSimulator.stepSeconds)
        fluidSimulator.onStepChanged((dt) => {
                rigidSimulator.setStepSeconds(dt)
                demSimulator.setStepSeconds(dt)
        })

        console.log("simulator initialization done")



        const particleCountForm = document.getElementById('particle-count-form') as HTMLFormElement | null;
        const particleInput = document.getElementById('particle-count-input') as HTMLInputElement | null;
        const particleFeedback = document.getElementById('particle-count-feedback') as HTMLSpanElement | null;
        const particleTotalLabel = document.getElementById('particle-total') as HTMLParagraphElement | null;
        const domainSizeLabel = document.getElementById('domain-size-label') as HTMLParagraphElement | null;
        const sceneInfoFluidRow = document.getElementById('scene-info-fluid-row') as HTMLDivElement | null;
        const sceneInfoFluidLabel = document.getElementById('scene-info-fluid') as HTMLSpanElement | null;
        const sceneInfoSolidRow = document.getElementById('scene-info-solid-row') as HTMLDivElement | null;
        const sceneInfoSolidLabel = document.getElementById('scene-info-solid') as HTMLSpanElement | null;
        const sceneInfoDemRow = document.getElementById('scene-info-dem-row') as HTMLDivElement | null;
        const sceneInfoDemLabel = document.getElementById('scene-info-dem') as HTMLSpanElement | null;
        const navigatorParticleButton = document.getElementById('navigator-particles-button') as HTMLButtonElement | null;
        const navigatorParticlePanel = document.getElementById('navigator-particles-panel') as HTMLDivElement | null;
        const navigatorParticleTotal = document.getElementById('navigator-particle-total') as HTMLSpanElement | null;
        const navigatorParticleFluidRow = document.getElementById('navigator-particle-fluid-row') as HTMLDivElement | null;
        const navigatorParticleFluidLabel = document.getElementById('navigator-particle-fluid') as HTMLSpanElement | null;
        const navigatorParticleSolidRow = document.getElementById('navigator-particle-solid-row') as HTMLDivElement | null;
        const navigatorParticleSolidLabel = document.getElementById('navigator-particle-solid') as HTMLSpanElement | null;
        const navigatorParticleDemRow = document.getElementById('navigator-particle-dem-row') as HTMLDivElement | null;
        const navigatorParticleDemLabel = document.getElementById('navigator-particle-dem') as HTMLSpanElement | null;
        const densityInput = document.getElementById('fluid-density') as HTMLInputElement | null;
        const timeStepInput = document.getElementById('simulation-timestep') as HTMLInputElement | null;
        const adaptiveTimeStepCheckbox = document.getElementById('adaptive-timestep') as HTMLInputElement | null;
        const gravityInputs = Array.from(
                document.querySelectorAll('#simulation-gravity-inputs input'),
        ) as HTMLInputElement[];
        const viscosityInput = document.getElementById('fluid-viscosity') as HTMLInputElement | null;
        const surfaceTensionInput = document.getElementById('fluid-surface-tension') as HTMLInputElement | null;
        const stiffnessInput = document.getElementById('fluid-stiffness') as HTMLInputElement | null;
        const eosExponentInput = document.getElementById('fluid-eos') as HTMLInputElement | null;
        const fluidKernelSelect = document.getElementById('fluid-kernel') as HTMLSelectElement | null;

        const formatTimeStepMs = (value: number) => value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
        const MIN_TIME_STEP_MS = MIN_TIME_STEP * 1000
        const MAX_TIME_STEP_MS = MAX_TIME_STEP * 1000
        const clampTimeStepMs = (value: number) => {
                const fallback = fluidSimulator.stepSeconds * 1000
                if (!Number.isFinite(value)) {
                        return fallback
                }
                return Math.min(Math.max(value, MIN_TIME_STEP_MS), MAX_TIME_STEP_MS)
        }

        const readTimeStepSeconds = () => {
                const rawMs = timeStepInput ? Number(timeStepInput.value) : fluidSimulator.stepSeconds * 1000
                const clampedMs = clampTimeStepMs(rawMs)
                if (timeStepInput) {
                        timeStepInput.value = formatTimeStepMs(clampedMs)
                }
                return clampedMs / 1000
        }

        const syncTimeStepInput = (seconds: number) => {
                const ms = clampTimeStepMs(seconds * 1000)
                if (timeStepInput) {
                        timeStepInput.value = formatTimeStepMs(ms)
                }
        }

        let simulationGravity: Vec3 = [...DEFAULT_GRAVITY]
        const syncGravityInputs = (gravity: Vec3) => {
                if (gravityInputs.length !== 3) {
                        return
                }
                gravityInputs[0].value = gravity[0].toString()
                gravityInputs[1].value = gravity[1].toString()
                gravityInputs[2].value = gravity[2].toString()
        }

        const readGravityInputs = (): Vec3 => {
                if (gravityInputs.length !== 3) {
                        return simulationGravity
                }
                const values = gravityInputs.map((input, index) => {
                        const raw = Number(input.value)
                        if (!Number.isFinite(raw)) {
                                return simulationGravity[index]
                        }
                        return raw
                })
                return [values[0], values[1], values[2]]
        }
        let sceneEditorHandle: SceneEditorHandle | null = null
        const applySimulationGravity = (gravity: Vec3) => {
                simulationGravity = gravity
                syncGravityInputs(gravity)
                fluidSimulator.setGravity(gravity)
                demSimulator.setGravity(gravity)
                rigidSimulator.setGravity(gravity)
                sceneEditorHandle?.setGravity(gravity)
        }
        const couplingSettingsPanel = document.getElementById('coupling-settings-panel') as HTMLElement | null;
        const couplingSettingsToggle = document.getElementById('coupling-settings-toggle') as HTMLButtonElement | null;
        const couplingPressureInput = document.getElementById('coupling-pressure') as HTMLInputElement | null;
        const couplingViscosityInput = document.getElementById('coupling-viscosity') as HTMLInputElement | null;
        const couplingPressureFluidRigidInput = document.getElementById('coupling-pressure-fluid-rigid') as HTMLInputElement | null;
        const couplingViscosityFluidRigidInput = document.getElementById('coupling-viscosity-fluid-rigid') as HTMLInputElement | null;
        const couplingDemRigidStiffnessInput = document.getElementById('coupling-dem-rigid-stiffness') as HTMLInputElement | null;
        const couplingDemRigidDampingInput = document.getElementById('coupling-dem-rigid-damping') as HTMLInputElement | null;
        const couplingDemRigidFrictionInput = document.getElementById('coupling-dem-rigid-friction') as HTMLInputElement | null;
        const couplingFluidDemGroup = document.getElementById('coupling-fluid-dem-group') as HTMLDivElement | null;
        const couplingFluidRigidGroup = document.getElementById('coupling-fluid-rigid-group') as HTMLDivElement | null;
        const couplingDemRigidGroup = document.getElementById('coupling-dem-rigid-group') as HTMLDivElement | null;
        const couplingActivePhasesLabel = document.getElementById('coupling-active-phases') as HTMLParagraphElement | null;
        const demStiffnessInput = document.getElementById('dem-stiffness') as HTMLInputElement | null;
        const demDampingInput = document.getElementById('dem-damping') as HTMLInputElement | null;
        const demFrictionInput = document.getElementById('dem-friction') as HTMLInputElement | null;
        const demDensityInput = document.getElementById('dem-density') as HTMLInputElement | null;
        const simulationSettingsPanel = document.getElementById('simulation-settings-panel') as HTMLElement | null;
        const simulationSettingsToggle = document.getElementById('simulation-settings-toggle') as HTMLButtonElement | null;
        const demSettingsPanel = document.getElementById('dem-settings-panel') as HTMLElement | null;
        const demSettingsToggle = document.getElementById('dem-settings-toggle') as HTMLButtonElement | null;
        const rigidSettingsPanel = document.getElementById('rigid-settings-panel') as HTMLElement | null;
        const rigidSettingsToggle = document.getElementById('rigid-settings-toggle') as HTMLButtonElement | null;
        const clothSettingsPanel = document.getElementById('cloth-settings-panel') as HTMLElement | null;
        const rigidLinearDampingInput = document.getElementById('rigid-linear-damping') as HTMLInputElement | null;
        const rigidAngularDampingInput = document.getElementById('rigid-angular-damping') as HTMLInputElement | null;
        const rigidFrictionInput = document.getElementById('rigid-friction') as HTMLInputElement | null;
        const rigidRestitutionInput = document.getElementById('rigid-restitution') as HTMLInputElement | null;
        const rigidDensityInput = document.getElementById('rigid-density') as HTMLInputElement | null;
        const fluidContainer = document.getElementById('fluid-container') as HTMLElement | null;
        const workspace = document.getElementById('workspace') as HTMLElement | null;
        const objectsResizer = document.getElementById('objects-resizer') as HTMLElement | null;
        const timelineResizer = document.getElementById('timeline-resizer') as HTMLElement | null;
        const appShell = document.getElementById('app-shell') as HTMLElement | null;
        const liveParticlesToggle = document.getElementById('live-particles') as HTMLInputElement | null;
        const liveToggleHint = document.getElementById('live-toggle-hint') as HTMLSpanElement | null;
        const fileMenuButton = document.getElementById('file-menu-button') as HTMLButtonElement | null;
        const fileMenuDropdown = document.getElementById('file-menu-dropdown') as HTMLDivElement | null;

        const tutorialMenuButton = document.getElementById('tutorial-menu-button') as HTMLButtonElement | null;
        const tutorialMenuDropdown = document.getElementById('tutorial-menu-dropdown') as HTMLDivElement | null;
        const tutorialWalkthroughBtn = document.getElementById('tutorial-walkthrough-btn') as HTMLButtonElement | null;
        const tutorialShortcutsBtn = document.getElementById('tutorial-shortcuts-btn') as HTMLButtonElement | null;
        const bugReportMenuButton = document.getElementById('bug-report-menu-button') as HTMLButtonElement | null;
        const bugReportDropdown = document.getElementById('bug-report-menu-dropdown') as HTMLDivElement | null;
        const helpModal = document.getElementById('help-modal') as HTMLDivElement | null;
        const helpModalClose = document.getElementById('help-modal-close') as HTMLButtonElement | null;

        const tutorialOverlay = document.getElementById('tutorial-overlay') as HTMLDivElement | null;
        const tutorialHighlight = document.getElementById('tutorial-highlight') as HTMLDivElement | null;
        const tutorialTitle = document.getElementById('tutorial-title') as HTMLHeadingElement | null;
        const tutorialStepLabel = document.getElementById('tutorial-step') as HTMLSpanElement | null;
        const tutorialDescription = document.getElementById('tutorial-description') as HTMLParagraphElement | null;
        const tutorialPrevButton = document.getElementById('tutorial-prev') as HTMLButtonElement | null;
        const tutorialNextButton = document.getElementById('tutorial-next') as HTMLButtonElement | null;
        const tutorialExitButton = document.getElementById('tutorial-exit') as HTMLButtonElement | null;
        const navigatorSettingsOpen = document.getElementById('navigator-settings-open') as HTMLButtonElement | null;
        const navigatorSettingsModal = document.getElementById('navigator-settings-modal') as HTMLDivElement | null;
        const navigatorSettingsClose = document.getElementById('navigator-settings-close') as HTMLButtonElement | null;
        const navigatorBackgroundInput = document.getElementById('navigator-background-color') as HTMLInputElement | null;
        const navigatorGridColorInput = document.getElementById('navigator-grid-color') as HTMLInputElement | null;
        const navigatorAxisColorInput = document.getElementById('navigator-axis-color') as HTMLInputElement | null;
        const navigatorGridOpacityInput = document.getElementById('navigator-grid-opacity') as HTMLInputElement | null;
        const navigatorGridOpacityValue = document.getElementById('navigator-grid-opacity-value') as HTMLSpanElement | null;
        const navigatorGridThicknessInput = document.getElementById('navigator-grid-thickness') as HTMLInputElement | null;
        const navigatorGridThicknessValue = document.getElementById('navigator-grid-thickness-value') as HTMLSpanElement | null;
        const navigatorThemeReset = document.getElementById('navigator-theme-initialize') as HTMLButtonElement | null;
        const navigatorFitButton = document.getElementById('navigator-fit-button') as HTMLButtonElement | null;
        const settingsMenuButton = document.getElementById('settings-menu-button') as HTMLButtonElement | null;
        const settingsMenuDropdown = document.getElementById('settings-menu-dropdown') as HTMLDivElement | null;
        const viewMenuButton = document.getElementById('view-menu-button') as HTMLButtonElement | null;
        const viewMenuDropdown = document.getElementById('view-menu-dropdown') as HTMLDivElement | null;
        const cameraProjectionSelect = document.getElementById('camera-projection-select') as HTMLSelectElement | null;
        const fluidMeshPanel = document.getElementById('fluid-mesh-panel') as HTMLDivElement | null;
        const granularMeshPanel = document.getElementById('granular-mesh-panel') as HTMLDivElement | null;
        const computeControls = document.querySelector('.compute-controls') as HTMLDivElement | null;
        const computationPanel = document.getElementById('computation-panel') as HTMLDivElement | null;
        const computeStatus = document.getElementById('compute-status') as HTMLDivElement | null;
        const computeStatusText = document.getElementById('compute-status-text') as HTMLSpanElement | null;
        const computeStatusPercent = document.getElementById('compute-status-percent') as HTMLSpanElement | null;
        const computeProgressBar = document.getElementById('compute-progress-bar') as HTMLDivElement | null;
        const phaseColorToggle = document.getElementById('phase-color-toggle') as HTMLButtonElement | null;
        const phaseColorPopover = document.getElementById('phase-color-popover') as HTMLDivElement | null;
        const phaseColorClose = document.getElementById('phase-color-close') as HTMLButtonElement | null;
        const fluidMinPicker = document.getElementById('fluid-min-picker') as HTMLDivElement | null;
        const fluidMaxPicker = document.getElementById('fluid-max-picker') as HTMLDivElement | null;
        const demMinPicker = document.getElementById('dem-min-picker') as HTMLDivElement | null;
        const demMaxPicker = document.getElementById('dem-max-picker') as HTMLDivElement | null;
        const fluidVelocityMinInput = document.getElementById('fluid-velocity-min') as HTMLInputElement | null;
        const fluidVelocityMaxInput = document.getElementById('fluid-velocity-max') as HTMLInputElement | null;
        const demVelocityMinInput = document.getElementById('dem-velocity-min') as HTMLInputElement | null;
        const demVelocityMaxInput = document.getElementById('dem-velocity-max') as HTMLInputElement | null;
        const fluidVelocityMinLabel = document.getElementById('fluid-velocity-min-label') as HTMLSpanElement | null;
        const fluidVelocityMaxLabel = document.getElementById('fluid-velocity-max-label') as HTMLSpanElement | null;
        const demVelocityMinLabel = document.getElementById('dem-velocity-min-label') as HTMLSpanElement | null;
        const demVelocityMaxLabel = document.getElementById('dem-velocity-max-label') as HTMLSpanElement | null;
        const fluidVelocityBar = document.getElementById('fluid-velocity-bar') as HTMLDivElement | null;
        const fluidVelocityFill = document.getElementById('fluid-velocity-fill') as HTMLDivElement | null;
        const demVelocityBar = document.getElementById('dem-velocity-bar') as HTMLDivElement | null;
        const demVelocityFill = document.getElementById('dem-velocity-fill') as HTMLDivElement | null;
        const fluidVelocityAutoButton = document.getElementById('fluid-velocity-auto') as HTMLButtonElement | null;
        const demVelocityAutoButton = document.getElementById('dem-velocity-auto') as HTMLButtonElement | null;
        const rigidColorSelect = document.getElementById('rigid-color-scheme') as HTMLSelectElement | null;
        const outputPathInput = document.getElementById('output-path') as HTMLInputElement | null;
        const chooseOutputPathButton = document.getElementById('choose-output-path') as HTMLButtonElement | null;
        const outputPathHint = document.getElementById('output-path-hint') as HTMLParagraphElement | null;
        const saveSceneButton = document.getElementById('save-scene-json') as HTMLButtonElement | null;
        const openSceneButton = document.getElementById('open-scene-json') as HTMLButtonElement | null;
        const themeToggle = document.getElementById('theme-toggle') as HTMLButtonElement | null;
        const gpuSelectionSelect = document.getElementById('gpu-selection') as HTMLSelectElement | null;
        const gpuUsageInput = document.getElementById('gpu-usage') as HTMLInputElement | null;
        const gpuUsageValue = document.getElementById('gpu-usage-value') as HTMLSpanElement | null;
        const exportStartFrameInput = document.getElementById('export-start-frame') as HTMLInputElement | null;
        const exportEndFrameInput = document.getElementById('export-end-frame') as HTMLInputElement | null;
        const exportFpsInput = document.getElementById('export-fps') as HTMLInputElement | null;
        const exportVelocityCheckbox = document.getElementById('export-velocity') as HTMLInputElement | null;
        const exportPressureForceCheckbox = document.getElementById('export-pressure-force') as HTMLInputElement | null;
        const exportViscousForceCheckbox = document.getElementById('export-viscous-force') as HTMLInputElement | null;
        const exportMeshCheckbox = document.getElementById('export-mesh') as HTMLInputElement | null;
        const pauseExportButton = document.getElementById('pause-export') as HTMLButtonElement | null;
        const cancelExportButton = document.getElementById('cancel-export') as HTMLButtonElement | null;
        const exportButton = document.getElementById('compute-export') as HTMLButtonElement | null;
        const solverUsageList = document.getElementById('solver-usage-list') as HTMLUListElement | null;
        const solverDominantLabel = document.getElementById('solver-dominant-label') as HTMLSpanElement | null;
        const couplingWarning = document.getElementById('coupling-warning') as HTMLDivElement | null;
        const navigatorVelocityWarning = document.getElementById('navigator-velocity-warning') as HTMLDivElement | null;
        const navigatorVelocityWarningText = document.getElementById('navigator-velocity-warning-text') as HTMLSpanElement | null;
        const navigatorVelocityWarningClose = document.getElementById('navigator-velocity-warning-close') as HTMLButtonElement | null;
        const timelineResetCacheButton = document.getElementById('timeline-reset-cache') as HTMLButtonElement | null;
        let rigidBodyDensity = Number.isFinite(Number(rigidDensityInput?.value))
                ? Number(rigidDensityInput?.value)
                : DEFAULT_REST_DENSITY;

        if (gpuSelectionSelect && foundAdapters) {
                gpuSelectionSelect.innerHTML = '';
                foundAdapters.forEach((adapterObj) => {
                        const option = document.createElement('option');
                        option.value = adapterObj.name;
                        option.textContent = adapterObj.name;
                        if (adapterObj.name === activeName) {
                                option.selected = true;
                        }
                        gpuSelectionSelect.appendChild(option);
                });

                gpuSelectionSelect.addEventListener('change', () => {
                        const selectedDevice = gpuSelectionSelect.value;
                        if (selectedDevice) {
                                localStorage.setItem('doriflow-gpu-preference', selectedDevice);
                                window.location.reload();
                        }
                });
        }

        if (gpuUsageInput && gpuUsageValue) {
                const updateGpuUsageDisplay = () => {
                        gpuUsageValue.textContent = `${gpuUsageInput.value}%`;
                };
                updateGpuUsageDisplay();

                gpuUsageInput.addEventListener('input', updateGpuUsageDisplay);
        }
        let pendingParticleCount: number | null = null;
        if (particleInput) {
                particleInput.max = numParticlesMax.toString();
        }

        const findHintTarget = (hint: HTMLElement): HTMLElement | null => {
                const interactiveSelector = 'input, select, textarea, button';
                const sibling = hint.previousElementSibling as HTMLElement | null;
                if (sibling?.matches(interactiveSelector)) {
                        return sibling;
                }
                if (sibling instanceof HTMLLabelElement && sibling.htmlFor) {
                        const labeled = document.getElementById(sibling.htmlFor) as HTMLElement | null;
                        if (labeled?.matches(interactiveSelector)) {
                                return labeled;
                        }
                }
                const contained = hint.parentElement?.querySelector(interactiveSelector) as HTMLElement | null;
                return contained ?? null;
        };

        const moveHintsToTooltips = () => {
                document.querySelectorAll<HTMLElement>('.hint-text').forEach((hint) => {
                        const message = hint.textContent?.trim();
                        const target = findHintTarget(hint);
                        if (message && target) {
                                if (!target.getAttribute('title')) {
                                        target.setAttribute('title', message);
                                }
                                if (!target.getAttribute('aria-label')) {
                                        target.setAttribute('aria-label', message);
                                }
                        }
                        hint.remove();
                });
        };

        moveHintsToTooltips();

        const setNavigatorParticlesOpen = (open: boolean) => {
                if (navigatorParticlePanel) {
                        navigatorParticlePanel.classList.toggle('hidden', !open)
                        navigatorParticlePanel.setAttribute('aria-hidden', open ? 'false' : 'true')
                }
                if (navigatorParticleButton) {
                        navigatorParticleButton.setAttribute('aria-expanded', open ? 'true' : 'false')
                        navigatorParticleButton.title = open ? 'Hide particle counts' : 'Show particle counts'
                        navigatorParticleButton.setAttribute('aria-label', navigatorParticleButton.title)
                        navigatorParticleButton.innerHTML = open
                                ? '<i class="fa-solid fa-chevron-up" aria-hidden="true"></i>'
                                : '<i class="fa-solid fa-chevron-down" aria-hidden="true"></i>'
                }
        }

        setNavigatorParticlesOpen(true)

        navigatorParticleButton?.addEventListener('click', (event) => {
                event.stopPropagation()
                const isOpen = navigatorParticlePanel?.classList.contains('hidden') === false
                setNavigatorParticlesOpen(!isOpen)
        })

        const applyTheme = (theme: 'light' | 'dark') => {
                document.documentElement.dataset.theme = theme;
                if (themeToggle) {
                        themeToggle.setAttribute('aria-pressed', theme === 'light' ? 'true' : 'false');
                        themeToggle.textContent = theme === 'light' ? 'Dark Mode' : 'Light Mode';
                }
        };

        const savedTheme = (typeof localStorage !== 'undefined'
                ? (localStorage.getItem('doriflow-theme') as 'light' | 'dark' | null)
                : null) ?? 'dark';
        applyTheme(savedTheme);

        themeToggle?.addEventListener('click', () => {
                const nextTheme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
                applyTheme(nextTheme as 'light' | 'dark');
                try {
                        localStorage.setItem('doriflow-theme', nextTheme);
                } catch (error) {
                        console.warn('Unable to persist theme preference', error);
                }
        });

        type NavigatorThemeState = {
                backgroundColor: string;
                gridColor: string;
                axisColor: string;
                gridOpacity: number;
                gridThickness: number;
        };

        const DEFAULT_NAVIGATOR_THEME: NavigatorThemeState = {
                backgroundColor: '#080812',
                gridColor: '#3ba7ff',
                axisColor: '#ffffff',
                gridOpacity: 0.35,
                gridThickness: 1,
        };

        let navigatorThemeState: NavigatorThemeState = { ...DEFAULT_NAVIGATOR_THEME };
        let navigatorAxisColorTouched = false;
        let hasSavedNavigatorTheme = false;

        const formatGridOpacity = (value: number) => `${Math.round(value * 100)}%`;
        const formatGridThickness = (value: number) => `${value}px`;

        const updateNavigatorThemePreview = (partial: Partial<NavigatorThemeState>) => {
                navigatorThemeState = { ...navigatorThemeState, ...partial };
                if (partial.axisColor !== undefined) {
                        navigatorAxisColorTouched = true;
                }
                if (sceneEditorHandle) {
                        const themePayload: Partial<NavigatorThemeState> = { ...partial };
                        if (partial.axisColor === undefined) {
                                delete themePayload.axisColor;
                        }
                        sceneEditorHandle.setNavigatorTheme(themePayload);
                }
                try {
                        const themeToStore: Partial<NavigatorThemeState> = {
                                backgroundColor: navigatorThemeState.backgroundColor,
                                gridColor: navigatorThemeState.gridColor,
                                gridOpacity: navigatorThemeState.gridOpacity,
                                gridThickness: navigatorThemeState.gridThickness,
                        };
                        if (navigatorAxisColorTouched) {
                                themeToStore.axisColor = navigatorThemeState.axisColor;
                        }
                        localStorage.setItem('doriflow-navigator-theme', JSON.stringify(themeToStore));
                } catch (error) {
                        console.warn('Unable to persist navigator theme', error);
                }
        };

        const syncNavigatorThemeInputs = (theme: NavigatorThemeState) => {
                if (navigatorBackgroundInput) {
                        navigatorBackgroundInput.value = theme.backgroundColor;
                }
                if (navigatorGridColorInput) {
                        navigatorGridColorInput.value = theme.gridColor;
                }
                if (navigatorAxisColorInput) {
                        navigatorAxisColorInput.value = theme.axisColor;
                }
                if (navigatorGridOpacityInput) {
                        navigatorGridOpacityInput.value = theme.gridOpacity.toString();
                }
                if (navigatorGridOpacityValue) {
                        navigatorGridOpacityValue.textContent = formatGridOpacity(theme.gridOpacity);
                }
                if (navigatorGridThicknessInput) {
                        navigatorGridThicknessInput.value = theme.gridThickness.toString();
                }
                if (navigatorGridThicknessValue) {
                        navigatorGridThicknessValue.textContent = formatGridThickness(theme.gridThickness);
                }
        };

        const loadNavigatorThemeState = () => {
                if (typeof localStorage === 'undefined') {
                        return;
                }
                try {
                        const raw = localStorage.getItem('doriflow-navigator-theme');
                        if (!raw) {
                                return;
                        }
                        hasSavedNavigatorTheme = true;
                        const parsed = JSON.parse(raw) as Partial<NavigatorThemeState>;
                        navigatorAxisColorTouched = typeof parsed.axisColor === 'string';
                        navigatorThemeState = {
                                ...navigatorThemeState,
                                ...parsed,
                        };
                } catch (error) {
                        console.warn('Unable to load navigator theme', error);
                }
        };

        loadNavigatorThemeState();
        syncNavigatorThemeInputs(navigatorThemeState);

        const closeFileMenu = () => {
                fileMenuDropdown?.classList.add('hidden');
                fileMenuButton?.setAttribute('aria-expanded', 'false');
        };

        const closeViewMenu = () => {
                viewMenuDropdown?.classList.add('hidden');
                viewMenuButton?.setAttribute('aria-expanded', 'false');
        };



        const closeHelpMenu = () => {
                helpModal?.classList.add('hidden');
                document.body.classList.remove('modal-open');
        };

        const closeTutorialMenu = () => {
                tutorialMenuDropdown?.classList.add('hidden');
                tutorialMenuButton?.setAttribute('aria-expanded', 'false');
        };

        const closeBugReportMenu = () => {
                bugReportDropdown?.classList.add('hidden');
                bugReportMenuButton?.setAttribute('aria-expanded', 'false');
        };

        const openBugReportMenu = () => {
                closeFileMenu();

                closeHelpMenu();
                closeViewMenu();
                closeSettingsMenu();
                closeNavigatorSettingsMenu();
                bugReportDropdown?.classList.remove('hidden');
                bugReportMenuButton?.setAttribute('aria-expanded', 'true');
        };

        const openHelpMenu = () => {
                closeFileMenu();

                closeTutorialMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeSettingsMenu();
                closeNavigatorSettingsMenu();
                helpModal?.classList.remove('hidden');
                document.body.classList.add('modal-open');
        };

        const openTutorialMenu = () => {
                closeFileMenu();

                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeSettingsMenu();
                closeNavigatorSettingsMenu();
                tutorialMenuDropdown?.classList.remove('hidden');
                tutorialMenuButton?.setAttribute('aria-expanded', 'true');
        };
        const closeNavigatorSettingsMenu = () => {
                navigatorSettingsModal?.classList.add('hidden');
                navigatorSettingsOpen?.setAttribute('aria-expanded', 'false');
                document.body.classList.remove('modal-open');
        };

        const openNavigatorSettingsMenu = () => {
                closeFileMenu();

                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeSettingsMenu();
                navigatorSettingsModal?.classList.remove('hidden');
                navigatorSettingsOpen?.setAttribute('aria-expanded', 'true');
                document.body.classList.add('modal-open');
        };
        const openFileMenu = () => {

                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeSettingsMenu();
                fileMenuDropdown?.classList.remove('hidden');
                fileMenuButton?.setAttribute('aria-expanded', 'true');
        };

        const openViewMenu = () => {
                closeFileMenu();
                closeHelpMenu();
                closeBugReportMenu();
                closeSettingsMenu();
                viewMenuDropdown?.classList.remove('hidden');
                viewMenuButton?.setAttribute('aria-expanded', 'true');
        };

        const openSettingsMenu = () => {
                closeFileMenu();
                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                settingsMenuDropdown?.classList.remove('hidden');
                settingsMenuButton?.setAttribute('aria-expanded', 'true');
        };

        const setPanelExpanded = (panelId: string, expanded: boolean) => {
                const panel = document.getElementById(panelId);
                if (!panel) {
                        return;
                }
                panel.classList.toggle('collapsed', !expanded);
        };

        const tutorialSteps = [
                {
                        title: 'Scene presets',
                        description: 'Load preset scenes or import CAD starting points.',
                        target: '#scene-presets-panel',
                        panelId: 'scene-presets-panel',
                        onEnter: () => setPanelExpanded('scene-presets-panel', true),
                },
                {
                        title: '[1] Objects',
                        description: 'Create, select, and organize objects in your scene.',
                        target: '#objects-panel-card',
                        panelId: 'objects-panel-card',
                        onEnter: () => setPanelExpanded('objects-panel-card', true),
                },
                {
                        title: '[2] Main Simulation',
                        description: 'Set global resolution, timestep, and solver behavior for the scene.',
                        target: '#main-simulation-panel',
                        panelId: 'main-simulation-panel',
                        onEnter: () => setPanelExpanded('main-simulation-panel', true),
                },
                {
                        title: '[3] Compute & Export',
                        description: 'Run simulation, set export frequency/channels, and save output.',
                        target: '#computation-panel',
                        panelId: 'computation-panel',
                        onEnter: () => setPanelExpanded('computation-panel', true),
                },
                {
                        title: '[4] Mesh',
                        description: 'Control realtime mesh generation settings for fluid and granular phases.',
                        target: '#mesh-panel',
                        panelId: 'mesh-panel',
                        onEnter: () => setPanelExpanded('mesh-panel', true),
                },
                {
                        title: 'Toolbar: File',
                        description: 'Open and save scenes or import CAD files.',
                        target: '#file-menu-wrapper',
                        onEnter: () => openFileMenu(),
                },

                {
                        title: 'Toolbar: View',
                        description: 'Adjust the viewport clip range for navigation.',
                        target: '#view-menu-wrapper',
                        onEnter: () => openViewMenu(),
                },
                {
                        title: 'Toolbar: Settings',
                        description: 'Change pivot behavior, move selections, and switch themes.',
                        target: '#settings-menu-wrapper',
                        onEnter: () => openSettingsMenu(),
                },
                {
                        title: 'Toolbar: Tutorial',
                        description: 'Start the UI walkthrough or review keyboard shortcuts anytime.',
                        target: '#tutorial-menu-wrapper',
                        onEnter: () => openTutorialMenu(),
                },
                {
                        title: 'Toolbar: Bug Report',
                        description: 'Found a bug or have a suggestion? Open the Bug Report menu to visit our GitHub repository.',
                        target: '#bug-report-menu-wrapper',
                        onEnter: () => openBugReportMenu(),
                },
                {
                        title: 'Live preview',
                        description: 'Toggle Live to preview the live surface mesh before a full compute run.',
                        target: '#live-particles',
                },
                {
                        title: 'Velocity gradients',
                        description: 'Open phase colors to inspect velocity gradients by phase.',
                        target: '#phase-color-popover',
                        onEnter: () => {
                                if (phaseColorPopover?.classList.contains('hidden')) {
                                        phaseColorToggle?.click();
                                }
                        },
                },
                {
                        title: 'Object opacity',
                        description: 'Use the droplet icon to adjust object, particle, and mesh transparency.',
                        target: '#shading-visibility-panel',
                        onEnter: () => {
                                const toggle = document.getElementById('shading-visibility-toggle') as HTMLButtonElement | null;
                                const panel = document.getElementById('shading-visibility-panel') as HTMLDivElement | null;
                                if (panel && !panel.classList.contains('visible')) {
                                        toggle?.click();
                                }
                        },
                },
                {
                        title: 'Particle info board',
                        description: 'Expand the particle counts to see total and phase breakdowns.',
                        target: '#navigator-particles-button',
                        onEnter: () => {
                                const button = document.getElementById('navigator-particles-button') as HTMLButtonElement | null;
                                if (button?.getAttribute('aria-expanded') === 'false') {
                                        button.click();
                                }
                        },
                },
        ];

        let tutorialIndex = 0;
        let tutorialFrameRequest = 0;

        const clampValue = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

        const positionTutorialPanel = (targetRect: DOMRect | null) => {
                if (!tutorialOverlay || tutorialOverlay.classList.contains('hidden')) {
                        return;
                }
                const panel = tutorialOverlay.querySelector<HTMLElement>('.tutorial-overlay__panel');
                if (!panel) {
                        return;
                }
                const panelRect = panel.getBoundingClientRect();
                let left = (window.innerWidth - panelRect.width) / 2;
                let top = (window.innerHeight - panelRect.height) / 2;
                if (targetRect) {
                        const gap = 16;
                        const rightSpace = window.innerWidth - targetRect.right;
                        const leftSpace = targetRect.left;
                        const bottomSpace = window.innerHeight - targetRect.bottom;
                        const topSpace = targetRect.top;
                        if (rightSpace >= panelRect.width + gap) {
                                left = targetRect.right + gap;
                                top = clampValue(targetRect.top, 16, window.innerHeight - panelRect.height - 16);
                        } else if (leftSpace >= panelRect.width + gap) {
                                left = targetRect.left - panelRect.width - gap;
                                top = clampValue(targetRect.top, 16, window.innerHeight - panelRect.height - 16);
                        } else if (bottomSpace >= panelRect.height + gap) {
                                top = targetRect.bottom + gap;
                                left = clampValue(targetRect.left, 16, window.innerWidth - panelRect.width - 16);
                        } else if (topSpace >= panelRect.height + gap) {
                                top = targetRect.top - panelRect.height - gap;
                                left = clampValue(targetRect.left, 16, window.innerWidth - panelRect.width - 16);
                        }
                }
                panel.style.left = `${Math.max(16, left)}px`;
                panel.style.top = `${Math.max(16, top)}px`;
        };

        const refreshTutorialLayout = () => {
                if (!tutorialOverlay || tutorialOverlay.classList.contains('hidden') || !tutorialHighlight) {
                        return;
                }
                const step = tutorialSteps[tutorialIndex];
                const target = step.target ? (document.querySelector(step.target) as HTMLElement | null) : null;
                if (target) {
                        const rect = target.getBoundingClientRect();
                        const padding = 8;
                        tutorialHighlight.style.display = 'block';
                        tutorialHighlight.style.top = `${rect.top - padding}px`;
                        tutorialHighlight.style.left = `${rect.left - padding}px`;
                        tutorialHighlight.style.width = `${rect.width + padding * 2}px`;
                        tutorialHighlight.style.height = `${rect.height + padding * 2}px`;
                        cancelAnimationFrame(tutorialFrameRequest);
                        tutorialFrameRequest = requestAnimationFrame(() => positionTutorialPanel(rect));
                } else {
                        tutorialHighlight.style.display = 'none';
                        cancelAnimationFrame(tutorialFrameRequest);
                        tutorialFrameRequest = requestAnimationFrame(() => positionTutorialPanel(null));
                }
        };

        let activePanelId: string | null = null;

        const updateTutorialStep = () => {
                if (!tutorialOverlay) {
                        return;
                }
                const step = tutorialSteps[tutorialIndex];
                if (activePanelId && activePanelId !== step.panelId) {
                        setPanelExpanded(activePanelId, false);
                        activePanelId = null;
                }
                if (tutorialTitle) {
                        tutorialTitle.textContent = step.title;
                }
                if (tutorialDescription) {
                        tutorialDescription.textContent = step.description;
                }
                if (tutorialStepLabel) {
                        tutorialStepLabel.textContent = `Step ${tutorialIndex + 1} of ${tutorialSteps.length}`;
                }
                if (tutorialPrevButton) {
                        tutorialPrevButton.disabled = tutorialIndex === 0;
                }
                if (tutorialNextButton) {
                        tutorialNextButton.textContent = tutorialIndex === tutorialSteps.length - 1 ? 'Finish' : 'Next';
                }
                step.onEnter?.();
                if (step.panelId) {
                        activePanelId = step.panelId;
                }
                refreshTutorialLayout();
        };

        const openTutorial = () => {
                if (!tutorialOverlay) {
                        return;
                }
                closeHelpMenu();
                tutorialIndex = 0;
                tutorialOverlay.classList.remove('hidden');
                document.body.classList.add('tutorial-open');
                updateTutorialStep();
        };

        const closeTutorial = () => {
                if (!tutorialOverlay) {
                        return;
                }
                tutorialOverlay.classList.add('hidden');
                document.body.classList.remove('tutorial-open');
                closeFileMenu();

                closeViewMenu();
                closeSettingsMenu();
                closeHelpMenu();
                closeBugReportMenu();
                if (activePanelId) {
                        setPanelExpanded(activePanelId, false);
                        activePanelId = null;
                }
                if (phaseColorPopover && phaseColorToggle) {
                        phaseColorPopover.classList.add('hidden');
                        phaseColorToggle.setAttribute('aria-expanded', 'false');
                }
                const shadingVisibilityPanel = document.getElementById('shading-visibility-panel') as HTMLDivElement | null;
                const shadingVisibilityToggle = document.getElementById('shading-visibility-toggle') as HTMLButtonElement | null;
                if (shadingVisibilityPanel && shadingVisibilityToggle) {
                        shadingVisibilityPanel.classList.remove('visible');
                        shadingVisibilityToggle.setAttribute('aria-expanded', 'false');
                }
        };

        const closeSettingsMenu = () => {
                settingsMenuDropdown?.classList.add('hidden');
                settingsMenuButton?.setAttribute('aria-expanded', 'false');
        };

        const initializeCollapsibles = () => {
                const circleIconPanels = new Set(['computation-panel', 'scene-info-panel', 'objects-panel-card', 'main-simulation-panel'])
                document.querySelectorAll<HTMLElement>('.panel-card').forEach((card) => {
                        const header = card.querySelector('.collapsible-header');
                        const content = card.querySelector('.collapsible-content');
                        if (!header || !content) {
                                return;
                        }

                        let toggle = header.querySelector<HTMLButtonElement>('.collapsible-toggle');
                        if (!toggle) {
                                toggle = document.createElement('button');
                                toggle.type = 'button';
                                toggle.className = 'collapsible-toggle';
                                header.appendChild(toggle);
                        }

                        const useCircleIcon = circleIconPanels.has(card.id)
                        toggle.innerHTML = useCircleIcon
                                ? '<i class="fa-solid fa-circle-chevron-down chevron-icon" aria-hidden="true"></i>'
                                : '<i class="fa-solid fa-chevron-down chevron-icon" aria-hidden="true"></i>'

                        const defaultCollapsed = card.dataset.defaultCollapsed !== 'false'
                        card.classList.toggle('collapsed', defaultCollapsed);

                        const syncState = () => {
                                const collapsed = card.classList.contains('collapsed');
                                toggle?.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
                                content.setAttribute('aria-hidden', collapsed ? 'true' : 'false');
                        };

                        toggle.addEventListener('click', (event) => {
                                event.stopPropagation();
                                card.classList.toggle('collapsed');
                                syncState();
                        });

                        header.addEventListener('click', (event) => {
                                if ((event.target as HTMLElement).closest('.collapsible-toggle')) {
                                        return;
                                }
                                card.classList.toggle('collapsed');
                                syncState();
                        });

                        syncState();
                });
        };



        viewMenuButton?.addEventListener('click', (event) => {
                event.stopPropagation();
                const isOpen = viewMenuDropdown?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeViewMenu();
                        return;
                }
                closeFileMenu();

                closeHelpMenu();
                closeBugReportMenu();
                closeNavigatorSettingsMenu();
                closeSettingsMenu();
                viewMenuDropdown?.classList.remove('hidden');
                viewMenuButton.setAttribute('aria-expanded', 'true');
        });

        fileMenuButton?.addEventListener('click', (event) => {
                event.stopPropagation();
                const isOpen = fileMenuDropdown?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeFileMenu();
                        return;
                }

                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeNavigatorSettingsMenu();
                closeSettingsMenu();
                fileMenuDropdown?.classList.remove('hidden');
                fileMenuButton.setAttribute('aria-expanded', 'true');
        });



        tutorialMenuButton?.addEventListener('click', (event: MouseEvent) => {
                event.stopPropagation();
                const isOpen = tutorialMenuDropdown?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeTutorialMenu();
                        return;
                }
                openTutorialMenu();
        });

        bugReportMenuButton?.addEventListener('click', (event) => {
                event.stopPropagation();
                const isOpen = bugReportDropdown?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeBugReportMenu();
                        return;
                }
                openBugReportMenu();
        });

        bugReportDropdown?.addEventListener('click', (event) => event.stopPropagation());

        navigatorSettingsOpen?.addEventListener('click', (event) => {
                event.stopPropagation();
                const isOpen = navigatorSettingsModal?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeNavigatorSettingsMenu();
                        return;
                }
                openNavigatorSettingsMenu();
                closeSettingsMenu();
        });

        fileMenuDropdown?.addEventListener('click', () => closeFileMenu());

        helpModal?.addEventListener('click', (event) => {
                const target = event.target as HTMLElement;
                if (target.closest('[data-help-close]')) {
                        closeHelpMenu();
                }
        });
        navigatorSettingsModal?.addEventListener('click', (event) => {
                const target = event.target as HTMLElement;
                if (target.closest('[data-navigator-close]')) {
                        closeNavigatorSettingsMenu();
                }
        });
        helpModalClose?.addEventListener('click', () => closeHelpMenu());
        tutorialMenuDropdown?.addEventListener('click', (event: MouseEvent) => event.stopPropagation());
        tutorialWalkthroughBtn?.addEventListener('click', () => {
                closeTutorialMenu();
                openTutorial();
        });
        tutorialShortcutsBtn?.addEventListener('click', () => {
                closeTutorialMenu();
                openHelpMenu();
        });
        navigatorSettingsClose?.addEventListener('click', () => closeNavigatorSettingsMenu());
        navigatorFitButton?.addEventListener('click', () => {
                sceneEditorHandle?.fitNavigatorToScene();
        });
        viewMenuDropdown?.addEventListener('click', (event) => event.stopPropagation());
        settingsMenuDropdown?.addEventListener('click', (event) => event.stopPropagation());

        tutorialPrevButton?.addEventListener('click', () => {
                if (tutorialIndex > 0) {
                        tutorialIndex -= 1;
                        updateTutorialStep();
                }
        });

        tutorialNextButton?.addEventListener('click', () => {
                if (tutorialIndex >= tutorialSteps.length - 1) {
                        closeTutorial();
                        return;
                }
                tutorialIndex += 1;
                updateTutorialStep();
        });

        tutorialExitButton?.addEventListener('click', () => closeTutorial());

        window.addEventListener('resize', () => refreshTutorialLayout());
        window.addEventListener('scroll', () => refreshTutorialLayout(), true);

        settingsMenuButton?.addEventListener('click', (event) => {
                event.stopPropagation();
                const isOpen = settingsMenuDropdown?.classList.contains('hidden') === false;
                if (isOpen) {
                        closeSettingsMenu();
                        return;
                }
                closeFileMenu();

                closeHelpMenu();
                closeBugReportMenu();
                closeViewMenu();
                closeNavigatorSettingsMenu();
                settingsMenuDropdown?.classList.remove('hidden');
                settingsMenuButton.setAttribute('aria-expanded', 'true');
        });

        const pivotPointSelect = document.getElementById('pivot-point') as HTMLSelectElement | null;
        pivotPointSelect?.addEventListener('change', () => {
                if (sceneEditorHandle) {
                        sceneEditorHandle.setPivotPoint(pivotPointSelect.value as 'object' | 'world');
                }
        });

        cameraProjectionSelect?.addEventListener('change', () => {
                if (sceneEditorHandle) {
                        sceneEditorHandle.setCameraProjection(cameraProjectionSelect.value as 'perspective' | 'orthographic');
                }
        });

        const moveSelectionToOriginButton = document.getElementById('move-to-origin') as HTMLButtonElement | null;
        moveSelectionToOriginButton?.addEventListener('click', () => {
                if (sceneEditorHandle) {
                        sceneEditorHandle.moveSelectionToOrigin();
                }
                closeSettingsMenu();
        });

        const closeSurfaceButton = document.getElementById('close-surface') as HTMLButtonElement | null;
        closeSurfaceButton?.addEventListener('click', () => {
                if (sceneEditorHandle) {
                        sceneEditorHandle.closeSelectionSurface();
                }
                closeSettingsMenu();
        });

        const centerOriginComButton = document.getElementById('center-origin-com') as HTMLButtonElement | null;
        centerOriginComButton?.addEventListener('click', () => {
                if (sceneEditorHandle) {
                        sceneEditorHandle.setSelectionOriginToCenterOfMass();
                }
                closeSettingsMenu();
        });

        const voxelizeButton = document.getElementById('voxelize-surface') as HTMLButtonElement | null;
        const voxelizeInput = document.getElementById('voxelize-size') as HTMLInputElement | null;
        voxelizeButton?.addEventListener('click', () => {
                if (sceneEditorHandle) {
                        const value = voxelizeInput ? Number(voxelizeInput.value) : undefined;
                        sceneEditorHandle.voxelizeSelection(Number.isFinite(value!) ? value : undefined);
                }
                closeSettingsMenu();
        });

        const syncNavigatorGridOpacityLabel = (value: number) => {
                if (navigatorGridOpacityValue) {
                        navigatorGridOpacityValue.textContent = formatGridOpacity(value);
                }
        };

        const syncNavigatorGridThicknessLabel = (value: number) => {
                if (navigatorGridThicknessValue) {
                        navigatorGridThicknessValue.textContent = formatGridThickness(value);
                }
        };

        navigatorBackgroundInput?.addEventListener('change', () => {
                updateNavigatorThemePreview({ backgroundColor: navigatorBackgroundInput.value });
        });
        navigatorGridColorInput?.addEventListener('change', () => {
                updateNavigatorThemePreview({ gridColor: navigatorGridColorInput.value });
        });
        navigatorAxisColorInput?.addEventListener('change', () => {
                updateNavigatorThemePreview({ axisColor: navigatorAxisColorInput.value });
        });
        navigatorGridOpacityInput?.addEventListener('input', () => {
                const value = Number(navigatorGridOpacityInput.value);
                if (Number.isFinite(value)) {
                        syncNavigatorGridOpacityLabel(value);
                        updateNavigatorThemePreview({ gridOpacity: value });
                }
        });
        navigatorGridThicknessInput?.addEventListener('input', () => {
                const value = Number(navigatorGridThicknessInput.value);
                if (Number.isFinite(value)) {
                        syncNavigatorGridThicknessLabel(value);
                        updateNavigatorThemePreview({ gridThickness: value });
                }
        });

        navigatorThemeReset?.addEventListener('click', () => {
                navigatorAxisColorTouched = true;
                navigatorThemeState = { ...DEFAULT_NAVIGATOR_THEME };
                syncNavigatorThemeInputs(navigatorThemeState);
                updateNavigatorThemePreview({ ...DEFAULT_NAVIGATOR_THEME });
        });

        initializeCollapsibles();

        document.addEventListener('click', (event) => {
                const target = event.target as HTMLElement;
                if (fileMenuDropdown && fileMenuButton && !fileMenuDropdown.contains(target) && !fileMenuButton.contains(target)) {
                        closeFileMenu();
                }

                if (tutorialMenuDropdown && tutorialMenuButton && !tutorialMenuDropdown.contains(target) && !tutorialMenuButton.contains(target)) {
                        closeTutorialMenu();
                }
                if (bugReportDropdown && bugReportMenuButton && !bugReportDropdown.contains(target) && !bugReportMenuButton.contains(target)) {
                        closeBugReportMenu();
                }
                if (viewMenuDropdown && viewMenuButton && !viewMenuDropdown.contains(target) && !viewMenuButton.contains(target)) {
                        closeViewMenu();
                }
                if (settingsMenuDropdown && settingsMenuButton && !settingsMenuDropdown.contains(target) && !settingsMenuButton.contains(target)) {
                        closeSettingsMenu();
                }
        });

        document.addEventListener('keydown', (event) => {
                if (event.key === 'Escape' && helpModal && !helpModal.classList.contains('hidden')) {
                        closeHelpMenu();
                }
                if (event.key === 'Escape' && tutorialOverlay && !tutorialOverlay.classList.contains('hidden')) {
                        closeTutorial();
                }
                if (event.key === 'Escape' && navigatorSettingsModal && !navigatorSettingsModal.classList.contains('hidden')) {
                        closeNavigatorSettingsMenu();
                }
        });

        const MIN_OBJECT_PANEL_WIDTH = 240;
        const MAX_OBJECT_PANEL_WIDTH = 520;
        const COLLAPSE_DRAG_BUFFER = 32;
        let lastObjectPanelWidth = 300;
        if (workspace) {
                const currentWidth = parseFloat(getComputedStyle(workspace).getPropertyValue('--object-panel-width'));
                if (Number.isFinite(currentWidth)) {
                        lastObjectPanelWidth = currentWidth;
                }
        }

        const applyObjectPanelWidth = (width: number) => {
                if (!workspace) {
                        return;
                }
                const clamped = Math.max(MIN_OBJECT_PANEL_WIDTH, Math.min(width, MAX_OBJECT_PANEL_WIDTH));
                workspace.style.setProperty('--object-panel-width', `${clamped}px`);
                lastObjectPanelWidth = clamped;
        };

        const applyTimelineHeight = (height: number) => {
                const clamped = Math.max(110, Math.min(height, 360));
                document.documentElement.style.setProperty('--timeline-height', `${clamped}px`);
        };

        const setObjectsCollapsed = (collapsed: boolean) => {
                if (!workspace) {
                        return;
                }
                if (collapsed) {
                        const currentWidth = parseFloat(getComputedStyle(workspace).getPropertyValue('--object-panel-width'));
                        if (Number.isFinite(currentWidth) && currentWidth > 0) {
                                lastObjectPanelWidth = currentWidth;
                        }
                        workspace.style.setProperty('--object-panel-width', '0px');
                        workspace.classList.add('objects-collapsed');
                } else {
                        workspace.classList.remove('objects-collapsed');
                        applyObjectPanelWidth(lastObjectPanelWidth || MIN_OBJECT_PANEL_WIDTH);
                }
        };

        const setupResizableLayout = () => {
                if (!workspace || !appShell) {
                        return;
                }
                let resizingTimeline = false;
                let resizingObjects = false;
                let resizingDatagen = false;
                let startObjectWidth = 0;
                let startObjectX = 0;
                let startDatagenWidth = 0;
                let startDatagenX = 0;

                const stopResizing = () => {
                        resizingTimeline = false;
                        resizingObjects = false;
                        resizingDatagen = false;
                };

                objectsResizer?.addEventListener('pointerdown', (event) => {
                        resizingObjects = true;
                        startObjectX = event.clientX;
                        const currentWidth = parseFloat(
                                getComputedStyle(workspace).getPropertyValue('--object-panel-width')
                        );
                        startObjectWidth = Number.isFinite(currentWidth) ? currentWidth : 0;
                        objectsResizer.setPointerCapture(event.pointerId);
                        event.preventDefault();
                });

                const datagenResizer = document.getElementById('datagen-resizer');
                datagenResizer?.addEventListener('pointerdown', (event) => {
                        resizingDatagen = true;
                        startDatagenX = event.clientX;
                        const currentWidth = parseFloat(
                                getComputedStyle(workspace).getPropertyValue('--datagen-panel-width')
                        );
                        startDatagenWidth = Number.isFinite(currentWidth) ? currentWidth : 0;
                        datagenResizer.setPointerCapture(event.pointerId);
                        event.preventDefault();
                });

                timelineResizer?.addEventListener('pointerdown', (event) => {
                        resizingTimeline = true;
                        timelineResizer.setPointerCapture(event.pointerId);
                        event.preventDefault();
                });

                window.addEventListener('pointermove', (event) => {
                        if (resizingObjects) {
                                const delta = event.clientX - startObjectX;
                                const currentlyCollapsed = workspace?.classList.contains('objects-collapsed') ?? false;

                                if (currentlyCollapsed) {
                                        const targetWidth = Math.max(lastObjectPanelWidth, MIN_OBJECT_PANEL_WIDTH) + delta;
                                        if (targetWidth > MIN_OBJECT_PANEL_WIDTH) {
                                                const clampedWidth = Math.max(
                                                        MIN_OBJECT_PANEL_WIDTH,
                                                        Math.min(targetWidth, MAX_OBJECT_PANEL_WIDTH)
                                                );
                                                setObjectsCollapsed(false);
                                                applyObjectPanelWidth(clampedWidth);
                                                startObjectWidth = clampedWidth;
                                                startObjectX = event.clientX;
                                        }
                                        event.preventDefault();
                                        return;
                                }

                                const nextObjectWidth = startObjectWidth + delta;
                                if (nextObjectWidth < MIN_OBJECT_PANEL_WIDTH - COLLAPSE_DRAG_BUFFER) {
                                        setObjectsCollapsed(true);
                                        startObjectWidth = 0;
                                        startObjectX = event.clientX;
                                        event.preventDefault();
                                        return;
                                }
                                applyObjectPanelWidth(nextObjectWidth);
                                event.preventDefault();
                        }

                        if (resizingDatagen) {
                                const delta = startDatagenX - event.clientX;
                                const targetWidth = startDatagenWidth + delta;
                                const clampedWidth = Math.max(200, Math.min(targetWidth, 600));
                                workspace.style.setProperty('--datagen-panel-width', `${clampedWidth}px`);
                                event.preventDefault();
                        }

                        if (resizingTimeline && appShell) {
                                const shellRect = appShell.getBoundingClientRect();
                                const nextTimelineHeight = shellRect.bottom - event.clientY - 6;
                                applyTimelineHeight(nextTimelineHeight);
                                event.preventDefault();
                        }
                });

                window.addEventListener('pointerup', (event) => {
                        if (resizingObjects && objectsResizer?.hasPointerCapture(event.pointerId)) {
                                objectsResizer.releasePointerCapture(event.pointerId);
                        }
                        if (resizingDatagen && datagenResizer?.hasPointerCapture(event.pointerId)) {
                                datagenResizer.releasePointerCapture(event.pointerId);
                        }
                        if (resizingTimeline && timelineResizer && timelineResizer.hasPointerCapture(event.pointerId)) {
                                timelineResizer.releasePointerCapture(event.pointerId);
                        }
                        if (workspace && !workspace.classList.contains('objects-collapsed')) {
                                const currentWidth = parseFloat(
                                        getComputedStyle(workspace).getPropertyValue('--object-panel-width')
                                );
                                if (Number.isFinite(currentWidth)) {
                                        lastObjectPanelWidth = currentWidth;
                                }
                        }
                        stopResizing();
                });

                window.addEventListener('blur', stopResizing);
        };




        const directoryPicker = (window as typeof window & { showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle> }).showDirectoryPicker;
        let outputDirectoryHandle: FileSystemDirectoryHandle | null = null;

        setupResizableLayout();

        type PhaseColor = readonly [number, number, number]
        type ColorKey =
                | 'red'
                | 'orange'
                | 'yellow'
                | 'green'
                | 'cyan'
                | 'blue'
                | 'purple'
                | 'magenta'
                | 'black'
                | 'white'
                | 'gray'
        type RigidColorScheme = ColorKey

        const hexToPhaseColor = (hex: string): PhaseColor => {
                const normalized = hex.replace('#', '')
                const r = parseInt(normalized.substring(0, 2), 16) / 255
                const g = parseInt(normalized.substring(2, 4), 16) / 255
                const b = parseInt(normalized.substring(4, 6), 16) / 255
                return [r, g, b]
        }

        const COLOR_SWATCHES: Record<ColorKey, { label: string; hex: string; rgb: PhaseColor }> = {
                red: { label: 'Red', hex: '#e53935', rgb: hexToPhaseColor('#e53935') },
                orange: { label: 'Orange', hex: '#fb8c00', rgb: hexToPhaseColor('#fb8c00') },
                yellow: { label: 'Yellow', hex: '#fdd835', rgb: hexToPhaseColor('#fdd835') },
                green: { label: 'Green', hex: '#4caf50', rgb: hexToPhaseColor('#4caf50') },
                cyan: { label: 'Cyan', hex: '#00bcd4', rgb: hexToPhaseColor('#00bcd4') },
                blue: { label: 'Blue', hex: '#2196f3', rgb: hexToPhaseColor('#2196f3') },
                purple: { label: 'Purple', hex: '#673ab7', rgb: hexToPhaseColor('#673ab7') },
                magenta: { label: 'Magenta', hex: '#e91e63', rgb: hexToPhaseColor('#e91e63') },
                black: { label: 'Black', hex: '#111111', rgb: hexToPhaseColor('#111111') },
                white: { label: 'White', hex: '#f5f5f5', rgb: hexToPhaseColor('#f5f5f5') },
                gray: { label: 'Gray', hex: '#9e9e9e', rgb: hexToPhaseColor('#9e9e9e') },
        }

        const COLOR_ORDER: ColorKey[] = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta', 'black', 'white', 'gray']

        const RIGID_COLOR_SCHEMES: Record<RigidColorScheme, PhaseColor> = Object.fromEntries(
                (Object.keys(COLOR_SWATCHES) as ColorKey[]).map((key) => [key, COLOR_SWATCHES[key].rgb]),
        ) as Record<RigidColorScheme, PhaseColor>

        const swatchDropdowns: { container: HTMLElement; close: () => void }[] = []

        type GradientSelection = { min: ColorKey; max: ColorKey }
        type FluidColorSelection = { gradient: GradientSelection }
        type DemColorSelection = { gradient: GradientSelection }

        const lerpColor = (start: PhaseColor, end: PhaseColor, t: number): PhaseColor => [
                start[0] + (end[0] - start[0]) * t,
                start[1] + (end[1] - start[1]) * t,
                start[2] + (end[2] - start[2]) * t,
        ]

        const clamp01 = (value: number) => Math.min(1, Math.max(0, value))

        const phaseColorToCss = (color: PhaseColor) =>
                `rgb(${Math.round(color[0] * 255)}, ${Math.round(color[1] * 255)}, ${Math.round(color[2] * 255)})`

        const resolveColorKey = (value: string | null, fallback: ColorKey): ColorKey =>
                value && COLOR_SWATCHES[value as ColorKey] ? (value as ColorKey) : fallback

        const buildGradientColors = (selection: GradientSelection) => {
                const minColor = COLOR_SWATCHES[selection.min].rgb
                const maxColor = COLOR_SWATCHES[selection.max].rgb
                return {
                        phaseColor: lerpColor(minColor, maxColor, 0.55) as PhaseColor,
                        velocityMin: minColor,
                        velocityMax: maxColor,
                }
        }

        const timelineSlider = document.getElementById('timeline-slider') as HTMLInputElement | null
        const timelinePlayButton = document.getElementById('timeline-play') as HTMLButtonElement | null
        const timelineStepBack = document.getElementById('timeline-step-back') as HTMLButtonElement | null
        const timelineStepForward = document.getElementById('timeline-step-forward') as HTMLButtonElement | null
        const timelineFrameLabel = document.getElementById('timeline-frame-label') as HTMLSpanElement | null
        const timelineCurrentFrameInput = document.getElementById('timeline-current-frame') as HTMLInputElement | null
        let maxTimelineFrames = timelineSlider ? Number(timelineSlider.max) || 600 : 600
        const resolutionInput = document.getElementById('scene-resolution') as HTMLInputElement | null
        const defaultResolution = resolutionInput ? Number(resolutionInput.value) : 128
        const BASE_FRAME_MS = 1000 / 60

        let isPlaying = false
        let queuedSteps = 0
        let currentFrameIndex = 0
        let renderPending = true
        let rafScheduled = false
        let sceneShapes: SceneShapeSnapshot[] = []
        let sceneDirty = false
        let lastRigidFrameApplied = -1
        let sceneResolution = Number.isFinite(defaultResolution) ? Math.max(1, defaultResolution) : 50
        let lastSceneResolution = sceneResolution
        let sceneVolumes: ShapeVolume[] = []
        let sceneDomainMargin = 0
        let sceneParticleSpacing = 0
        let sceneParticleRadius = 0
        let sceneParticleDiameter = 0
        let sceneHasFluidSimulation = false


        let fluidColorSelection: FluidColorSelection = { gradient: { min: 'blue', max: 'red' } }
        let demColorSelection: DemColorSelection = { gradient: { min: 'green', max: 'yellow' } }
        type VelocityRange = { min: number | null; max: number | null }
        let fluidVelocityRange: VelocityRange = { min: null, max: null }
        let demVelocityRange: VelocityRange = { min: null, max: null }
        let measuredFluidVelocity: VelocityRange = { min: null, max: null }
        let measuredDemVelocity: VelocityRange = { min: null, max: null }
        let currentFluidColors = buildGradientColors(fluidColorSelection.gradient)
        let currentDemColors = buildGradientColors(demColorSelection.gradient)
        let currentRigidScheme: RigidColorScheme = 'orange'
        let currentRigidColor = RIGID_COLOR_SCHEMES[currentRigidScheme]
        let fluidVelocityAuto = true
        let demVelocityAuto = true

        const toRigidScheme = (value: string | null): RigidColorScheme => resolveColorKey(value, currentRigidScheme)

        const setOutputPath = (label: string) => {
                if (outputPathInput) {
                        outputPathInput.value = label;
                }
                if (outputPathHint) {
                        outputPathHint.textContent = label ? `Saving to: ${label}` : 'No folder selected.';
                }
        };

        const toVec3 = (value: unknown, fallback: Vec3 = [0, 0, 0]): Vec3 => {
                if (Array.isArray(value) && value.length >= 3) {
                        const [x = 0, y = 0, z = 0] = value;
                        return [Number(x) || 0, Number(y) || 0, Number(z) || 0];
                }
                return [...fallback];
        };

        const readFrameInputValue = (input: HTMLInputElement | null, fallback: number) => {
                if (!input) return fallback;
                const parsed = Math.floor(Number(input.value));
                const resolved = Number.isFinite(parsed) ? Math.max(0, parsed) : fallback;
                input.value = resolved.toString();
                return resolved;
        };

        const resolveExportFps = (fallback = 24) => {
                if (!exportFpsInput) return fallback;
                const parsed = Math.floor(Number(exportFpsInput.value));
                const resolved = Number.isFinite(parsed) ? Math.max(1, parsed) : fallback;
                exportFpsInput.value = resolved.toString();
                return resolved;
        };

        const togglePhasePanel = (panel: HTMLElement | null, visible: boolean, onShow?: () => void) => {
                if (!panel) return;
                const wasVisible = panel.classList.contains('phase-visible');
                panel.classList.toggle('phase-visible', visible);
                if (visible && !wasVisible) {
                        onShow?.();
                }
        };

        const updateCouplingPhaseLabel = (hasFluid: boolean, hasDem: boolean, hasRigid: boolean) => {
                if (!couplingActivePhasesLabel) return;
                const pairs: string[] = [];
                if (hasFluid && hasDem) pairs.push('Fluid ↔ DEM');
                if (hasFluid && hasRigid) pairs.push('Fluid ↔ Rigid');
                if (hasDem && hasRigid) pairs.push('DEM ↔ Rigid');
                if (!pairs.length) {
                        couplingActivePhasesLabel.textContent = 'Add at least two phases to enable coupling.';
                        return;
                }
                if (!hasFluid && hasDem && hasRigid) {
                        couplingActivePhasesLabel.textContent =
                                'Active coupling: DEM ↔ Rigid. Use DEM ↔ Rigid coupling controls below to tune those contacts.';
                        return;
                }
                if (hasFluid && hasDem && hasRigid) {
                        couplingActivePhasesLabel.textContent =
                                `Active coupling: ${pairs.join(', ')}. Pressure/viscous coupling applies to fluid pairs; DEM ↔ Rigid uses its own coupling controls below.`;
                        return;
                }
                couplingActivePhasesLabel.textContent =
                        `Active coupling: ${pairs.join(', ')}. Pressure and viscous coefficients apply to this pair.`;
        };

        const updatePhasePanels = () => {
                const shapesWithParticles = sceneShapes.filter((shape) => shape.phase !== 'domain')
                const hasFluid = shapesWithParticles.some((shape) => shape.phase === 'fluid');
                const hasDem = shapesWithParticles.some((shape) => shape.phase === 'dem');
                const hasRigid = shapesWithParticles.some((shape) => shape.phase === 'rigid');
                const hasCloth = shapesWithParticles.some((shape) => shape.phase === 'cloth');
                const activePhases = new Set(shapesWithParticles.map((shape) => shape.phase));
                const hasCoupledPhases = activePhases.size > 1;

                togglePhasePanel(simulationSettingsPanel, hasFluid);
                togglePhasePanel(demSettingsPanel, hasDem);
                togglePhasePanel(rigidSettingsPanel, hasRigid);
                togglePhasePanel(clothSettingsPanel, hasCloth);
                togglePhasePanel(couplingSettingsPanel, hasCoupledPhases);
                togglePhasePanel(fluidMeshPanel, hasFluid);
                togglePhasePanel(granularMeshPanel, hasDem);
                updateCouplingPhaseLabel(hasFluid, hasDem, hasRigid);
                couplingFluidDemGroup?.classList.toggle('hidden', !(hasFluid && hasDem));
                couplingFluidRigidGroup?.classList.toggle('hidden', !(hasFluid && hasRigid));
                couplingDemRigidGroup?.classList.toggle('hidden', !(hasDem && hasRigid));
        };
        setOutputPath('');

        const updateParticleInputDisplay = (value: number) => {
                if (particleInput) {
                        particleInput.value = value.toString();
                }
        };

        const resolveSimulationSettings = (): SimulationSettingsExport => {
                const densityValue = densityInput ? Number(densityInput.value) : DEFAULT_REST_DENSITY
                const timeStepValue = readTimeStepSeconds()
                const viscosityValue = viscosityInput ? Number(viscosityInput.value) : DEFAULT_VISCOSITY
                const stiffnessValue = stiffnessInput ? Number(stiffnessInput.value) : DEFAULT_STIFFNESS
                const surfaceTensionValue = surfaceTensionInput ? Number(surfaceTensionInput.value) : DEFAULT_SURFACE_TENSION
                const eosExponentValue = eosExponentInput ? Number(eosExponentInput.value) : DEFAULT_EOS_EXPONENT
                const kernelSelection = fluidKernelSelect ? resolveKernelName(fluidKernelSelect.value) : DEFAULT_KERNEL
                const adaptiveTimeStepEnabled = adaptiveTimeStepCheckbox?.checked ?? DEFAULT_ADAPTIVE_TIME_STEP
                const gravityValue = readGravityInputs()

                const density = Number.isFinite(densityValue) ? Math.max(densityValue, 1e-3) : DEFAULT_REST_DENSITY
                const stepSeconds = Number.isFinite(timeStepValue)
                        ? Math.min(Math.max(timeStepValue, MIN_TIME_STEP), MAX_TIME_STEP)
                        : fluidSimulator.stepSeconds
                const viscosity = Number.isFinite(viscosityValue) ? Math.max(viscosityValue, 0) : DEFAULT_VISCOSITY
                const stiffness = Number.isFinite(stiffnessValue) ? Math.max(stiffnessValue, 0) : DEFAULT_STIFFNESS
                const surfaceTension = Number.isFinite(surfaceTensionValue)
                        ? Math.max(surfaceTensionValue, 0)
                        : DEFAULT_SURFACE_TENSION
                const eosExponent = Number.isFinite(eosExponentValue)
                        ? Math.max(eosExponentValue, 1)
                        : DEFAULT_EOS_EXPONENT
                const gravity: Vec3 = [
                        Number.isFinite(gravityValue[0]) ? gravityValue[0] : DEFAULT_GRAVITY[0],
                        Number.isFinite(gravityValue[1]) ? gravityValue[1] : DEFAULT_GRAVITY[1],
                        Number.isFinite(gravityValue[2]) ? gravityValue[2] : DEFAULT_GRAVITY[2],
                ]
                simulationGravity = gravity

                return {
                        density,
                        viscosity,
                        stiffness,
                        nearStiffness: DEFAULT_NEAR_STIFFNESS,
                        surfaceTension,
                        stepSeconds,
                        gravity,
                        eosExponent,
                        kernel: kernelSelection,
                        adaptiveTimeStep: adaptiveTimeStepEnabled,
                }
        }

        const applyFluidProperties = () => {
                const { density, viscosity, stiffness, surfaceTension, stepSeconds, eosExponent, kernel, adaptiveTimeStep }
                        = resolveSimulationSettings()

                if (densityInput) {
                        densityInput.value = density.toString()
                }
                syncTimeStepInput(stepSeconds)
                if (viscosityInput) {
                        viscosityInput.value = viscosity.toString()
                }
                if (stiffnessInput) {
                        stiffnessInput.value = stiffness.toString()
                }
                if (surfaceTensionInput) {
                        surfaceTensionInput.value = surfaceTension.toString()
                }
                if (eosExponentInput) {
                        eosExponentInput.value = eosExponent.toString()
                }
                if (fluidKernelSelect) {
                        fluidKernelSelect.value = kernel
                }
                if (adaptiveTimeStepCheckbox) {
                        adaptiveTimeStepCheckbox.checked = adaptiveTimeStep ?? DEFAULT_ADAPTIVE_TIME_STEP
                }
                fluidSimulator.setKernelProfile(FLUID_KERNEL_NAME_TO_TYPE[kernel])
                fluidSimulator.setAutoStep(adaptiveTimeStep ?? DEFAULT_ADAPTIVE_TIME_STEP)
                fluidSimulator.setMaterial(
                        density,
                        viscosity,
                        stiffness,
                        DEFAULT_NEAR_STIFFNESS,
                        eosExponent,
                        surfaceTension,
                )
                fluidSimulator.setStepSeconds(stepSeconds)
                syncTimeStepInput(fluidSimulator.stepSeconds)
        }

        const resolveDemSimulationSettings = () => {
                const normalStiffnessValue = demStiffnessInput ? Number(demStiffnessInput.value) : DEFAULT_DEM_NORMAL_STIFFNESS
                const dampingValue = demDampingInput ? Number(demDampingInput.value) : DEFAULT_DEM_DAMPING
                const frictionValue = demFrictionInput ? Number(demFrictionInput.value) : DEFAULT_DEM_FRICTION
                const densityValue = demDensityInput ? Number(demDensityInput.value) : DEFAULT_DEM_PARTICLE_DENSITY

                const stiffness = Number.isFinite(normalStiffnessValue)
                        ? Math.max(normalStiffnessValue, 0)
                        : DEFAULT_DEM_NORMAL_STIFFNESS
                const damping = Number.isFinite(dampingValue) ? Math.max(dampingValue, 0) : DEFAULT_DEM_DAMPING
                const friction = Number.isFinite(frictionValue) ? Math.max(frictionValue, 0) : DEFAULT_DEM_FRICTION
                const density = Number.isFinite(densityValue) ? Math.max(densityValue, 1e-6) : DEFAULT_DEM_PARTICLE_DENSITY

                return { stiffness, damping, friction, density }
        }

        const resolveRigidDensity = () => {
                const densityInput = rigidDensityInput ? Number(rigidDensityInput.value) : rigidBodyDensity
                const density = Number.isFinite(densityInput) ? Math.max(densityInput, 0) : DEFAULT_REST_DENSITY

                rigidBodyDensity = density

                if (rigidDensityInput) {
                        rigidDensityInput.value = density.toString()
                }

                return density
        }
        const setupCouplingInputSync = () => {
                const syncHandler = (sourceInput: HTMLInputElement | null, targetInput: HTMLInputElement | null) => {
                        if (!sourceInput || !targetInput) return
                        const syncValue = () => {
                                targetInput.value = sourceInput.value
                        }
                        sourceInput.addEventListener('input', syncValue)
                        sourceInput.addEventListener('change', syncValue)
                }
                syncHandler(couplingPressureInput, couplingPressureFluidRigidInput)
                syncHandler(couplingViscosityInput, couplingViscosityFluidRigidInput)
                syncHandler(couplingPressureFluidRigidInput, couplingPressureInput)
                syncHandler(couplingViscosityFluidRigidInput, couplingViscosityInput)
        }
        setupCouplingInputSync()

        const resolveCouplingSettings = (): CouplingSettings => {
                const pressureCouplingValue = couplingPressureInput
                        ? Number(couplingPressureInput.value)
                        : couplingPressureFluidRigidInput
                                ? Number(couplingPressureFluidRigidInput.value)
                                : DEFAULT_PRESSURE_COUPLING
                const viscosityCouplingValue = couplingViscosityInput
                        ? Number(couplingViscosityInput.value)
                        : couplingViscosityFluidRigidInput
                                ? Number(couplingViscosityFluidRigidInput.value)
                                : DEFAULT_VISCOSITY_COUPLING
                const demRigidStiffnessValue = couplingDemRigidStiffnessInput
                        ? Number(couplingDemRigidStiffnessInput.value)
                        : DEFAULT_DEM_RIGID_STIFFNESS
                const demRigidDampingValue = couplingDemRigidDampingInput
                        ? Number(couplingDemRigidDampingInput.value)
                        : DEFAULT_DEM_RIGID_DAMPING
                const demRigidFrictionValue = couplingDemRigidFrictionInput
                        ? Number(couplingDemRigidFrictionInput.value)
                        : DEFAULT_DEM_RIGID_FRICTION

                const pressureCoupling = Number.isFinite(pressureCouplingValue)
                        ? Math.max(pressureCouplingValue, 0)
                        : DEFAULT_PRESSURE_COUPLING
                const viscosityCoupling = Number.isFinite(viscosityCouplingValue)
                        ? Math.max(viscosityCouplingValue, 0)
                        : DEFAULT_VISCOSITY_COUPLING
                const demRigidStiffness = Number.isFinite(demRigidStiffnessValue)
                        ? Math.max(demRigidStiffnessValue, 0)
                        : DEFAULT_DEM_RIGID_STIFFNESS
                const demRigidDamping = Number.isFinite(demRigidDampingValue)
                        ? Math.max(demRigidDampingValue, 0)
                        : DEFAULT_DEM_RIGID_DAMPING
                const demRigidFriction = Number.isFinite(demRigidFrictionValue)
                        ? Math.max(demRigidFrictionValue, 0)
                        : DEFAULT_DEM_RIGID_FRICTION

                return { pressureCoupling, viscosityCoupling, demRigidStiffness, demRigidDamping, demRigidFriction }
        }

        let currentCouplingSettings: CouplingSettings = {
                pressureCoupling: DEFAULT_PRESSURE_COUPLING,
                viscosityCoupling: DEFAULT_VISCOSITY_COUPLING,
                demRigidStiffness: DEFAULT_DEM_RIGID_STIFFNESS,
                demRigidDamping: DEFAULT_DEM_RIGID_DAMPING,
                demRigidFriction: DEFAULT_DEM_RIGID_FRICTION,
        }

        const SOLVER_TIMING_WINDOW = 60
        const solverTimingSamples: SolverTiming[] = []

        const hasActiveCoupling = () =>
                currentCouplingSettings.pressureCoupling > 0
                || currentCouplingSettings.viscosityCoupling > 0
                || currentCouplingSettings.demRigidStiffness > 0
                || currentCouplingSettings.demRigidDamping > 0
                || currentCouplingSettings.demRigidFriction > 0

        let currentFluidParticleCount = 0
        let demParticleCount = 0
        let rigidParticleCount = 0
        let activeRigidBodies: RigidBodySeed[] = []

        const getActivePhaseCount = () =>
                [fluidSimulator.numParticles, demSimulator.numParticles, rigidParticleCount].filter((count) => count > 0).length
        const shouldEnableCoupling = () => hasActiveCoupling() && getActivePhaseCount() > 1
        const syncCouplingCoefficients = () => {
                const couplingEnabled = shouldEnableCoupling()
                const pressureCoupling = couplingEnabled ? currentCouplingSettings.pressureCoupling : 0
                const viscosityCoupling = couplingEnabled ? currentCouplingSettings.viscosityCoupling : 0
                fluidSimulator.setCouplingCoefficients(pressureCoupling, viscosityCoupling)
                demSimulator.setCouplingCoefficients(pressureCoupling, viscosityCoupling)
                demSimulator.setRigidCouplingProperties(
                        currentCouplingSettings.demRigidStiffness,
                        currentCouplingSettings.demRigidDamping,
                        currentCouplingSettings.demRigidFriction,
                )
                rigidSimulator.setCouplingCoefficients(pressureCoupling, viscosityCoupling)
        }

        const summarizeSolverTimings = () => {
                if (!solverTimingSamples.length) {
                        return { fluid: 0, dem: 0, rigid: 0, cloth: 0, coupling: 0, total: 0 }
                }

                const sums = solverTimingSamples.reduce(
                        (acc, sample) => {
                                acc.fluid += sample.fluidMs
                                acc.dem += sample.demMs
                                acc.rigid += sample.rigidMs
                                acc.cloth += sample.clothMs
                                acc.coupling += sample.couplingMs
                                acc.total += sample.totalMs
                                return acc
                        },
                        { fluid: 0, dem: 0, rigid: 0, cloth: 0, coupling: 0, total: 0 },
                )

                const scale = 1 / solverTimingSamples.length
                return {
                        fluid: sums.fluid * scale,
                        dem: sums.dem * scale,
                        rigid: sums.rigid * scale,
                        cloth: sums.cloth * scale,
                        coupling: sums.coupling * scale,
                        total: sums.total * scale,
                }
        }

        const updateSolverUsageUI = () => {
                const averages = summarizeSolverTimings()
                const total = Math.max(averages.total, 0)

                const bar = document.getElementById('gpu-load-bar')
                const simTimeLabel = document.getElementById('gpu-stats-sim-time')
                const totalLabel = document.getElementById('gpu-stats-total')
                const fluidLabel = document.getElementById('gpu-stats-fluid')
                const demLabel = document.getElementById('gpu-stats-dem')
                const rigidLabel = document.getElementById('gpu-stats-rigid')
                const clothLabel = document.getElementById('gpu-stats-cloth')
                const couplingLabel = document.getElementById('gpu-stats-coupling')

                if (bar) {
                        const percent = total > 0 ? Math.round((total / lastFrameBudgetMs) * 100) : 0
                        bar.style.width = `${Math.min(percent, 100)}%`
                        bar.style.background = percent > 90 ? '#e5484d' : 'linear-gradient(90deg, #3ba7ff, #7e5cff)'
                }

                if (simTimeLabel) {
                        const simTime = currentFrameIndex * fluidSimulator.stepSeconds
                        simTimeLabel.textContent = `${simTime.toFixed(3)}s`
                }
                if (totalLabel) totalLabel.textContent = total > 0 ? `${total.toFixed(2)}ms` : '0ms'
                if (fluidLabel) fluidLabel.textContent = `${averages.fluid.toFixed(2)}ms`
                if (demLabel) demLabel.textContent = `${averages.dem.toFixed(2)}ms`
                if (rigidLabel) rigidLabel.textContent = `${averages.rigid.toFixed(2)}ms`
                if (clothLabel) clothLabel.textContent = `${averages.cloth.toFixed(2)}ms`
                if (couplingLabel) couplingLabel.textContent = `${averages.coupling.toFixed(2)}ms`

                if (couplingWarning) {
                        const couplingPercent = total > 0 ? Math.round((averages.coupling / total) * 100) : 0
                        const showWarning = couplingPercent >= 20 && shouldEnableCoupling()
                        couplingWarning.classList.toggle('hidden', !showWarning)
                        if (showWarning) {
                                couplingWarning.textContent = `Coupling is using ${couplingPercent}% of the measured GPU step. Lower coupling coefficients or simplify overlapping phases.`
                        }
                }
        }

        const applyCouplingSettings = () => {
                const { pressureCoupling, viscosityCoupling, demRigidStiffness, demRigidDamping, demRigidFriction }
                        = resolveCouplingSettings()
                if (couplingPressureInput) {
                        couplingPressureInput.value = pressureCoupling.toString()
                }
                if (couplingViscosityInput) {
                        couplingViscosityInput.value = viscosityCoupling.toString()
                }
                if (couplingPressureFluidRigidInput) {
                        couplingPressureFluidRigidInput.value = pressureCoupling.toString()
                }
                if (couplingViscosityFluidRigidInput) {
                        couplingViscosityFluidRigidInput.value = viscosityCoupling.toString()
                }
                if (couplingDemRigidStiffnessInput) {
                        couplingDemRigidStiffnessInput.value = demRigidStiffness.toString()
                }
                if (couplingDemRigidDampingInput) {
                        couplingDemRigidDampingInput.value = demRigidDamping.toString()
                }
                if (couplingDemRigidFrictionInput) {
                        couplingDemRigidFrictionInput.value = demRigidFriction.toString()
                }
                currentCouplingSettings = {
                        pressureCoupling,
                        viscosityCoupling,
                        demRigidStiffness,
                        demRigidDamping,
                        demRigidFriction,
                }
                syncCouplingCoefficients()
                updateSolverUsageUI()
        }

        const applyDemProperties = () => {
                const { stiffness, damping, friction, density } = resolveDemSimulationSettings()

                if (demStiffnessInput) {
                        demStiffnessInput.value = stiffness.toString()
                }
                if (demDampingInput) {
                        demDampingInput.value = damping.toString()
                }
                if (demFrictionInput) {
                        demFrictionInput.value = friction.toString()
                }
                if (demDensityInput) {
                        demDensityInput.value = density.toString()
                }
                demSimulator.setMaterial(stiffness, damping, friction, density)
        }

        const resolveRigidSettings = () => {
                const linearValue = rigidLinearDampingInput ? Number(rigidLinearDampingInput.value) : DEFAULT_RIGID_LINEAR_DAMPING
                const angularValue = rigidAngularDampingInput ? Number(rigidAngularDampingInput.value) : DEFAULT_RIGID_ANGULAR_DAMPING
                const frictionValue = rigidFrictionInput ? Number(rigidFrictionInput.value) : DEFAULT_RIGID_FRICTION
                const restitutionValue = rigidRestitutionInput ? Number(rigidRestitutionInput.value) : DEFAULT_RIGID_RESTITUTION

                const linear = Number.isFinite(linearValue) ? Math.min(Math.max(linearValue, 0), 1) : DEFAULT_RIGID_LINEAR_DAMPING
                const angular = Number.isFinite(angularValue) ? Math.min(Math.max(angularValue, 0), 1) : DEFAULT_RIGID_ANGULAR_DAMPING
                const friction = Number.isFinite(frictionValue) ? Math.min(Math.max(frictionValue, 0), 1) : DEFAULT_RIGID_FRICTION
                const restitution = Number.isFinite(restitutionValue) ? Math.min(Math.max(restitutionValue, 0), 1) : DEFAULT_RIGID_RESTITUTION

                return { linear, angular, friction, restitution }
        }

        const applyRigidProperties = () => {
                const { linear, angular, friction, restitution } = resolveRigidSettings()
                if (rigidLinearDampingInput) {
                        rigidLinearDampingInput.value = linear.toString()
                }
                if (rigidAngularDampingInput) {
                        rigidAngularDampingInput.value = angular.toString()
                }
                if (rigidFrictionInput) {
                        rigidFrictionInput.value = friction.toString()
                }
                if (rigidRestitutionInput) {
                        rigidRestitutionInput.value = restitution.toString()
                }
                rigidSimulator.setDamping(linear, angular, restitution, friction)
        }

        const fluidInitBoxSize = [...initialDomainSize]
        const fluidInitDistance = 3.0
        let initBoxSize = [...fluidInitBoxSize]
        let realBoxSize = [...initBoxSize]
        let currentDomainCenter: [number, number, number] = [0, 0, 0]
        const getSimulationDomainSize = (): Vec3 => toSimulationVec3(realBoxSize as Vec3)
        const getSimulationDomainCenter = (): Vec3 => toSimulationVec3(currentDomainCenter as Vec3)

        const sliderElement = document.getElementById("slider") as HTMLInputElement | null
        const particleCheckbox = document.getElementById("particle") as HTMLInputElement | null

        updateParticleInputDisplay(currentFluidParticleCount);
        applyFluidProperties()
        applyDemProperties()
        applyRigidProperties()
        resolveRigidDensity()
        applyCouplingSettings()
        applySimulationGravity(simulationGravity)
        densityInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        timeStepInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        adaptiveTimeStepCheckbox?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        gravityInputs.forEach((input) => {
                input.addEventListener('change', () => {
                        applySimulationGravity(readGravityInputs())
                        resetPlaybackToStart()
                })
        })
        viscosityInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        stiffnessInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        surfaceTensionInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        eosExponentInput?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        fluidKernelSelect?.addEventListener('change', () => {
                applyFluidProperties()
                resetPlaybackToStart()
        })
        demStiffnessInput?.addEventListener('change', () => {
                applyDemProperties()
                resetPlaybackToStart()
        })
        demDampingInput?.addEventListener('change', () => {
                applyDemProperties()
                resetPlaybackToStart()
        })
        demFrictionInput?.addEventListener('change', () => {
                applyDemProperties()
                resetPlaybackToStart()
        })
        demDensityInput?.addEventListener('change', () => {
                applyDemProperties()
                resetPlaybackToStart()
        })
        rigidLinearDampingInput?.addEventListener('change', () => {
                applyRigidProperties()
                resetPlaybackToStart()
        })
        rigidAngularDampingInput?.addEventListener('change', () => {
                applyRigidProperties()
                resetPlaybackToStart()
        })
        rigidFrictionInput?.addEventListener('change', () => {
                applyRigidProperties()
                resetPlaybackToStart()
        })
        rigidRestitutionInput?.addEventListener('change', () => {
                applyRigidProperties()
                resetPlaybackToStart()
        })
        rigidDensityInput?.addEventListener('change', () => {
                resolveRigidDensity()
                sceneDirty = true
                resetPlaybackToStart()
                rebuildSceneIfNeeded(true)
        })
        couplingPressureInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingViscosityInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingPressureFluidRigidInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingViscosityFluidRigidInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingDemRigidStiffnessInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingDemRigidDampingInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        couplingDemRigidFrictionInput?.addEventListener('change', () => {
                applyCouplingSettings()
                resetPlaybackToStart()
        })
        const setPhasePopoverVisibility = (visible: boolean) => {
                if (!phaseColorPopover || !phaseColorToggle) return
                if (!visible) {
                        closeAllSwatchMenus()
                }
                phaseColorPopover.classList.toggle('hidden', !visible)
                phaseColorToggle.setAttribute('aria-expanded', visible ? 'true' : 'false')
        }

        const phaseColorIcon = document.querySelector('.phase-color-icon') as HTMLSpanElement | null

        const applyPhaseIconGradient = () => {
                if (!phaseColorIcon) return
                phaseColorIcon.style.background = 'none'
        }

        const closeAllSwatchMenus = (except?: HTMLElement | null) => {
                swatchDropdowns.forEach(({ container, close }) => {
                        if (except && container === except) return
                        close()
                })
        }

        const setSwatchSelection = (picker: HTMLElement | null, key: ColorKey) => {
                if (!picker) return
                const info = COLOR_SWATCHES[key]
                const trigger = picker.querySelector<HTMLButtonElement>('.swatch-trigger')
                const circle = trigger?.querySelector<HTMLElement>('.swatch-circle')
                const label = trigger?.querySelector<HTMLElement>('.swatch-name')
                if (circle) {
                        circle.style.setProperty('--swatch', info.hex)
                }
                if (label) {
                        label.textContent = info.label
                }
                trigger?.setAttribute('aria-label', `Selected color ${info.label}. Click to change.`)
                for (const button of Array.from(picker.querySelectorAll<HTMLButtonElement>('.swatch-option'))) {
                        const isSelected = button.dataset.key === key
                        button.classList.toggle('selected', isSelected)
                        button.setAttribute('aria-pressed', isSelected ? 'true' : 'false')
                }
        }

        const formatVelocityLabel = (value: number | null) => (value === null ? '—' : value.toFixed(2))

        const applyVelocityGradientToBar = (
                bar: HTMLElement | null,
                minColor: PhaseColor,
                maxColor: PhaseColor,
        ) => {
                if (!bar) return
                bar.style.setProperty('--velocity-min', phaseColorToCss(minColor))
                bar.style.setProperty('--velocity-max', phaseColorToCss(maxColor))
        }

        const resolveVelocitySliderMax = (range: VelocityRange, measured: VelocityRange) => {
                const measuredMax = measured.max ?? 0
                const requestedMax = range.max ?? measuredMax
                const requestedMin = range.min ?? 0
                const base = Math.max(measuredMax, requestedMax, requestedMin * 2, 1)
                return Math.max(1, base * 1.1)
        }

        const updateDualSliderVisuals = (
                fill: HTMLDivElement | null,
                minValue: number,
                maxValue: number,
                sliderMax: number,
        ) => {
                if (!fill || sliderMax <= 0) return
                const start = Math.max(0, Math.min(1, minValue / sliderMax)) * 100
                const end = 100 - Math.max(0, Math.min(1, maxValue / sliderMax)) * 100
                fill.style.setProperty('--range-start', `${start}%`)
                fill.style.setProperty('--range-end', `${end}%`)
        }

        const syncVelocitySliderUI = (phase: 'fluid' | 'dem') => {
                const isFluid = phase === 'fluid'
                const minInput = isFluid ? fluidVelocityMinInput : demVelocityMinInput
                const maxInput = isFluid ? fluidVelocityMaxInput : demVelocityMaxInput
                const fill = isFluid ? fluidVelocityFill : demVelocityFill
                const minLabel = isFluid ? fluidVelocityMinLabel : demVelocityMinLabel
                const maxLabel = isFluid ? fluidVelocityMaxLabel : demVelocityMaxLabel
                const isAuto = isFluid ? fluidVelocityAuto : demVelocityAuto
                const range = isFluid ? fluidVelocityRange : demVelocityRange
                const measured = isFluid ? measuredFluidVelocity : measuredDemVelocity
                const sliderMax = resolveVelocitySliderMax(range, measured)
                if (minInput) {
                        minInput.max = sliderMax.toString()
                        minInput.min = '0'
                }
                if (maxInput) {
                        maxInput.max = sliderMax.toString()
                        maxInput.min = '0'
                }
                const resolvedMin = isAuto ? 0 : Math.max(0, Math.min(range.min ?? 0, sliderMax))
                const resolvedMax = isAuto
                        ? sliderMax
                        : Math.min(Math.max(range.max ?? resolvedMin, resolvedMin + 0.0001), sliderMax)
                if (minInput) minInput.value = resolvedMin.toString()
                if (maxInput) maxInput.value = resolvedMax.toString()
                updateDualSliderVisuals(fill, resolvedMin, resolvedMax, sliderMax)
                if (minLabel) {
                        minLabel.textContent = `Min: ${isAuto ? 'Auto' : resolvedMin.toFixed(2)}`
                }
                if (maxLabel) {
                        const measuredMax = measured.max
                        const suffix = measuredMax !== null ? ` (frame max: ${formatVelocityLabel(measuredMax)})` : ''
                        maxLabel.textContent = `Max: ${isAuto ? 'Auto' : resolvedMax.toFixed(2)}${suffix}`
                }
                const autoButton = isFluid ? fluidVelocityAutoButton : demVelocityAutoButton
                autoButton?.classList.toggle('active', isAuto)
        }

        const resolveDomainMeters = () => getSimulationDomainSize()

        const buildMaterialHint = () => {
                const { viscosity, stiffness, eosExponent, restDensity, kernelRadius, stepSeconds } = fluidSimulator

                const hints: string[] = []

                const kinematicViscosity = viscosity / Math.max(restDensity, 1e-6)
                const viscousCourant = (kernelRadius * kernelRadius) / Math.max(kinematicViscosity, 1e-6)
                if (viscosity > 5) {
                        hints.push('Viscosity is very high; try keeping it under ~5 Pa·s or reduce the timestep further.')
                } else if (viscousCourant < stepSeconds * 8) {
                        hints.push('High viscosity relative to resolution; reduce viscosity or timestep to avoid spikes.')
                }

                const soundSpeed = Math.sqrt(Math.max(stiffness / Math.max(restDensity, 1e-6), 0))
                if (soundSpeed < 5) {
                        hints.push('Pressure stiffness is low; increase stiffness or EOS exponent to stiffen the fluid response.')
                } else if (eosExponent < 2) {
                        hints.push('EOS exponent is low; try increasing it to reduce compressibility-driven spikes.')
                }

                return hints.length > 0 ? ` ${hints.join(' ')}` : ''
        }

        const buildVelocityWarning = (phaseLabel: string, measured: VelocityRange): string | null => {
                if (measured.max === null) return null

                const maxSpeed = measured.max
                const minSpeed = measured.min ?? 0
                const minDomainExtent = Math.max(Math.min(...resolveDomainMeters()), 1e-6)
                const ratioThreshold = 50
                const spanThreshold = 20
                const stepTravelThreshold = 0.35
                const domainScaledHighSpeed = Math.max(minDomainExtent * 5, 5)

                const spreadRatio = minSpeed > 0.01 ? maxSpeed / minSpeed : null
                const spansPerSecond = maxSpeed / minDomainExtent
                const travelPerStep = maxSpeed * fluidSimulator.stepSeconds

                const formattedMax = formatVelocityLabel(maxSpeed)
                const coversSignificantDistance =
                        spansPerSecond >= spanThreshold || travelPerStep >= minDomainExtent * stepTravelThreshold

                if (
                        spreadRatio !== null &&
                        spreadRatio >= ratioThreshold &&
                        (coversSignificantDistance || maxSpeed >= domainScaledHighSpeed)
                ) {
                        const materialHint = buildMaterialHint()
                        return `${phaseLabel} speeds spike. Try enable Adaptive timestep (CFL) or smaller timestep to avoid blow-ups.${materialHint}`
                }

                if (coversSignificantDistance) {
                        const domainText = `${minDomainExtent.toFixed(2)} m domain`
                        const travelText = travelPerStep >= minDomainExtent * stepTravelThreshold
                                ? ` (${travelPerStep.toFixed(3)} m per ${formatTimeStepMs(fluidSimulator.stepSeconds * 1000)} ms step)`
                                : ''
                        const materialHint = buildMaterialHint()
                        return `${phaseLabel} speeds reach ${formattedMax} m/s in a ${domainText}${travelText}. Reduce the timestep or enable Adaptive timestep (CFL) for stability.${materialHint}`
                }

                return null
        }

        let navigatorWarningMessage: string | null = null
        let navigatorWarningSuppressed = false

        const hideNavigatorVelocityWarning = () => {
                if (!navigatorVelocityWarning) return
                navigatorVelocityWarning.classList.add('hidden')
                navigatorWarningMessage = null
        }

        const resetNavigatorVelocityWarning = () => {
                navigatorWarningSuppressed = false
                hideNavigatorVelocityWarning()
        }

        const dismissNavigatorVelocityWarning = () => {
                navigatorWarningSuppressed = true
                hideNavigatorVelocityWarning()
        }

        const updateNavigatorVelocityHint = () => {
                if (!navigatorVelocityWarning || !navigatorVelocityWarningText) return

                if (navigatorWarningSuppressed || navigatorWarningMessage) {
                        return
                }

                const fluidWarning = buildVelocityWarning('Fluid', measuredFluidVelocity)
                const demWarning = buildVelocityWarning('Grain', measuredDemVelocity)
                const message = fluidWarning ?? demWarning

                if (!message) return

                navigatorWarningMessage = message
                navigatorVelocityWarningText.textContent = message
                navigatorVelocityWarning.classList.remove('hidden')
        }

        navigatorVelocityWarningClose?.addEventListener('click', () => {
                dismissNavigatorVelocityWarning()
        })

        const updateVelocityRangeUI = () => {
                applyVelocityGradientToBar(fluidVelocityBar, currentFluidColors.velocityMin, currentFluidColors.velocityMax)
                applyVelocityGradientToBar(demVelocityBar, currentDemColors.velocityMin, currentDemColors.velocityMax)
                syncVelocitySliderUI('fluid')
                syncVelocitySliderUI('dem')
                updateNavigatorVelocityHint()
        }

        const syncPhaseColorInputs = () => {
                setSwatchSelection(fluidMinPicker, fluidColorSelection.gradient.min)
                setSwatchSelection(fluidMaxPicker, fluidColorSelection.gradient.max)
                setSwatchSelection(demMinPicker, demColorSelection.gradient.min)
                setSwatchSelection(demMaxPicker, demColorSelection.gradient.max)
                if (rigidColorSelect) rigidColorSelect.value = currentRigidScheme
                applyPhaseIconGradient()
                updateVelocityRangeUI()
        }

        const buildSwatchPicker = (
                picker: HTMLElement | null,
                selected: ColorKey,
                onChange: (key: ColorKey) => void,
        ) => {
                if (!picker) return
                picker.innerHTML = ''

                const trigger = document.createElement('button')
                trigger.type = 'button'
                trigger.className = 'swatch-trigger'
                const triggerLeft = document.createElement('span')
                triggerLeft.className = 'swatch-left'
                const triggerCircle = document.createElement('span')
                triggerCircle.className = 'swatch-circle'
                const triggerLabel = document.createElement('span')
                triggerLabel.className = 'swatch-name'
                triggerLeft.appendChild(triggerCircle)
                triggerLeft.appendChild(triggerLabel)
                const chevron = document.createElement('span')
                chevron.className = 'chevron'
                chevron.textContent = '▾'
                trigger.appendChild(triggerLeft)
                trigger.appendChild(chevron)

                const menu = document.createElement('div')
                menu.className = 'swatch-menu hidden'

                const closeMenu = () => menu.classList.add('hidden')
                const openMenu = () => {
                        closeAllSwatchMenus(picker)
                        menu.classList.remove('hidden')
                }

                const applySelection = (key: ColorKey) => {
                        onChange(key)
                        setSwatchSelection(picker, key)
                        closeMenu()
                }

                COLOR_ORDER.forEach((key) => {
                        const info = COLOR_SWATCHES[key]
                        const button = document.createElement('button')
                        button.type = 'button'
                        button.className = 'swatch-option'
                        button.dataset.key = key
                        button.setAttribute('aria-pressed', key === selected ? 'true' : 'false')
                        button.innerHTML = `
                                <span class="swatch-circle" style="--swatch: ${info.hex};"></span>
                                <span class="swatch-name">${info.label}</span>
                        `
                        if (key === selected) {
                                button.classList.add('selected')
                        }
                        button.addEventListener('click', () => applySelection(key))
                        menu.appendChild(button)
                })

                trigger.addEventListener('click', () => {
                        const isOpen = !menu.classList.contains('hidden')
                        if (isOpen) {
                                closeMenu()
                        } else {
                                openMenu()
                        }
                })

                picker.appendChild(trigger)
                picker.appendChild(menu)
                setSwatchSelection(picker, selected)
                swatchDropdowns.push({ container: picker, close: closeMenu })
        }

        document.addEventListener('pointerdown', (event) => {
                const target = event.target as Node
                swatchDropdowns.forEach(({ container, close }) => {
                        if (!container.contains(target)) {
                                close()
                        }
                })
        })

        buildSwatchPicker(fluidMinPicker, fluidColorSelection.gradient.min, (key) => {
                applyPhaseColorSelections({ fluidMin: key })
        })
        buildSwatchPicker(fluidMaxPicker, fluidColorSelection.gradient.max, (key) => {
                applyPhaseColorSelections({ fluidMax: key })
        })
        buildSwatchPicker(demMinPicker, demColorSelection.gradient.min, (key) => {
                applyPhaseColorSelections({ demMin: key })
        })
        buildSwatchPicker(demMaxPicker, demColorSelection.gradient.max, (key) => {
                applyPhaseColorSelections({ demMax: key })
        })

        syncPhaseColorInputs()

        phaseColorToggle?.addEventListener('click', () => {
                const isHidden = phaseColorPopover?.classList.contains('hidden') ?? true
                setPhasePopoverVisibility(isHidden)
        })

        phaseColorClose?.addEventListener('click', () => setPhasePopoverVisibility(false))

        document.addEventListener('pointerdown', (event) => {
                if (!phaseColorPopover || phaseColorPopover.classList.contains('hidden')) return
                const target = event.target as HTMLElement
                if (target.closest('#phase-color-popover') || target.closest('#phase-color-toggle')) {
                        return
                }
                setPhasePopoverVisibility(false)
        })

        const applyVelocityRanges = () => {
                const resolveRange = (phase: 'fluid' | 'dem') => {
                        const isFluid = phase === 'fluid'
                        const minInput = isFluid ? fluidVelocityMinInput : demVelocityMinInput
                        const maxInput = isFluid ? fluidVelocityMaxInput : demVelocityMaxInput
                        const isAuto = isFluid ? fluidVelocityAuto : demVelocityAuto
                        if (!minInput || !maxInput || isAuto) {
                                return { min: null, max: null }
                        }
                        const minVal = Number.parseFloat(minInput.value) || 0
                        const maxVal = Number.parseFloat(maxInput.value) || minVal
                        return { min: Math.max(0, minVal), max: Math.max(minVal, maxVal) }
                }

                fluidVelocityRange = resolveRange('fluid')
                demVelocityRange = resolveRange('dem')
                syncPhaseColorInputs()
                applyPhaseColorSelections()
        }

        const setVelocityAuto = (phase: 'fluid' | 'dem') => {
                if (phase === 'fluid') {
                        fluidVelocityAuto = true
                } else {
                        demVelocityAuto = true
                }
                applyVelocityRanges()
        }

        const handleVelocitySliderInput = (phase: 'fluid' | 'dem', source: 'min' | 'max') => {
                const isFluid = phase === 'fluid'
                const minInput = isFluid ? fluidVelocityMinInput : demVelocityMinInput
                const maxInput = isFluid ? fluidVelocityMaxInput : demVelocityMaxInput
                if (!minInput || !maxInput) return
                if (isFluid) {
                        fluidVelocityAuto = false
                } else {
                        demVelocityAuto = false
                }
                const minVal = Number.parseFloat(minInput.value) || 0
                const maxVal = Number.parseFloat(maxInput.value) || 0
                if (source === 'min' && minVal > maxVal) {
                        maxInput.value = minVal.toString()
                } else if (source === 'max' && maxVal < minVal) {
                        minInput.value = maxVal.toString()
                }
                applyVelocityRanges()
        }

        fluidVelocityMinInput?.addEventListener('input', () => handleVelocitySliderInput('fluid', 'min'))
        fluidVelocityMaxInput?.addEventListener('input', () => handleVelocitySliderInput('fluid', 'max'))
        demVelocityMinInput?.addEventListener('input', () => handleVelocitySliderInput('dem', 'min'))
        demVelocityMaxInput?.addEventListener('input', () => handleVelocitySliderInput('dem', 'max'))
        fluidVelocityAutoButton?.addEventListener('click', () => setVelocityAuto('fluid'))
        demVelocityAutoButton?.addEventListener('click', () => setVelocityAuto('dem'))

        rigidColorSelect?.addEventListener('change', () => {
                applyPhaseColorSelections({ rigid: toRigidScheme(rigidColorSelect.value) })
        })
        chooseOutputPathButton?.addEventListener('click', async () => {
                if (!directoryPicker) {
                        alert('Selecting an output folder is not supported in this browser.');
                        return;
                }
                try {
                        const handle = await directoryPicker();
                        outputDirectoryHandle = handle;
                        setOutputPath(handle.name);
                } catch (err) {
                        if ((err as DOMException).name !== 'AbortError') {
                                console.error('Failed to choose output folder', err);
                        }
                }
        })

        saveSceneButton?.addEventListener('click', async (event) => {
                event.preventDefault()
                closeFileMenu()
                if (!directoryPicker) {
                        alert('Saving requires a browser that supports the File System Access API.');
                        return
                }

                try {
                        const handle = await directoryPicker()
                        outputDirectoryHandle = handle
                        setOutputPath(handle.name)
                } catch (err) {
                        if ((err as DOMException).name === 'AbortError') {
                                return
                        }
                        console.error('Failed to choose output folder', err)
                        alert('Could not open the folder picker. Please try again.')
                        return
                }

                const directoryHandle = await ensureOutputDirectoryAccess()
                if (!directoryHandle) return

                try {
                        const settings = {
                                ...resolveSimulationSettings(),
                                fps: resolveExportFps(),
                                resolution: sceneResolution
                        };
                        if (sceneEditorHandle) {
                                await sceneEditorHandle.exportScene(directoryHandle, settings);
                        }

                        if (outputPathHint) {
                                outputPathHint.textContent = `Scene exported to: ${outputDirectoryHandle?.name ?? 'selected folder'}.`
                        }
                } catch (err) {
                        console.error('Failed to export scene', err)
                        alert(err instanceof Error ? err.message : 'Failed to export scene.')
                }
        })

        openSceneButton?.addEventListener('click', async (event) => {
                event.preventDefault()
                closeFileMenu()
                if (!directoryPicker) {
                        alert('Opening requires a browser that supports the File System Access API.')
                        return
                }

                let directoryHandle: FileSystemDirectoryHandle | null = null
                try {
                        directoryHandle = await directoryPicker()
                } catch (err) {
                        if ((err as DOMException).name === 'AbortError') {
                                return
                        }
                        console.error('Failed to choose scene folder', err)
                        alert('Could not open the folder picker. Please try again.')
                        return
                }

                if (!directoryHandle) return

                const canRead = await verifyDirectoryPermission(directoryHandle, 'read')
                if (!canRead) {
                        alert('Permission to read the selected folder was denied.')
                        return
                }

                try {
                        await importSceneFromDirectory(directoryHandle)
                        outputDirectoryHandle = directoryHandle
                        if (outputPathHint) {
                                outputPathHint.textContent = `Scene loaded from: ${directoryHandle.name}`
                        }
                } catch (err) {
                        console.error('Failed to import scene', err)
                        alert(err instanceof Error ? err.message : 'Failed to import the scene.')
                }
        })
        particleCountForm?.addEventListener('submit', (event) => {
                event.preventDefault();
                if (!particleInput) {
                        return;
                }
                const value = Math.floor(Number(particleInput.value));
                if (!Number.isFinite(value) || value <= 0) {
                        if (particleFeedback) {
                                particleFeedback.textContent = 'Enter a positive particle count.';
                        }
                        return;
                }
                if (value > numParticlesMax) {
                        if (particleFeedback) {
                                particleFeedback.textContent = `The current build supports up to ${numParticlesMax.toLocaleString()} particles.`;
                        }
                        return;
                }
                pendingParticleCount = value;
                updateParticleInputDisplay(value);
                if (particleFeedback) {
                        particleFeedback.textContent = '';
                }
        });



        const resolveGpuUsagePercent = () => {
                const value = Number(gpuUsageInput?.value ?? '100')
                const clamped = Math.max(5, Math.min(100, Number.isFinite(value) ? value : 100))
                return clamped
        }


        const inletLastEmissionFrame = new Map<number, number>()
        const inletRecentSeeds = new Map<number, Array<{ position: [number, number, number]; velocity: [number, number, number]; frame: number }>>()
        const inletEmissionHistory = new Map<number, Map<string, number>>()
        const inletEmissionBudget = new Map<number, number>()
        let gpuUsagePercent = resolveGpuUsagePercent()
        let minStepIntervalMs = BASE_FRAME_MS * (100 / gpuUsagePercent)
        let lastFrameBudgetMs = minStepIntervalMs
        let lastPhysicsStepDurationMs = BASE_FRAME_MS
        let lastPhysicsStepEndTime = performance.now()
        type NavigatorPhaseCode = 0 | 1 | 2

        type NavigatorParticles = {
                positions: Float32Array
                colors?: Float32Array
                fluidPositions?: Float32Array
                fluidRadius?: number
                particleSpacing?: number
                fluidCount?: number
                samplePhases?: Uint8Array
        }
        type RigidBodyTransform = {
                id: number
                position: Vec3
                orientation: [number, number, number, number]
        }
        const NAVIGATOR_PHASE_CODES: Record<Exclude<SceneShapeSnapshot['phase'], 'domain' | 'cloth' | 'outlet'>, NavigatorPhaseCode> = {
                fluid: 0,
                dem: 1,
                rigid: 2,
        }
        const NAVIGATOR_MAX_PARTICLES = 200_000
        const NAVIGATOR_COLOR_LIMIT = 250_000
        const NAVIGATOR_PARTICLE_CACHE_LIMIT = 10

        let navigatorParticlesEnabled = false
        let navigatorParticleSpacing = 0
        let navigatorReadbackInFlight = false
        let pendingNavigatorReadback: { frame: number, updateNavigator: boolean } | null = null
        let exportInProgress = false
        let exportPaused = false
        let exportCancelRequested = false
        let exportPauseResolver: (() => void) | null = null
        let exportStatusHideHandle: number | null = null
        let exportStatusPercent = 0
        let exportStatusMessage = 'Ready to compute'
        let realtimeFps = 0
        let lastClothTimingMs = 0
        let lastClothTimingFrame = -1
        type SolverTiming = {
                fluidMs: number
                demMs: number
                rigidMs: number
                clothMs: number
                couplingMs: number
                totalMs: number
        }
        const frameParticleCache = new Map<number, NavigatorParticles>()
        let sceneBuildRequiresImport = false



        const updateLiveToggleLabel = () => {
                if (liveParticlesToggle) {
                        liveParticlesToggle.checked = navigatorParticlesEnabled
                }
                if (liveToggleHint) {
                        if (sceneBuildRequiresImport) {
                                liveToggleHint.textContent = 'Import required'
                                return
                        }
                        if (navigatorParticlesEnabled) {
                                const fpsDisplay = realtimeFps > 0 ? Math.max(1, Math.round(realtimeFps)) : 0
                                liveToggleHint.textContent = fpsDisplay ? `fps:${fpsDisplay}` : 'fps:…'
                                return
                        }
                        liveToggleHint.textContent = 'Off'
                }
        }

        const handleNavigatorFpsUpdate = (fps: number) => {
                realtimeFps = fps
                if (navigatorParticlesEnabled) {
                        updateLiveToggleLabel()
                }
        }


        const recordSolverTiming = (timing: SolverTiming) => {
                solverTimingSamples.push(timing)
                if (solverTimingSamples.length > SOLVER_TIMING_WINDOW) {
                        solverTimingSamples.shift()
                }
                updateSolverUsageUI()
        }

        const buildObjectDimensions = (shape: SceneShapeSnapshot): Vec3 => [
                Number((shape.bounds.max[0] - shape.bounds.min[0]).toFixed(4)),
                Number((shape.bounds.max[1] - shape.bounds.min[1]).toFixed(4)),
                Number((shape.bounds.max[2] - shape.bounds.min[2]).toFixed(4)),
        ]

        const buildSceneExportSnapshot = (): SceneFileExport => {
                const objects: SceneObjectExport[] = sceneShapes.map((shape) => {
                        const { triangles: _triangles, ...rest } = shape
                        return {
                                ...rest,
                                dimensions: buildObjectDimensions(shape),
                        }
                })

                const simulation: SimulationSettingsExport = {
                        ...resolveSimulationSettings(),
                        coupling: resolveCouplingSettings(),
                        rigidDensity: resolveRigidDensity(),
                        rigidFriction: resolveRigidSettings().friction,
                        dem: resolveDemSimulationSettings(),
                }
                const fps = resolveExportFps()

                return {
                        metadata: {
                                savedAt: new Date().toISOString(),
                                sceneResolution,
                                totalParticles: fluidSimulator.numParticles + demParticleCount + rigidParticleCount,
                        },
                        domain: {
                                size: [...realBoxSize] as Vec3,
                                center: [...currentDomainCenter] as Vec3,
                        },
                        simulation: { ...simulation, fps },
                        objects,
                }
        }
        const clearFrameParticleCache = () => {
                frameParticleCache.clear()
                pendingNavigatorReadback = null
        }

        const cacheNavigatorParticles = (frameIndex: number, particles: NavigatorParticles) => {
                frameParticleCache.set(frameIndex, particles)
                if (frameParticleCache.size <= NAVIGATOR_PARTICLE_CACHE_LIMIT) {
                        return
                }
                const excess = frameParticleCache.size - NAVIGATOR_PARTICLE_CACHE_LIMIT
                for (let i = 0; i < excess; i++) {
                        const oldestKey = frameParticleCache.keys().next().value
                        if (oldestKey === undefined) {
                                break
                        }
                        frameParticleCache.delete(oldestKey)
                }
        }

        sceneEditorHandle = initSceneEditor({
                onSceneChanged: (shapes) => {
                        sceneShapes = shapes
                        sceneDirty = true
                        inletLastEmissionFrame.clear()
                        inletRecentSeeds.clear()
                        inletEmissionHistory.clear()
                        inletEmissionBudget.clear()
                        clearFrameParticleCache()
                        if (navigatorParticlesEnabled) {
                                sceneEditorHandle?.updateParticles(null)
                        }
                        updatePhasePanels()
                },
                getCurrentFrame: () => currentFrameIndex,
                getTimeStep: () => fluidSimulator.stepSeconds,
                isTimelinePlaying: () => isPlaying,
                onClothSettingsChanged: () => {
                        seekToFrame(0, true)
                        isPlaying = false
                        queuedSteps = 0
                        renderPending = true
                        requestFrameIfNeeded()
                },
                onClothTiming: ({ frame, durationMs }) => {
                        lastClothTimingFrame = frame
                        lastClothTimingMs = durationMs
                },
                onFpsUpdate: handleNavigatorFpsUpdate,
                onTimelineSeek: (frame) => seekToFrame(frame, true),
                onPresetLoaded: (data) => {
                        applyInitialConditionDomainSettings(data?.Domain)
                },
                onUnitChanged: () => {
                        updateDomainSizeDisplay()
                        resetPlaybackToStart()
                },
                webgpuDevice: device,
        })

        if (sceneEditorHandle && hasSavedNavigatorTheme) {
                const themePayload: Partial<NavigatorThemeState> = {
                        backgroundColor: navigatorThemeState.backgroundColor,
                        gridColor: navigatorThemeState.gridColor,
                        gridOpacity: navigatorThemeState.gridOpacity,
                        gridThickness: navigatorThemeState.gridThickness,
                };
                if (navigatorAxisColorTouched) {
                        themePayload.axisColor = navigatorThemeState.axisColor;
                }
                sceneEditorHandle.setNavigatorTheme(themePayload);
        }
        if (sceneEditorHandle) {
                sceneEditorHandle.setGravity(simulationGravity)
        }

        const updateEditorDomain = () => {
                if (!sceneEditorHandle) {
                        return;
                }
                const width = realBoxSize[0];
                const height = realBoxSize[1];
                const depth = realBoxSize[2];
                const center: [number, number, number] = [
                        currentDomainCenter[0],
                        currentDomainCenter[1],
                        currentDomainCenter[2],
                ]
                const padding = Math.max(sceneDomainMargin, 0)
                sceneEditorHandle.updateDomain({
                        size: [width, height, depth],
                        center,
                        padding,
                });
        }

        const formatUnitValue = (value: number) => `${(value / getSimulationUnitScale()).toFixed(3)} ${getSimulationUnitKey()}`

        const updateDomainSizeDisplay = () => {
                if (!domainSizeLabel) {
                        return
                }
                const [width, height, depth] = realBoxSize
                domainSizeLabel.textContent = `${formatUnitValue(width)} × ${formatUnitValue(height)} × ${formatUnitValue(depth)}`
        }

        updateDomainSizeDisplay()

        const buildDomainState = (): SceneDomainState => {
                const simulationSize = getSimulationDomainSize()
                const simulationCenter = getSimulationDomainCenter()
                return {
                        size: [...simulationSize] as [number, number, number],
                        halfSize: [
                                simulationSize[0] * 0.5,
                                simulationSize[1] * 0.5,
                                simulationSize[2] * 0.5,
                        ],
                        center: [...simulationCenter] as [number, number, number],
                }
        }

        const resolveEditorDomainFromShapes = (): { size: Vec3; center: Vec3 } => {
                const domainShape = sceneShapes.find((shape) => shape.phase === 'domain')
                if (!domainShape) {
                        return {
                                size: [...realBoxSize] as Vec3,
                                center: [...currentDomainCenter] as Vec3,
                        }
                }
                const bounds = domainShape.bounds
                const size: Vec3 = [
                        Math.max(0, bounds.max[0] - bounds.min[0]),
                        Math.max(0, bounds.max[1] - bounds.min[1]),
                        Math.max(0, bounds.max[2] - bounds.min[2]),
                ]
                const center: Vec3 = [
                        (bounds.max[0] + bounds.min[0]) * 0.5,
                        (bounds.max[1] + bounds.min[1]) * 0.5,
                        (bounds.max[2] + bounds.min[2]) * 0.5,
                ]
                return { size, center }
        }

        const rebuildRigidBodiesForFrame = (frameIndex: number, force = false, fixedOnly = false) => {
                if (sceneBuildRequiresImport || sceneParticleSpacing <= 0 || sceneShapes.length === 0) {
                        return
                }
                if (!force && !fixedOnly && lastRigidFrameApplied === frameIndex) {
                        return
                }

                const hasRigidShapes = sceneShapes.some((shape) => shape.phase === 'rigid')
                if (!hasRigidShapes) {
                        rigidSimulator.setBodies([], fluidSimulator.numParticles + demParticleCount)
                        activeRigidBodies = []
                        refreshCouplingResources()
                        rigidSimulator.refreshBindings()
                        rigidParticleCount = 0
                        sceneEditorHandle?.updateRigidBodies(null)
                        syncCouplingCoefficients()
                        lastRigidFrameApplied = frameIndex
                        return
                }

                const rigidLimit = Math.max(0, numParticlesMax - (fluidSimulator.numParticles + demParticleCount))
                const rigidDensity = resolveRigidDensity()
                const domainState = buildDomainState()
                const { rigidBodies, shapeVolumes } = buildRigidBodiesForFrame(
                        sceneShapes,
                        domainState,
                        sceneParticleSpacing,
                        sceneDomainMargin,
                        {
                                rigidDensity,
                        },
                        frameIndex,
                        rigidLimit,
                )
                sceneVolumes = shapeVolumes

                rigidSimulator.setParticleSpacing(sceneParticleSpacing)

                if (fixedOnly && rigidSimulator.updateFixedBodies(rigidBodies)) {
                } else {
                        rigidSimulator.setBodies(rigidBodies, fluidSimulator.numParticles + demParticleCount)
                }
                activeRigidBodies = rigidBodies
                rigidSimulator.refreshBindings()
                refreshCouplingResources()
                rigidParticleCount = rigidSimulator.totalParticles
                syncCouplingCoefficients()
                lastRigidFrameApplied = frameIndex
        }





        const updateRenderDiameterForDomain = (size: number[]) => {
                const halfSize: Vec3 = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5]
                const fallbackDiameter = resolveRenderDiameter(halfSize)
                const diameter = sceneParticleDiameter > 0 ? sceneParticleDiameter : fallbackDiameter
                if (sceneHasFluidSimulation) {
                        fluidSimulator.renderDiameter = diameter
                }
                navigatorFluidRadius = sceneParticleRadius > 0 ? sceneParticleRadius : diameter * 0.5

        }

        const updatePlayButtonLabel = () => {
                if (!timelinePlayButton) return
                timelinePlayButton.textContent = isPlaying ? 'Pause' : 'Play'
        }

        const updateGpuUsageDisplay = () => {
                if (gpuUsageValue) {
                        gpuUsageValue.textContent = `${gpuUsagePercent}%`
                }
        }

        const updateTimelineUI = () => {
                if (timelineSlider) {
                        timelineSlider.value = Math.min(currentFrameIndex, maxTimelineFrames).toString()
                }
                if (timelineCurrentFrameInput) {
                        timelineCurrentFrameInput.value = currentFrameIndex.toString()
                }
                if (timelineStepBack) {
                        timelineStepBack.disabled = currentFrameIndex <= 0 && !queuedSteps
                }
                if (timelineStepForward && timelineSlider) {
                        const target = Math.min(Number(timelineSlider.max) || maxTimelineFrames, maxTimelineFrames)
                        timelineStepForward.disabled = currentFrameIndex >= target && queuedSteps === 0
                }
        }

        const setTimelineEndFrame = (endFrame: number) => {
                const clamped = Math.max(0, Math.floor(endFrame))
                maxTimelineFrames = clamped
                if (timelineSlider) {
                        timelineSlider.max = clamped.toString()
                        if (currentFrameIndex > clamped) {
                                currentFrameIndex = clamped
                        }
                        if (Number(timelineSlider.value) > clamped) {
                                timelineSlider.value = clamped.toString()
                        }
                }
                updateTimelineUI()
        }

        const updateParticleTotalDisplay = () => {
                const total = fluidSimulator.numParticles + demParticleCount + rigidParticleCount
                if (particleTotalLabel) {
                        particleTotalLabel.textContent = `Total particles in domain: ${total.toLocaleString()}`
                }
                if (navigatorParticleTotal) {
                        navigatorParticleTotal.textContent = total.toLocaleString()
                }
                if (sceneInfoFluidLabel) {
                        sceneInfoFluidLabel.textContent = fluidSimulator.numParticles.toLocaleString()
                }
                if (sceneInfoFluidRow) {
                        sceneInfoFluidRow.classList.toggle('hidden', fluidSimulator.numParticles <= 0)
                }
                if (navigatorParticleFluidLabel) {
                        navigatorParticleFluidLabel.textContent = fluidSimulator.numParticles.toLocaleString()
                }
                if (navigatorParticleFluidRow) {
                        navigatorParticleFluidRow.classList.toggle('hidden', fluidSimulator.numParticles <= 0)
                }
                if (sceneInfoSolidLabel) {
                        sceneInfoSolidLabel.textContent = rigidParticleCount.toLocaleString()
                }
                if (sceneInfoSolidRow) {
                        sceneInfoSolidRow.classList.toggle('hidden', rigidParticleCount <= 0)
                }
                if (navigatorParticleSolidLabel) {
                        navigatorParticleSolidLabel.textContent = rigidParticleCount.toLocaleString()
                }
                if (navigatorParticleSolidRow) {
                        navigatorParticleSolidRow.classList.toggle('hidden', rigidParticleCount <= 0)
                }
                if (sceneInfoDemLabel) {
                        sceneInfoDemLabel.textContent = demParticleCount.toLocaleString()
                }
                if (sceneInfoDemRow) {
                        sceneInfoDemRow.classList.toggle('hidden', demParticleCount <= 0)
                }
                if (navigatorParticleDemLabel) {
                        navigatorParticleDemLabel.textContent = demParticleCount.toLocaleString()
                }
                if (navigatorParticleDemRow) {
                        navigatorParticleDemRow.classList.toggle('hidden', demParticleCount <= 0)
                }
        }



        const emitInletParticles = () => {
                if (sceneParticleSpacing <= 0 || sceneVolumes.length === 0) {
                        return
                }
                const inletShapes = sceneShapes.filter((shape) => shape.isInlet && (shape.phase === 'fluid' || shape.phase === 'dem'))
                if (inletShapes.length === 0) {
                        return
                }
                const simulationDomainSize = getSimulationDomainSize()
                const simulationDomainCenter: [number, number, number] = [0, 0, 0]
                const volumeById = new Map<number, ShapeVolume>(sceneVolumes.map((volume) => [volume.id, volume]))
                const exclusionVolumes = sceneVolumes.filter((volume) => volume.phase === 'rigid' || volume.phase === 'dem')
                const fluidSeeds: Array<{ position: [number, number, number], velocity: [number, number, number] }> = []
                const demSeeds: Array<{ position: [number, number, number], velocity: [number, number, number] }> = []

                const remainingCapacity = () => numParticlesMax - (fluidSimulator.numParticles + demParticleCount + rigidParticleCount + fluidSeeds.length + demSeeds.length)

                const getVoxelKey = (pos: [number, number, number]) => {
                        const kx = Math.floor(pos[0] / sceneParticleSpacing)
                        const ky = Math.floor(pos[1] / sceneParticleSpacing)
                        const kz = Math.floor(pos[2] / sceneParticleSpacing)
                        return `${kx},${ky},${kz}`
                }

                const volumeCellEstimate = (volume: ShapeVolume) => {
                        const dx = Math.max(0, volume.max[0] - volume.min[0])
                        const dy = Math.max(0, volume.max[1] - volume.min[1])
                        const dz = Math.max(0, volume.max[2] - volume.min[2])
                        const voxelVolume = Math.max(Math.pow(sceneParticleSpacing, 3), 1e-6)
                        return (dx * dy * dz) / voxelVolume
                }

                const resolveCooldownFrames = (velocity: [number, number, number]) => {
                        const speed = Math.hypot(velocity[0], velocity[1], velocity[2])
                        const minSpacing = Math.max(sceneParticleSpacing * 0.9, 0)
                        const minFrames = 1
                        const travelPerFrame = speed * fluidSimulator.stepSeconds
                        if (!Number.isFinite(travelPerFrame) || travelPerFrame <= 0) {
                                return Infinity
                        }
                        const rawCooldown = Math.ceil(minSpacing / travelPerFrame)
                        return Math.max(minFrames, rawCooldown)
                }

                for (const inlet of inletShapes) {
                        if (remainingCapacity() <= 0) break

                        const volume = volumeById.get(inlet.id)
                        if (!volume) continue

                        const inletVelocity = resolveInletVelocity(inlet)
                        const cooldownFrames = resolveCooldownFrames(inletVelocity)

                        if (!inletEmissionHistory.has(inlet.id)) {
                                inletEmissionHistory.set(inlet.id, new Map())
                        }
                        const history = inletEmissionHistory.get(inlet.id)!
                        if (currentFrameIndex % 100 === 0) {
                                const expireFrame = currentFrameIndex - 200
                                for (const [key, frame] of history.entries()) {
                                        if (frame < expireFrame) history.delete(key)
                                }
                        }

                        const align = (val: number) => Math.floor(val / sceneParticleSpacing) * sceneParticleSpacing + sceneParticleSpacing * 0.5
                        const minX = align(volume.min[0])
                        const maxX = volume.max[0]
                        const minY = align(volume.min[1])
                        const maxY = volume.max[1]
                        const minZ = align(volume.min[2])
                        const maxZ = volume.max[2]

                        const speed = Math.hypot(inletVelocity[0], inletVelocity[1], inletVelocity[2])
                        const travelDist = speed * fluidSimulator.stepSeconds
                        const spacing = Math.max(sceneParticleSpacing, 1e-6)
                        const perFrameBudget = travelDist / spacing
                        const accumulatedBudget = (inletEmissionBudget.get(inlet.id) ?? 0) + (Number.isFinite(perFrameBudget) ? perFrameBudget : 0)
                        const numSteps = Math.max(0, Math.floor(accumulatedBudget))
                        inletEmissionBudget.set(inlet.id, Math.max(0, accumulatedBudget - numSteps))
                        if (numSteps <= 0) continue
                        const stepVec: [number, number, number] = speed > 1e-6
                                ? [
                                        (inletVelocity[0] / speed) * sceneParticleSpacing,
                                        (inletVelocity[1] / speed) * sceneParticleSpacing,
                                        (inletVelocity[2] / speed) * sceneParticleSpacing
                                ]
                                : [0, 0, 0]

                        let generated = 0
                        for (let step = 0; step < numSteps; step++) {
                                const offsetX = stepVec[0] * step
                                const offsetY = stepVec[1] * step
                                const offsetZ = stepVec[2] * step

                                for (let z = minZ; z <= maxZ; z += sceneParticleSpacing) {
                                        for (let y = minY; y <= maxY; y += sceneParticleSpacing) {
                                                for (let x = minX; x <= maxX; x += sceneParticleSpacing) {
                                                        if (remainingCapacity() <= 0) break

                                                        const base: [number, number, number] = [x, y, z]
                                                        const candidate: [number, number, number] = [
                                                                base[0] + offsetX,
                                                                base[1] + offsetY,
                                                                base[2] + offsetZ
                                                        ]

                                                        const halfClamp: [number, number, number] = [
                                                                Math.max(0, simulationDomainSize[0] * 0.5 - sceneDomainMargin),
                                                                Math.max(0, simulationDomainSize[1] * 0.5 - sceneDomainMargin),
                                                                Math.max(0, simulationDomainSize[2] * 0.5 - sceneDomainMargin),
                                                        ]
                                                        if (
                                                                Math.abs(candidate[0] - simulationDomainCenter[0]) > halfClamp[0] ||
                                                                Math.abs(candidate[1] - simulationDomainCenter[1]) > halfClamp[1] ||
                                                                Math.abs(candidate[2] - simulationDomainCenter[2]) > halfClamp[2]
                                                        ) continue

                                                        if (!isPointInsideVolume(base, volume)) continue
                                                        if (volume.primitive === 'sphere') {
                                                                const dx = base[0] - volume.center[0]
                                                                const dy = base[1] - volume.center[1]
                                                                const dz = base[2] - volume.center[2]
                                                                if (dx * dx + dy * dy + dz * dz > volume.radiusSquared) continue
                                                        }

                                                        if (exclusionVolumes.some((other) => other.id !== volume.id && isPointInsideVolume(candidate, other))) continue

                                                        const key = getVoxelKey(candidate)
                                                        const lastFrame = history.get(key)

                                                        if (lastFrame !== undefined && (currentFrameIndex - lastFrame) < cooldownFrames) {
                                                                continue
                                                        }

                                                        const midpoint: [number, number, number] = [
                                                                (base[0] + candidate[0]) * 0.5,
                                                                (base[1] + candidate[1]) * 0.5,
                                                                (base[2] + candidate[2]) * 0.5
                                                        ]
                                                        if (exclusionVolumes.some((other) => other.id !== volume.id && isPointInsideVolume(midpoint, other))) continue

                                                        const targetSeeds = inlet.phase === 'dem' ? demSeeds : fluidSeeds
                                                        targetSeeds.push({ position: candidate, velocity: inletVelocity })

                                                        history.set(key, currentFrameIndex)
                                                        generated++
                                                }
                                        }
                                }
                        }
                }

                const addedFluid = fluidSeeds.length > 0 ? fluidSimulator.injectParticles(fluidSeeds) : 0
                if (addedFluid > 0 && demParticleCount > 0) {
                        demSimulator.shiftParticles(addedFluid)
                } else if (addedFluid > 0) {
                        demSimulator.setStartIndex(fluidSimulator.numParticles)
                }

                const addedDem = demSeeds.length > 0 ? demSimulator.injectParticles(demSeeds) : 0

                if (addedDem > 0) {
                        demParticleCount += addedDem
                }

                if (addedFluid > 0 || addedDem > 0) {
                        updateParticleTotalDisplay()

                        if (rigidParticleCount > 0) {
                                rigidSimulator.shiftStartIndex(fluidSimulator.numParticles + demParticleCount)
                        }
                }
        }

        const requestFrameIfNeeded = () => {
                if (!rafScheduled) {
                        rafScheduled = true
                        requestAnimationFrame(frame)
                }
        }

        const applyPhaseColorSelections = (options?: {
                fluidMin?: ColorKey
                fluidMax?: ColorKey
                demMin?: ColorKey
                demMax?: ColorKey
                rigid?: RigidColorScheme
        }) => {
                if (options?.fluidMin) {
                        fluidColorSelection = {
                                ...fluidColorSelection,
                                gradient: {
                                        ...fluidColorSelection.gradient,
                                        min: resolveColorKey(options.fluidMin, fluidColorSelection.gradient.min),
                                },
                        }
                }
                if (options?.fluidMax) {
                        fluidColorSelection = {
                                ...fluidColorSelection,
                                gradient: {
                                        ...fluidColorSelection.gradient,
                                        max: resolveColorKey(options.fluidMax, fluidColorSelection.gradient.max),
                                },
                        }
                }
                if (options?.demMin) {
                        demColorSelection = {
                                ...demColorSelection,
                                gradient: {
                                        ...demColorSelection.gradient,
                                        min: resolveColorKey(options.demMin, demColorSelection.gradient.min),
                                },
                        }
                }
                if (options?.demMax) {
                        demColorSelection = {
                                ...demColorSelection,
                                gradient: {
                                        ...demColorSelection.gradient,
                                        max: resolveColorKey(options.demMax, demColorSelection.gradient.max),
                                },
                        }
                }
                if (options?.rigid) {
                        currentRigidScheme = resolveColorKey(options.rigid, currentRigidScheme)
                }

                currentFluidColors = buildGradientColors(fluidColorSelection.gradient)
                currentDemColors = buildGradientColors(demColorSelection.gradient)
                currentRigidColor = RIGID_COLOR_SCHEMES[currentRigidScheme]
                syncPhaseColorInputs()

                clearFrameParticleCache()
                if (navigatorParticlesEnabled) {
                        void syncNavigatorParticles(currentFrameIndex, true)
                }
                renderPending = true
                requestFrameIfNeeded()
        }

        const applyPendingSceneBuild = () => {
                if (!sceneBuildRequiresImport) {
                        return
                }
                sceneBuildRequiresImport = false
                rebuildSceneIfNeeded(true)
                renderPending = true
                requestFrameIfNeeded()
                updateLiveToggleLabel()
        }

        const setNavigatorParticlesEnabled = (enabled: boolean) => {
                navigatorParticlesEnabled = enabled
                sceneEditorHandle?.setNavigatorRealtimeEnabled(enabled)

                if (enabled) {
                        applyPendingSceneBuild()
                }

                if (!enabled) {
                        clearFrameParticleCache()
                        sceneEditorHandle?.updateParticles(null)
                        sceneEditorHandle?.updateRigidBodies(null)
                        measuredFluidVelocity = { min: null, max: null }
                        measuredDemVelocity = { min: null, max: null }
                        lastClothTimingMs = 0
                        lastClothTimingFrame = -1
                        resetNavigatorVelocityWarning()
                        updateVelocityRangeUI()
                        updateLiveToggleLabel()
                        return
                }

                const cached = frameParticleCache.get(currentFrameIndex)
                if (cached) {
                        deliverNavigatorParticles(cached.positions.length ? cached : null, true)
                }

                renderPending = true
                void syncNavigatorParticles(currentFrameIndex, true)
                requestFrameIfNeeded()
                updateLiveToggleLabel()
        }

        const ensureRigidBodyReadbackBuffer = (byteLength: number) => {
                if (byteLength <= 0) {
                        return
                }
                if (rigidBodyReadback && rigidBodyReadbackSize >= byteLength) {
                        return
                }
                rigidBodyReadback?.destroy()
                rigidBodyReadback = device.createBuffer({
                        label: 'rigid body readback buffer',
                        size: byteLength,
                        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
                })
                rigidBodyReadbackSize = byteLength
        }

        const buildEditorParticles = (
                floats: Float32Array,
                totalParticles: number,
                fluidCount: number,
                demCount: number,
                rigidCount: number,
        ): NavigatorParticles => {
                const stride = Math.max(1, Math.ceil(totalParticles / NAVIGATOR_MAX_PARTICLES))
                const sampleCount = Math.ceil(totalParticles / stride)
                const includeColors = sampleCount <= NAVIGATOR_COLOR_LIMIT
                const positions = new Float32Array(sampleCount * 3)
                const colors = includeColors ? new Float32Array(sampleCount * 3) : undefined
                const samplePhases = new Uint8Array(sampleCount)
                const centerScale = 1
                const simulationDomainCenter = getSimulationDomainCenter()
                const fluidBaseColor = currentFluidColors.velocityMin
                const fluidHotColor = currentFluidColors.velocityMax
                const demBaseColor = currentDemColors.velocityMin
                const demHotColor = currentDemColors.velocityMax
                const rigidColor = currentRigidColor

                const sampleSpeeds = includeColors ? new Float32Array(sampleCount) : null
                let maxFluidSpeed = 0
                let maxDemSpeed = 0
                let minFluidSpeed = Number.POSITIVE_INFINITY
                let minDemSpeed = Number.POSITIVE_INFINITY
                let hasFluidSamples = false
                let hasDemSamples = false

                const fluidPositions = new Float32Array(fluidCount * 3)
                for (let i = 0; i < fluidCount; i++) {
                        const base = i * POSVEL_STRIDE_FLOATS
                        const px = floats[base + 0]
                        const py = floats[base + 1]
                        const pz = floats[base + 2]
                        fluidPositions[3 * i + 0] = (px + simulationDomainCenter[0]) * centerScale
                        fluidPositions[3 * i + 1] = (py + simulationDomainCenter[1]) * centerScale
                        fluidPositions[3 * i + 2] = (pz + simulationDomainCenter[2]) * centerScale
                }

                const lerpColor = (start: readonly [number, number, number], end: readonly [number, number, number], t: number): [number, number, number] => [
                        start[0] + (end[0] - start[0]) * t,
                        start[1] + (end[1] - start[1]) * t,
                        start[2] + (end[2] - start[2]) * t,
                ]

                for (let i = 0; i < sampleCount; i++) {
                        const sourceIndex = i * stride
                        if (sourceIndex >= totalParticles) {
                                break
                        }
                        const base = sourceIndex * POSVEL_STRIDE_FLOATS
                        const px = floats[base + 0]
                        const py = floats[base + 1]
                        const pz = floats[base + 2]

                        positions[3 * i + 0] = (px + simulationDomainCenter[0]) * centerScale
                        positions[3 * i + 1] = (py + simulationDomainCenter[1]) * centerScale
                        positions[3 * i + 2] = (pz + simulationDomainCenter[2]) * centerScale

                        if (sourceIndex < fluidCount) {
                                samplePhases[i] = NAVIGATOR_PHASE_CODES.fluid
                        } else if (sourceIndex < fluidCount + demCount) {
                                samplePhases[i] = NAVIGATOR_PHASE_CODES.dem
                        } else {
                                samplePhases[i] = NAVIGATOR_PHASE_CODES.rigid
                        }

                        const velocityBase = sourceIndex * POSVEL_STRIDE_FLOATS
                        const vx = floats[velocityBase + 3]
                        const vy = floats[velocityBase + 4]
                        const vz = floats[velocityBase + 5]
                        const speed = Math.hypot(vx, vy, vz)
                        if (sourceIndex < fluidCount) {
                                hasFluidSamples = true
                                maxFluidSpeed = Math.max(maxFluidSpeed, speed)
                                minFluidSpeed = Math.min(minFluidSpeed, speed)
                        } else if (sourceIndex < fluidCount + demCount) {
                                hasDemSamples = true
                                maxDemSpeed = Math.max(maxDemSpeed, speed)
                                minDemSpeed = Math.min(minDemSpeed, speed)
                        }
                        if (sampleSpeeds) {
                                sampleSpeeds[i] = speed
                        }
                }

                measuredFluidVelocity = {
                        min: hasFluidSamples && Number.isFinite(minFluidSpeed) ? minFluidSpeed : hasFluidSamples ? 0 : null,
                        max: hasFluidSamples ? maxFluidSpeed : null,
                }
                measuredDemVelocity = {
                        min: hasDemSamples && Number.isFinite(minDemSpeed) ? minDemSpeed : hasDemSamples ? 0 : null,
                        max: hasDemSamples ? maxDemSpeed : null,
                }
                updateVelocityRangeUI()

                if (colors && sampleSpeeds) {
                        const resolveRange = (range: VelocityRange, measuredMax: number) => {
                                const min = Math.max(0, range.min ?? 0)
                                const inferredMax = range.max ?? measuredMax
                                const max = inferredMax > min ? inferredMax : min + 0.0001
                                const span = Math.max(max - min, 0.0001)
                                return { min, span }
                        }

                        const fluidRange = resolveRange(fluidVelocityRange, maxFluidSpeed)
                        const demRange = resolveRange(demVelocityRange, maxDemSpeed)

                        for (let i = 0; i < sampleCount; i++) {
                                const sourceIndex = i * stride
                                if (sourceIndex >= totalParticles) {
                                        break
                                }

                                let color: PhaseColor
                                const speed = sampleSpeeds[i]
                                if (sourceIndex < fluidCount) {
                                        const normalized = clamp01((speed - fluidRange.min) / fluidRange.span)
                                        color = lerpColor(fluidBaseColor, fluidHotColor, normalized)
                                } else if (sourceIndex < fluidCount + demCount) {
                                        const normalized = clamp01((speed - demRange.min) / demRange.span)
                                        color = lerpColor(demBaseColor, demHotColor, normalized)
                                } else {
                                        color = rigidColor
                                }
                                colors[3 * i + 0] = color[0]
                                colors[3 * i + 1] = color[1]
                                colors[3 * i + 2] = color[2]
                        }
                }

                const particleSpacing = sceneParticleSpacing > 0
                        ? sceneParticleSpacing
                        : 0

                return {
                        positions,
                        colors,
                        fluidPositions,
                        fluidRadius: navigatorFluidRadius,
                        particleSpacing,
                        fluidCount,
                        samplePhases,
                }
        }

        const buildRigidBodyTransforms = (buffer: ArrayBuffer, bodies: RigidBodySeed[]): RigidBodyTransform[] => {
                const transforms: RigidBodyTransform[] = []
                if (!bodies.length) {
                        return transforms
                }
                const view = new DataView(buffer)
                const centerScale = 1
                const simulationDomainCenter = getSimulationDomainCenter()
                const centerOffset: Vec3 = [
                        simulationDomainCenter[0] * centerScale,
                        simulationDomainCenter[1] * centerScale,
                        simulationDomainCenter[2] * centerScale,
                ]
                for (let i = 0; i < bodies.length; i++) {
                        const body = bodies[i]
                        if (body.motion !== 'dynamic') {
                                continue
                        }
                        const base = i * RIGID_BODY_STRIDE
                        const position: Vec3 = [
                                view.getFloat32(base + 0, true) * centerScale + centerOffset[0],
                                view.getFloat32(base + 4, true) * centerScale + centerOffset[1],
                                view.getFloat32(base + 8, true) * centerScale + centerOffset[2],
                        ]
                        const orientation: [number, number, number, number] = [
                                view.getFloat32(base + 64, true),
                                view.getFloat32(base + 68, true),
                                view.getFloat32(base + 72, true),
                                view.getFloat32(base + 76, true),
                        ]
                        transforms.push({ id: body.id, position, orientation })
                }
                return transforms
        }

        function deliverNavigatorParticles(particles: NavigatorParticles | null, updateNavigator: boolean) {
                if (updateNavigator && navigatorParticlesEnabled) {
                        sceneEditorHandle?.updateParticles(particles)
                }
        }

        function deliverRigidBodies(bodies: RigidBodyTransform[] | null, updateNavigator: boolean) {
                if (updateNavigator && navigatorParticlesEnabled) {
                        sceneEditorHandle?.updateRigidBodies(bodies)
                }
        }





        const syncNavigatorParticles = async (frameIndex: number, updateNavigator: boolean) => {
                if (!sceneEditorHandle || exportInProgress) {
                        return
                }

                if (!updateNavigator) {
                        return
                }



                const totalParticles = fluidSimulator.numParticles + demParticleCount + rigidParticleCount

                const cached = frameParticleCache.get(frameIndex)
                const hasDynamicRigidBodies = activeRigidBodies.some((body) => body.motion === 'dynamic')
                if (cached) {
                        cacheNavigatorParticles(frameIndex, cached)
                        deliverNavigatorParticles(cached.positions.length ? cached : null, updateNavigator)
                        if (!hasDynamicRigidBodies) {
                                return
                        }
                }

                if (totalParticles === 0) {
                        cacheNavigatorParticles(frameIndex, { positions: new Float32Array() })
                        deliverNavigatorParticles(null, updateNavigator)
                        if (!hasDynamicRigidBodies) {
                                deliverRigidBodies(null, updateNavigator)
                        }
                        return
                }

                if (navigatorReadbackInFlight) {
                        pendingNavigatorReadback = { frame: frameIndex, updateNavigator }
                        return
                }

                navigatorReadbackInFlight = true
                const bytes = POSVEL_STRIDE_BYTES * totalParticles
                const rigidBodyBuffer = rigidSimulator.getRigidBodyBuffer()
                const rigidBodyCount = rigidSimulator.getRigidBodyCount()
                const rigidBytes = hasDynamicRigidBodies ? rigidBodyCount * RIGID_BODY_STRIDE : 0
                if (hasDynamicRigidBodies && rigidBodyBuffer && rigidBytes > 0) {
                        ensureRigidBodyReadbackBuffer(rigidBytes)
                }
                try {
                        const enc = device.createCommandEncoder()
                        if (!cached) {
                                enc.copyBufferToBuffer(particlesRenderBuffer, 0, posvelReadback, 0, bytes)
                        }
                        if (hasDynamicRigidBodies && rigidBodyBuffer && rigidBodyReadback && rigidBytes > 0) {
                                enc.copyBufferToBuffer(rigidBodyBuffer, 0, rigidBodyReadback, 0, rigidBytes)
                        }
                        device.queue.submit([enc.finish()])
                        await device.queue.onSubmittedWorkDone()
                        const mapPromises: Promise<void>[] = []
                        if (!cached) {
                                mapPromises.push(posvelReadback.mapAsync(GPUMapMode.READ, 0, bytes))
                        }
                        if (hasDynamicRigidBodies && rigidBodyReadback && rigidBytes > 0) {
                                mapPromises.push(rigidBodyReadback.mapAsync(GPUMapMode.READ, 0, rigidBytes))
                        }
                        await Promise.all(mapPromises)
                        if (!cached) {
                                const mapped = posvelReadback.getMappedRange(0, bytes)
                                const floats = new Float32Array(mapped.slice(0))
                                posvelReadback.unmap()

                                const particles = buildEditorParticles(
                                        floats,
                                        totalParticles,
                                        fluidSimulator.numParticles,
                                        demParticleCount,
                                        rigidParticleCount,
                                )
                                navigatorParticleSpacing = particles.particleSpacing ?? 0

                                cacheNavigatorParticles(frameIndex, particles)

                                deliverNavigatorParticles(particles, updateNavigator)
                        }
                        if (hasDynamicRigidBodies && rigidBodyReadback && rigidBytes > 0) {
                                const rigidMapped = rigidBodyReadback.getMappedRange(0, rigidBytes)
                                const rigidCopy = rigidMapped.slice(0)
                                rigidBodyReadback.unmap()
                                const transforms = buildRigidBodyTransforms(rigidCopy, activeRigidBodies)
                                deliverRigidBodies(transforms.length ? transforms : null, updateNavigator)
                        }
                } catch (err) {
                        console.error('Navigator particle sync failed', err)
                } finally {
                        navigatorReadbackInFlight = false
                        if (pendingNavigatorReadback) {
                                const { frame, updateNavigator: shouldUpdate } = pendingNavigatorReadback
                                pendingNavigatorReadback = null
                                void syncNavigatorParticles(frame, shouldUpdate)
                        }
                }
        }

        const resetTimelineState = () => {
                isPlaying = false
                queuedSteps = 0
                currentFrameIndex = 0
                renderPending = true
                clearFrameParticleCache()
                updatePlayButtonLabel()
                updateTimelineUI()
        }

        const applySceneResolution = (value: number, requireManualImport = true) => {
                const resolved = Math.max(1, Math.floor(value))
                sceneResolution = resolved
                if (resolutionInput) {
                        resolutionInput.value = resolved.toString()
                }
                sceneDirty = true
                sceneBuildRequiresImport = requireManualImport
                resetPlaybackToStart()
                renderPending = false
                if (!requireManualImport) {
                        rebuildSceneIfNeeded(true)
                        requestFrameIfNeeded()
                }
                updateLiveToggleLabel()
        }

        const applyBoxWidthChange = () => {
                const sliderValue = sliderElement ? parseInt(sliderElement.value || '100', 10) : 100
                const targetRatio = sliderValue / 200 + 0.5

                realBoxSize[2] = initBoxSize[2] * targetRatio
                const simulationSize = getSimulationDomainSize()
                fluidSimulator.updateDomainSize(simulationSize)
                demSimulator.updateDomainSize(simulationSize)
                rigidSimulator.setDomainSize(simulationSize)
                refreshCouplingResources()
                updateRenderDiameterForDomain(simulationSize)
                updateEditorDomain()
                updateDomainSizeDisplay()
        }

        const rebuildSceneIfNeeded = (forceReset = false, allowPendingImport = false) => {
                if (sceneBuildRequiresImport && !allowPendingImport) {
                        return
                }
                let didReset = false

                if (pendingParticleCount !== null) {
                        currentFluidParticleCount = pendingParticleCount
                        initBoxSize = [...fluidInitBoxSize]
                        const simulationInitBoxSize = toSimulationVec3(initBoxSize as Vec3)
                        fluidSimulator.initialize(currentFluidParticleCount, simulationInitBoxSize)
                        demSimulator.setStartIndex(fluidSimulator.numParticles)
                        demSimulator.loadCustomState(new ArrayBuffer(0), simulationInitBoxSize)
                        rigidSimulator.setBodies([], fluidSimulator.numParticles)
                        activeRigidBodies = []
                        sceneEditorHandle?.updateRigidBodies(null)
                        refreshCouplingResources()
                        rigidSimulator.refreshBindings()
                        demParticleCount = 0
                        rigidParticleCount = 0
                        syncCouplingCoefficients()
                        lastRigidFrameApplied = -1
                        sceneVolumes = []
                        sceneDomainMargin = 0
                        sceneParticleSpacing = 0
                        sceneParticleRadius = 0
                        sceneParticleDiameter = 0
                        sceneHasFluidSimulation = false

                        realBoxSize = [...initBoxSize]
                        currentDomainCenter = [0, 0, 0]
                        if (sliderElement) {
                                sliderElement.value = "100"
                        }
                        updateRenderDiameterForDomain(simulationInitBoxSize)
                        rigidSimulator.setDomainSize(simulationInitBoxSize)
                        pendingParticleCount = null
                        didReset = true
                }

                if (sceneDirty || forceReset) {
                        const editorDomain = resolveEditorDomainFromShapes()
                        initBoxSize = [...editorDomain.size]
                        realBoxSize = [...editorDomain.size]
                        currentDomainCenter = [...editorDomain.center] as [number, number, number]

                        if (!navigatorParticlesEnabled && !exportInProgress) {
                                sceneBuildRequiresImport = true
                                updateEditorDomain()
                                updateDomainSizeDisplay()
                                didReset = true
                                return
                        }

                        const rigidDensity = resolveRigidDensity()
                        let userApprovedHighCount = false
                        let userDeniedHighCount = false
                        const checkLimit = (count: number) => {
                                if (count > 2000000 && !userApprovedHighCount && !userDeniedHighCount) {
                                        if (confirm('The total number of particles has now reached ' + count.toLocaleString() + ' particles, which takes more memory to load, do you want to continue with this high resolution setup?')) {
                                                userApprovedHighCount = true
                                                return true
                                        } else {
                                                userDeniedHighCount = true
                                                return false
                                        }
                                }
                                return !userDeniedHighCount
                        }

                        const sceneData = buildScenePhaseParticles(sceneShapes, initBoxSize, sceneResolution, {
                                rigidDensity,
                        }, currentFrameIndex, checkLimit)

                        if (userDeniedHighCount) {
                                if (resolutionInput) {
                                        resolutionInput.value = lastSceneResolution.toString()
                                }
                                applySceneResolution(lastSceneResolution, false)
                                return
                        }
                        lastSceneResolution = sceneResolution

                        sceneVolumes = sceneData.shapeVolumes
                        sceneDomainMargin = sceneData.domainMargin
                        sceneParticleSpacing = sceneData.particleSpacing
                        sceneParticleRadius = sceneData.particleRadius
                        sceneParticleDiameter = sceneData.particleDiameter
                        sceneHasFluidSimulation =
                                Boolean(sceneData.fluid) ||
                                sceneData.shapesInSimulation.some((shape) => shape.isInlet && shape.phase === 'fluid')
                        rigidSimulator.setParticleSpacing(sceneData.particleSpacing)
                        if (sceneHasFluidSimulation && sceneData.particleDiameter > 0) {
                                fluidSimulator.renderDiameter = sceneData.particleDiameter
                        }
                        currentFluidParticleCount = sceneData.fluid?.numParticles ?? 0
                        if (sceneData.fluid) {
                                fluidSimulator.loadCustomState(
                                        sceneData.fluid.particleData,
                                        sceneData.domain.size,
                                        sceneData.particleSpacing,
                                )
                        } else {
                                fluidSimulator.initialize(currentFluidParticleCount, sceneData.domain.size, sceneData.particleSpacing)
                        }
                        demSimulator.setStartIndex(fluidSimulator.numParticles)
                        if (sceneData.dem) {
                                demSimulator.loadCustomState(sceneData.dem.particleData, sceneData.domain.size, sceneData.particleSpacing)
                                demParticleCount = demSimulator.numParticles
                        } else {
                                demSimulator.loadCustomState(new ArrayBuffer(0), sceneData.domain.size, sceneData.particleSpacing)
                                demParticleCount = 0
                        }
                        rigidSimulator.setBodies(sceneData.rigidBodies, fluidSimulator.numParticles + demParticleCount)
                        activeRigidBodies = sceneData.rigidBodies
                        if (sceneData.rigidBodies.length === 0) {
                                sceneEditorHandle?.updateRigidBodies(null)
                        }



                        refreshCouplingResources()
                        rigidSimulator.refreshBindings()
                        rigidParticleCount = rigidSimulator.totalParticles
                        syncCouplingCoefficients()
                        lastRigidFrameApplied = currentFrameIndex
                        if (sliderElement) {
                                sliderElement.value = "100"
                        }
                        updateRenderDiameterForDomain(sceneData.domain.size)
                        sceneDirty = false
                        didReset = true
                }

                if (didReset || forceReset) {
                        resetTimelineState()
                        applyBoxWidthChange()
                        updateParticleTotalDisplay()
                }
        }

        const renderSimulation = (advancePhysics: boolean, frameForCache: number | null) => {
                applyBoxWidthChange()
                if (advancePhysics) {
                        syncCouplingCoefficients()
                }
                const frameStart = performance.now()
                let demDuration = 0
                let rigidDuration = 0
                let fluidDuration = 0
                if (advancePhysics) {
                        rebuildRigidBodiesForFrame(currentFrameIndex, true, true)
                } else {
                        rebuildRigidBodiesForFrame(currentFrameIndex, false, true)
                }

                if (advancePhysics) {
                        emitInletParticles()
                }


                const commandEncoder = device.createCommandEncoder()
                const shouldRunDem = advancePhysics && demParticleCount > 0
                const shouldRunRigid = advancePhysics && rigidParticleCount > 0
                const shouldRunFluid = advancePhysics && fluidSimulator.numParticles > 0
                if (advancePhysics) {
                        rigidSimulator.clearForces()
                        if (shouldRunDem) {
                                const demStart = performance.now()
                                demSimulator.step(commandEncoder)
                                demDuration = performance.now() - demStart
                        }
                }
                if (shouldRunRigid) {
                        const rigidStart = performance.now()
                        rigidSimulator.step(commandEncoder)
                        rigidDuration = performance.now() - rigidStart
                }
                const totalParticles = fluidSimulator.numParticles + demParticleCount + rigidParticleCount

                if (shouldRunFluid) {
                        const fluidStart = performance.now()
                        fluidSimulator.step(commandEncoder)
                        fluidDuration = performance.now() - fluidStart
                }


                device.queue.submit([commandEncoder.finish()])

                if (advancePhysics) {
                        const totalDuration = performance.now() - frameStart
                        const clothDuration = lastClothTimingFrame === currentFrameIndex ? lastClothTimingMs : 0
                        const couplingEnabledForFrame = shouldEnableCoupling()
                        const couplingDuration = couplingEnabledForFrame
                                ? Math.max(totalDuration - (demDuration + rigidDuration + fluidDuration), 0)
                                : 0
                        recordSolverTiming({
                                fluidMs: fluidDuration,
                                demMs: demDuration,
                                rigidMs: rigidDuration,
                                clothMs: clothDuration,
                                couplingMs: couplingDuration,
                                totalMs: totalDuration + clothDuration,
                        })
                        lastRigidFrameApplied = currentFrameIndex
                }

                if (frameForCache !== null) {
                        void syncNavigatorParticles(frameForCache, navigatorParticlesEnabled)
                }
        }

        const seekToFrame = (targetFrame: number, instant = false) => {
                const clamped = Math.max(0, Math.min(targetFrame, maxTimelineFrames))
                const movingBackward = clamped < currentFrameIndex

                if (!navigatorParticlesEnabled) {
                        currentFrameIndex = clamped
                        renderPending = false
                        isPlaying = false
                        queuedSteps = 0
                        updatePlayButtonLabel()

                        sceneEditorHandle?.setTimelineFrame(currentFrameIndex)
                        updateTimelineUI()
                        return
                }

                rebuildSceneIfNeeded(movingBackward)

                if (instant) {
                        isPlaying = false
                        queuedSteps = 0
                        renderPending = false
                        updatePlayButtonLabel()
                        const stepsNeeded = clamped - currentFrameIndex

                        if (stepsNeeded > 0) {
                                for (let i = 0; i < stepsNeeded; i++) {
                                        renderSimulation(true, currentFrameIndex + 1)
                                        currentFrameIndex += 1
                                        if (currentFrameIndex >= maxTimelineFrames) {
                                                currentFrameIndex = maxTimelineFrames
                                                break
                                        }
                                }
                        } else {
                                currentFrameIndex = clamped
                                renderSimulation(false, currentFrameIndex)
                        }

                        currentFrameIndex = clamped

                        if (navigatorParticlesEnabled) {
                                void syncNavigatorParticles(currentFrameIndex, true)
                        }
                        sceneEditorHandle?.setTimelineFrame(currentFrameIndex)
                        updateTimelineUI()
                        return
                }

                if (movingBackward || clamped === currentFrameIndex) {
                        currentFrameIndex = clamped
                        queuedSteps = 0
                        isPlaying = false
                        renderPending = true
                        updatePlayButtonLabel()
                        if (navigatorParticlesEnabled) {
                                void syncNavigatorParticles(currentFrameIndex, true)
                        }
                        sceneEditorHandle?.setTimelineFrame(currentFrameIndex)
                        updateTimelineUI()
                        requestFrameIfNeeded()
                        return
                }

                queuedSteps = Math.max(0, clamped - currentFrameIndex)
                renderPending = true
                isPlaying = false
                updatePlayButtonLabel()
                sceneEditorHandle?.setTimelineFrame(clamped)
                updateTimelineUI()
                requestFrameIfNeeded()
        }

        const resetPlaybackToStart = () => {
                if (!navigatorParticlesEnabled) {
                        currentFrameIndex = 0
                        isPlaying = false
                        queuedSteps = 0
                        renderPending = false
                        updatePlayButtonLabel()
                        sceneEditorHandle?.setTimelineFrame(0)
                        updateTimelineUI()
                        return
                }
                clearFrameParticleCache()
                seekToFrame(0, true)
                isPlaying = false
                queuedSteps = 0
                renderPending = true
                updatePlayButtonLabel()
                requestFrameIfNeeded()
        }

        const handleTimelinePointer = (event: MouseEvent) => {
                if (!timelineSlider) {
                        return
                }
                const rect = timelineSlider.getBoundingClientRect()
                const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width))
                const min = Number(timelineSlider.min) || 0
                const max = Number(timelineSlider.max) || maxTimelineFrames
                const target = Math.round(min + ratio * (max - min))
                timelineSlider.value = target.toString()
                seekToFrame(target, true)
        }

        updatePlayButtonLabel()
        updateTimelineUI()
        updateGpuUsageDisplay()
        updateSolverUsageUI()
        updateLiveToggleLabel()
        updateParticleTotalDisplay()
        updatePhasePanels()
        if (exportEndFrameInput) {
                const resolved = Number(exportEndFrameInput.value)
                setTimelineEndFrame(Number.isFinite(resolved) ? resolved : maxTimelineFrames)
        }

        timelinePlayButton?.addEventListener('click', () => {
                const nextPlaying = !isPlaying
                if (nextPlaying) {
                        resetNavigatorVelocityWarning()
                }
                isPlaying = nextPlaying
                renderPending = true
                updatePlayButtonLabel()
                requestFrameIfNeeded()
        })

        timelineStepBack?.addEventListener('click', () => {
                seekToFrame(currentFrameIndex - 1, true)
        })

        timelineStepForward?.addEventListener('click', () => {
                seekToFrame(currentFrameIndex + 1, true)
        })

        timelineSlider?.addEventListener('input', (event) => {
                const value = Number((event.target as HTMLInputElement).value)
                seekToFrame(value, true)
        })

        timelineSlider?.addEventListener('pointerdown', (event) => {
                if (event.button !== 0) return
                handleTimelinePointer(event)
        })

        const commitTimelineFrameInput = () => {
                const next = readFrameInputValue(timelineCurrentFrameInput, currentFrameIndex)
                seekToFrame(next, true)
        }

        timelineCurrentFrameInput?.addEventListener('change', commitTimelineFrameInput)
        timelineCurrentFrameInput?.addEventListener('keydown', (event) => {
                if (event.key === 'Enter') {
                        commitTimelineFrameInput()
                }
        })


        liveParticlesToggle?.addEventListener('change', (event) => {
                const target = event.target as HTMLInputElement
                if (target.checked) {
                }
                setNavigatorParticlesEnabled(target.checked)
                if (target.checked) {
                        resetPlaybackToStart()
                }
        })

        resolutionInput?.addEventListener('input', (event) => {
                const rawValue = (event.target as HTMLInputElement).value
                if (rawValue.trim() === '') return

                const next = Number(rawValue)
                if (Number.isFinite(next)) {
                        applySceneResolution(next)
                }
        })

        exportEndFrameInput?.addEventListener('input', (event) => {
                const next = Number((event.target as HTMLInputElement).value)
                const resolved = Number.isFinite(next) ? next : maxTimelineFrames
                setTimelineEndFrame(resolved)
        })

        sliderElement?.addEventListener('input', () => {
                resetPlaybackToStart()
                renderPending = true
                requestFrameIfNeeded()
        })

        gpuUsageInput?.addEventListener('input', () => {
                gpuUsagePercent = resolveGpuUsagePercent()
                minStepIntervalMs = BASE_FRAME_MS * (100 / gpuUsagePercent)
                lastFrameBudgetMs = minStepIntervalMs
                updateGpuUsageDisplay()
                requestFrameIfNeeded()
        })

        particleCheckbox?.addEventListener('change', () => {
                renderPending = true
                requestFrameIfNeeded()
        })

        const errorLog = document.getElementById('error-reason') as HTMLSpanElement | null;

        if (errorLog) {
                errorLog.textContent = "";
                device.lost.then(info => {
                        const reason = info.reason ? `reason: ${info.reason}` : 'unknown reason';
                        errorLog.textContent = reason;
                });
        } else {
                device.lost.then(info => {
                        const reason = info.reason ? `reason: ${info.reason}` : 'unknown reason';
                        console.error('WebGPU device lost:', reason);
                });
        }


        fluidSimulator.initialize(currentFluidParticleCount, toSimulationVec3(initBoxSize as Vec3))

        updateEditorDomain()

        type VTKExportOptions = {
                includeVelocity: boolean
                includePressureForce: boolean
                includeViscousForce: boolean
        }

        type VTKExportResult = {
                vtkFiles: { fname: string; vtk: Uint8Array }[]
                floats: Float32Array
                floatStride: number
        }

        async function exportCurrentFrameToVTK(
                frameIndex: number,
                totalParticles: number,
                fluidParticleCount: number,
                demCount: number,
                options: VTKExportOptions,
        ): Promise<VTKExportResult> {
                if (exportInProgress && !exportCancelRequested) {
                }
                if (!totalParticles) throw new Error('There are no particles to export yet.');

                const bytes = POSVEL_STRIDE_BYTES * totalParticles;
                const forceBytes = FORCE_COMPONENT_STRIDE_BYTES * totalParticles;
                const enc2 = device.createCommandEncoder();
                enc2.copyBufferToBuffer(particlesRenderBuffer, 0, posvelReadback, 0, bytes);
                if (options.includePressureForce || options.includeViscousForce) {
                        enc2.copyBufferToBuffer(fluidSimulator.forceComponentsBuffer, 0, forceComponentReadback, 0, forceBytes);
                }
                device.queue.submit([enc2.finish()]);
                await device.queue.onSubmittedWorkDone();

                await posvelReadback.mapAsync(GPUMapMode.READ, 0, bytes);
                const mapped = posvelReadback.getMappedRange(0, bytes);
                const floats = new Float32Array(mapped.slice(0));
                posvelReadback.unmap();

                let forceFloats: Float32Array | null = null
                if (options.includePressureForce || options.includeViscousForce) {
                        await forceComponentReadback.mapAsync(GPUMapMode.READ, 0, forceBytes)
                        const forceMapped = forceComponentReadback.getMappedRange(0, forceBytes)
                        forceFloats = new Float32Array(forceMapped.slice(0))
                        forceComponentReadback.unmap()
                }

                const floatStride = POSVEL_STRIDE_BYTES / 4;
                const textEncoder = new TextEncoder();

                const makeVTKForRange = (startIndex: number, count: number, label: string, phaseValue: number) => {
                        const headerLines = [
                                '# vtk DataFile Version 3.0',
                                `WebGPU Ocean Particles - ${label}`,
                                'BINARY',
                                'DATASET POLYDATA',
                                `POINTS ${count} float`,
                        ];

                        const parts: Uint8Array[] = [];
                        parts.push(textEncoder.encode(headerLines.join('\n') + '\n'));

                        const pointsBuffer = new ArrayBuffer(count * 3 * 4);
                        const pointsView = new DataView(pointsBuffer);
                        for (let i = 0; i < count; i++) {
                                const base = (startIndex + i) * floatStride;
                                const offset = i * 12;
                                pointsView.setFloat32(offset, floats[base + 0], false);
                                pointsView.setFloat32(offset + 4, floats[base + 1], false);
                                pointsView.setFloat32(offset + 8, floats[base + 2], false);
                        }
                        parts.push(new Uint8Array(pointsBuffer));

                        parts.push(textEncoder.encode(`\nVERTICES ${count} ${count * 2}\n`));

                        const connectivityBuffer = new ArrayBuffer(count * 2 * 4);
                        const connectivityView = new DataView(connectivityBuffer);
                        for (let i = 0; i < count; i++) {
                                const offset = i * 8;
                                connectivityView.setInt32(offset, 1, false);
                                connectivityView.setInt32(offset + 4, i, false);
                        }
                        parts.push(new Uint8Array(connectivityBuffer));

                        parts.push(textEncoder.encode(`\nPOINT_DATA ${count}\nSCALARS phase unsigned_char 1\nLOOKUP_TABLE default\n`));

                        const scalars = new Uint8Array(count);
                        scalars.fill(phaseValue);
                        parts.push(scalars);
                        parts.push(textEncoder.encode('\n'));

                        const appendVectors = (
                                label: string,
                                accessor: (globalIndex: number) => [number, number, number],
                        ) => {
                                parts.push(textEncoder.encode(`\nVECTORS ${label} float\n`))
                                const vectorBuffer = new ArrayBuffer(count * 3 * 4)
                                const vectorView = new DataView(vectorBuffer)
                                for (let i = 0; i < count; i++) {
                                        const [vx, vy, vz] = accessor(startIndex + i)
                                        const offset = i * 12
                                        vectorView.setFloat32(offset, vx, false)
                                        vectorView.setFloat32(offset + 4, vy, false)
                                        vectorView.setFloat32(offset + 8, vz, false)
                                }
                                parts.push(new Uint8Array(vectorBuffer))
                        }

                        if (options.includeVelocity) {
                                appendVectors('velocity', (globalIndex) => {
                                        const base = globalIndex * floatStride
                                        return [floats[base + 3], floats[base + 4], floats[base + 5]]
                                })
                        }

                        const forceStride = FORCE_COMPONENT_STRIDE_FLOATS
                        if (options.includePressureForce && forceFloats) {
                                appendVectors('pressure_force', (globalIndex) => {
                                        const base = globalIndex * forceStride
                                        return [
                                                forceFloats?.[base + 0] ?? 0,
                                                forceFloats?.[base + 1] ?? 0,
                                                forceFloats?.[base + 2] ?? 0,
                                        ]
                                })
                        }

                        if (options.includeViscousForce && forceFloats) {
                                appendVectors('viscous_force', (globalIndex) => {
                                        const base = globalIndex * forceStride
                                        return [
                                                forceFloats?.[base + 4] ?? 0,
                                                forceFloats?.[base + 5] ?? 0,
                                                forceFloats?.[base + 6] ?? 0,
                                        ]
                                })
                        }

                        let totalLength = 0;
                        for (const part of parts) totalLength += part.byteLength;

                        const combined = new Uint8Array(totalLength);
                        let offset = 0;
                        for (const part of parts) {
                                combined.set(part, offset);
                                offset += part.byteLength;
                        }

                        return combined;
                };

                const baseName = `dori-unified-fluid-frame_${String(frameIndex).padStart(4, '0')}`;
                const vtkFiles: { fname: string; vtk: Uint8Array }[] = [];

                if (fluidParticleCount > 0) {
                        vtkFiles.push({
                                fname: `${baseName}_fluid.vtk`,
                                vtk: makeVTKForRange(0, fluidParticleCount, 'Fluid Particles', 0),
                        });
                }

                if (demCount > 0) {
                        vtkFiles.push({
                                fname: `${baseName}_dem.vtk`,
                                vtk: makeVTKForRange(fluidParticleCount, demCount, 'DEM Particles', 2),
                        })
                }

                const rigidParticleCount = totalParticles - fluidParticleCount - demCount;
                if (rigidParticleCount > 0) {
                        vtkFiles.push({
                                fname: `${baseName}_rigid.vtk`,
                                vtk: makeVTKForRange(fluidParticleCount + demCount, rigidParticleCount, 'Rigid Particles', 1),
                        });
                }

                return { vtkFiles, floats, floatStride };
        }

        function stepOnce(commandEncoder: GPUCommandEncoder) {
                demSimulator.step(commandEncoder)
                rigidSimulator.step(commandEncoder)
                fluidSimulator.step(commandEncoder)

        }

        async function verifyDirectoryPermission(handle: FileSystemDirectoryHandle, mode: 'read' | 'readwrite' = 'readwrite') {
                const permission = await (handle as any).queryPermission({ mode })
                if (permission === 'granted') return true
                if (permission === 'prompt') {
                        const result = await (handle as any).requestPermission({ mode })
                        return result === 'granted'
                }
                return false
        }

        async function ensureOutputDirectoryAccess() {
                if (!outputDirectoryHandle) {
                        alert('Please choose an output folder before exporting.');
                        return null
                }

                const canWrite = await verifyDirectoryPermission(outputDirectoryHandle)
                if (!canWrite) {
                        alert('Permission to write to the selected folder was denied.');
                        return null
                }

                return outputDirectoryHandle
        }

        async function ensureMeshDirectoryAccess(directoryHandle: FileSystemDirectoryHandle) {
                try {
                        return await directoryHandle.getDirectoryHandle('Mesh', { create: true })
                } catch (error) {
                        console.error('Unable to create Mesh output directory', error)
                        alert('Unable to create the Mesh folder in the selected output path.')
                        return null
                }
        }

        const buildPositionsFromFloats = (
                floats: Float32Array,
                floatStride: number,
                startIndex: number,
                count: number,
        ): Float32Array => {
                const positions = new Float32Array(count * 3)
                for (let i = 0; i < count; i++) {
                        const base = (startIndex + i) * floatStride
                        const offset = i * 3
                        positions[offset] = floats[base]
                        positions[offset + 1] = floats[base + 1]
                        positions[offset + 2] = floats[base + 2]
                }
                return positions
        }

        const exportMeshesForFrame = async (
                meshDirectory: FileSystemDirectoryHandle,
                frameNumber: number,
                floats: Float32Array,
                floatStride: number,
                fluidCount: number,
                demCount: number,
        ) => {
                if (!sceneEditorHandle) return
                const fluidPositions = fluidCount > 0
                        ? buildPositionsFromFloats(floats, floatStride, 0, fluidCount)
                        : null
                const demPositions = demCount > 0
                        ? buildPositionsFromFloats(floats, floatStride, fluidCount, demCount)
                        : null
                await sceneEditorHandle.exportNavigatorMeshes(meshDirectory, {
                        frameNumber,
                        fluidPositions,
                        fluidRadius: navigatorFluidRadius,
                        demPositions,
                        demRadius: navigatorParticleSpacing > 0
                                ? navigatorParticleSpacing * 0.5
                                : navigatorFluidRadius,
                })
        }

        async function writeJSONFile(directoryHandle: FileSystemDirectoryHandle, fileName: string, data: unknown) {
                const fileHandle = await directoryHandle.getFileHandle(fileName, { create: true })
                const writable = await fileHandle.createWritable()
                await writable.write(JSON.stringify(data, null, 2))
                await writable.close()
        }

        async function readJSONFileFromDirectory<T = unknown>(directoryHandle: FileSystemDirectoryHandle, fileName: string): Promise<T | null> {
                try {
                        const fileHandle = await directoryHandle.getFileHandle(fileName)
                        const file = await fileHandle.getFile()
                        const text = await file.text()
                        return JSON.parse(text) as T
                } catch (err) {
                        console.warn(`Unable to read ${fileName} from directory`, err)
                        return null
                }
        }

        async function writeVTKToOutput(fname: string, vtk: Uint8Array, directoryHandle: FileSystemDirectoryHandle) {
                const fileHandle = await directoryHandle.getFileHandle(fname, { create: true })
                const writable = await fileHandle.createWritable()
                await writable.write(vtk)
                await writable.close()
        }

        async function exportSceneSnapshot(directoryHandle: FileSystemDirectoryHandle) {
                applyFluidProperties()
                const snapshot = buildSceneExportSnapshot()
                await writeJSONFile(directoryHandle, 'scene_file.json', snapshot)

                const objectsSummary = snapshot.objects.map((object) => ({
                        id: object.id,
                        phase: object.phase,
                        primitive: object.primitive,
                        position: object.position,
                        bounds: object.bounds,
                        radius: object.radius ?? null,
                        dimensions: object.dimensions,
                        rigidMotion: object.rigidMotion ?? null,
                }))

                await writeJSONFile(directoryHandle, 'objects.json', { objects: objectsSummary })
        }

        function buildSnapshotFromObjectData(objectData: any): SceneShapeSnapshot | null {
                if (!objectData) {
                        return null;
                }

                const allowedPrimitives: SceneShapeSnapshot['primitive'][] = [
                        'box',
                        'sphere',
                        'mesh',
                        'cylinder',
                        'icosphere',
                        'cone',
                        'star',
                        'stairs',
                ];

                const primitive: SceneShapeSnapshot['primitive'] =
                        allowedPrimitives.includes(objectData.primitive)
                                ? objectData.primitive
                                : 'box';

                const phase: SceneShapeSnapshot['phase'] =
                        objectData.phase === 'rigid' ||
                                objectData.phase === 'domain' ||
                                objectData.phase === 'dem' ||
                                objectData.phase === 'cloth'
                                ? objectData.phase
                                : 'fluid';

                const position = toVec3(objectData.position);
                const rigidMotion = objectData.rigidMotion === 'fixed' ? 'fixed' : 'dynamic';
                const rotation = toVec3(objectData.rotation, [0, 0, 0]);
                const visible = typeof objectData.visible === 'boolean' ? objectData.visible : true;
                const name = typeof objectData.name === 'string' ? objectData.name : undefined;

                const dimensions = toVec3(objectData.dimensions, [
                        Math.max(0.01, (objectData.bounds?.max?.[0] ?? 1) - (objectData.bounds?.min?.[0] ?? 0)),
                        Math.max(0.01, (objectData.bounds?.max?.[1] ?? 1) - (objectData.bounds?.min?.[1] ?? 0)),
                        Math.max(0.01, (objectData.bounds?.max?.[2] ?? 1) - (objectData.bounds?.min?.[2] ?? 0)),
                ]);

                const half: Vec3 = [dimensions[0] * 0.5, dimensions[1] * 0.5, dimensions[2] * 0.5];

                const bounds = objectData.bounds && objectData.bounds.min && objectData.bounds.max
                        ? { min: toVec3(objectData.bounds.min), max: toVec3(objectData.bounds.max) }
                        : {
                                min: [position[0] - half[0], position[1] - half[1], position[2] - half[2]] as Vec3,
                                max: [position[0] + half[0], position[1] + half[1], position[2] + half[2]] as Vec3,
                        };

                const radius = typeof objectData.radius === 'number' ? objectData.radius : undefined;
                const rigidDensity = typeof objectData.rigidDensity === 'number' ? objectData.rigidDensity : undefined;
                const id = Number.isFinite(objectData.id) ? Number(objectData.id) : undefined;
                const initialVelocity = toVec3(objectData.initialVelocity, [0, 0, 0]);
                const keyframes = objectData.keyframes && typeof objectData.keyframes === 'object'
                        ? {
                                position: Array.isArray(objectData.keyframes.position)
                                        ? objectData.keyframes.position
                                                .map((entry: any) => ({
                                                        frame: Number(entry.frame),
                                                        value: toVec3(entry.value, [0, 0, 0]),
                                                }))
                                                .filter((entry: { frame: number }) => Number.isFinite(entry.frame))
                                        : undefined,
                                rotation: Array.isArray(objectData.keyframes.rotation)
                                        ? objectData.keyframes.rotation
                                                .map((entry: any) => ({
                                                        frame: Number(entry.frame),
                                                        value: toVec3(entry.value, [0, 0, 0]),
                                                }))
                                                .filter((entry: { frame: number }) => Number.isFinite(entry.frame))
                                        : undefined,
                        }
                        : undefined;

                return {
                        id,
                        primitive,
                        phase,
                        ...(name ? { name } : {}),
                        ...(phase === 'rigid' ? { rigidMotion } : {}),
                        ...(Number.isFinite(rigidDensity) ? { rigidDensity } : {}),
                        ...(initialVelocity ? { initialVelocity } : {}),
                        position,
                        rotation,
                        bounds,
                        visible,
                        ...(keyframes ? { keyframes } : {}),
                        ...(objectData.cloth ? { cloth: objectData.cloth as SceneShapeSnapshot['cloth'] } : {}),
                        ...(radius !== undefined ? { radius } : {}),
                };
        }

        const applyInitialConditionDomainSettings = (domain: Record<string, unknown> | undefined) => {
                if (!domain) return
                const getNumber = (value: unknown) => Number(value)

                if (densityInput) {
                        const density = getNumber(domain.fluid_density ?? domain.fluid_density_reference)
                        if (Number.isFinite(density)) {
                                densityInput.value = density.toString()
                        }
                }
                if (timeStepInput) {
                        const stepSeconds = getNumber(domain.timeStepSize)
                        if (Number.isFinite(stepSeconds)) {
                                syncTimeStepInput(stepSeconds)
                        }
                }
                if (viscosityInput) {
                        const viscosity = getNumber(domain.viscosity)
                        if (Number.isFinite(viscosity)) {
                                viscosityInput.value = viscosity.toString()
                        }
                }
                if (stiffnessInput) {
                        const stiffness = getNumber(domain.stiffness)
                        if (Number.isFinite(stiffness)) {
                                stiffnessInput.value = stiffness.toString()
                        }
                }
                if (surfaceTensionInput) {
                        const surfaceTension = getNumber(domain.surface_tension)
                        if (Number.isFinite(surfaceTension)) {
                                surfaceTensionInput.value = surfaceTension.toString()
                        }
                }
                if (eosExponentInput) {
                        const exponent = getNumber(domain.exponent)
                        if (Number.isFinite(exponent)) {
                                eosExponentInput.value = exponent.toString()
                        }
                }
                if (exportFpsInput) {
                        const fps = getNumber(domain.fps)
                        if (Number.isFinite(fps) && fps > 0) {
                                exportFpsInput.value = Math.max(1, Math.floor(fps)).toString()
                        }
                }
                if (exportStartFrameInput) {
                        const startFrame = getNumber(domain.start_frame)
                        if (Number.isFinite(startFrame)) {
                                exportStartFrameInput.value = Math.max(0, Math.floor(startFrame)).toString()
                        }
                }
                if (exportEndFrameInput) {
                        const endFrame = getNumber(domain.end_frame)
                        if (Number.isFinite(endFrame)) {
                                const clamped = Math.max(0, Math.floor(endFrame))
                                exportEndFrameInput.value = clamped.toString()
                                setTimelineEndFrame(clamped)
                        }
                }
                if (demStiffnessInput) {
                        const demStiffness = getNumber(domain.dem_stiffness)
                        if (Number.isFinite(demStiffness)) {
                                demStiffnessInput.value = demStiffness.toString()
                        }
                }
                if (demDampingInput) {
                        const demDamping = getNumber(domain.dem_damping_coefficient)
                        if (Number.isFinite(demDamping)) {
                                demDampingInput.value = demDamping.toString()
                        }
                }
                if (demFrictionInput) {
                        const demFriction = getNumber(domain.dem_friction_coefficient)
                        if (Number.isFinite(demFriction)) {
                                demFrictionInput.value = demFriction.toString()
                        }
                }
                if (demDensityInput) {
                        const demDensity = getNumber(domain.grain_density)
                        if (Number.isFinite(demDensity)) {
                                demDensityInput.value = demDensity.toString()
                        }
                }
                if (rigidFrictionInput) {
                        const rigidFriction = getNumber(domain.rigid_friction_coefficient)
                        if (Number.isFinite(rigidFriction)) {
                                rigidFrictionInput.value = Math.min(Math.max(rigidFriction, 0), 1).toString()
                        }
                }
                const resolution = getNumber(domain.resolution)
                if (Number.isFinite(resolution)) {
                        applySceneResolution(resolution, false)
                }

                applyFluidProperties()
                applyDemProperties()
                applyRigidProperties()
        }


        async function importSceneFromDirectory(directoryHandle: FileSystemDirectoryHandle) {
                const doriflowJson = await readJSONFileFromDirectory<any>(directoryHandle, 'initial_condition.json')
                if (doriflowJson && doriflowJson["Domain"]) {
                        if (sceneEditorHandle) {
                                await sceneEditorHandle.importScene(directoryHandle, doriflowJson);
                        }

                        const domain = doriflowJson["Domain"];
                        applyInitialConditionDomainSettings(domain);
                        setOutputPath(directoryHandle.name);
                        return;
                }
                type SceneFile = SceneFileExport
                type ObjectsFile = { objects?: Array<Record<string, unknown>> }

                const [sceneFile, objectsFile] = await Promise.all([
                        readJSONFileFromDirectory<SceneFile>(directoryHandle, 'scene_file.json'),
                        readJSONFileFromDirectory<ObjectsFile>(directoryHandle, 'objects.json'),
                ])

                if (!sceneFile) {
                        alert('Neither initial_condition.json nor scene_file.json was found.')
                        return
                }

                const sourceObjects = Array.isArray(sceneFile.objects)
                        ? sceneFile.objects
                        : Array.isArray(objectsFile?.objects)
                                ? objectsFile?.objects ?? []
                                : []

                if (!sourceObjects.length) {
                        alert('No objects were found in the selected folder.')
                        return
                }

                const importedShapes = sourceObjects
                        .map((objectData) => buildSnapshotFromObjectData(objectData))
                        .filter((shape): shape is SceneShapeSnapshot => Boolean(shape))

                const domainSize = sceneFile.domain?.size
                const domainCenter = sceneFile.domain?.center ?? [0, 0, 0]
                const hasDomainShape = importedShapes.some((shape) => shape.phase === 'domain')
                const maxId = importedShapes.reduce((max, shape) => Math.max(max, shape.id ?? 0), 0)
                if (Array.isArray(domainSize) && domainSize.length >= 3 && !hasDomainShape) {
                        const center = toVec3(domainCenter)
                        const half: Vec3 = [domainSize[0] * 0.5, domainSize[1] * 0.5, domainSize[2] * 0.5]
                        importedShapes.unshift({
                                id: maxId + 1,
                                primitive: 'box',
                                phase: 'domain',
                                position: center,
                                bounds: {
                                        min: [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
                                        max: [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
                                },
                        })
                }

                sceneShapes = importedShapes
                sceneDirty = true
                inletLastEmissionFrame.clear()
                inletRecentSeeds.clear()
                inletEmissionHistory.clear()
                inletEmissionBudget.clear()
                sceneEditorHandle?.replaceScene(sceneShapes)
                updatePhasePanels()

                const simulation = sceneFile.simulation
                if (simulation) {
                        if (densityInput) {
                                densityInput.value = (Number(simulation.density) || DEFAULT_REST_DENSITY).toString()
                        }
                        if (timeStepInput) {
                                const importedTimeStep = Number(simulation.stepSeconds) || fluidSimulator.stepSeconds
                                syncTimeStepInput(importedTimeStep)
                        }
                        if (adaptiveTimeStepCheckbox) {
                                const importedAdaptive = simulation.adaptiveTimeStep
                                adaptiveTimeStepCheckbox.checked = typeof importedAdaptive === 'boolean'
                                        ? importedAdaptive
                                        : DEFAULT_ADAPTIVE_TIME_STEP
                        }
                        if (gravityInputs.length === 3) {
                                const gravityFromFile = simulation.gravity
                                if (Array.isArray(gravityFromFile) && gravityFromFile.length >= 3) {
                                        applySimulationGravity([
                                                Number(gravityFromFile[0]) || DEFAULT_GRAVITY[0],
                                                Number(gravityFromFile[1]) || DEFAULT_GRAVITY[1],
                                                Number(gravityFromFile[2]) || DEFAULT_GRAVITY[2],
                                        ])
                                }
                        }
                        if (viscosityInput) {
                                viscosityInput.value = (Number(simulation.viscosity) || DEFAULT_VISCOSITY).toString()
                        }
                        if (stiffnessInput) {
                                stiffnessInput.value = (Number(simulation.stiffness) || DEFAULT_STIFFNESS).toString()
                        }
                        if (surfaceTensionInput) {
                                surfaceTensionInput.value = (Number(simulation.surfaceTension) || DEFAULT_SURFACE_TENSION).toString()
                        }
                        if (eosExponentInput) {
                                eosExponentInput.value = (Number(simulation.eosExponent) || DEFAULT_EOS_EXPONENT).toString()
                        }
                        if (fluidKernelSelect) {
                                fluidKernelSelect.value = resolveKernelName(simulation.kernel)
                        }
                        const couplingPressureValue = simulation.coupling?.pressureCoupling
                                ?? simulation.pressureCoupling
                                ?? simulation.dem?.pressureCoupling
                        const couplingViscosityValue = simulation.coupling?.viscosityCoupling
                                ?? simulation.viscosityCoupling
                                ?? simulation.dem?.viscosityCoupling
                        const couplingDemRigidStiffnessValue = simulation.coupling?.demRigidStiffness
                        const couplingDemRigidDampingValue = simulation.coupling?.demRigidDamping
                        const couplingDemRigidFrictionValue = simulation.coupling?.demRigidFriction
                        if (couplingPressureInput) {
                                couplingPressureInput.value = (Number(couplingPressureValue) || DEFAULT_PRESSURE_COUPLING).toString()
                        }
                        if (couplingViscosityInput) {
                                couplingViscosityInput.value = (Number(couplingViscosityValue) || DEFAULT_VISCOSITY_COUPLING).toString()
                        }
                        if (couplingPressureFluidRigidInput) {
                                couplingPressureFluidRigidInput.value = (Number(couplingPressureValue) || DEFAULT_PRESSURE_COUPLING).toString()
                        }
                        if (couplingViscosityFluidRigidInput) {
                                couplingViscosityFluidRigidInput.value = (Number(couplingViscosityValue) || DEFAULT_VISCOSITY_COUPLING).toString()
                        }
                        if (couplingDemRigidStiffnessInput) {
                                couplingDemRigidStiffnessInput.value = (Number(couplingDemRigidStiffnessValue) || DEFAULT_DEM_RIGID_STIFFNESS).toString()
                        }
                        if (couplingDemRigidDampingInput) {
                                couplingDemRigidDampingInput.value = (Number(couplingDemRigidDampingValue) || DEFAULT_DEM_RIGID_DAMPING).toString()
                        }
                        if (couplingDemRigidFrictionInput) {
                                couplingDemRigidFrictionInput.value = (Number(couplingDemRigidFrictionValue) || DEFAULT_DEM_RIGID_FRICTION).toString()
                        }
                        if (rigidDensityInput) {
                                const densityFromFile = Number(simulation.rigidDensity)
                                rigidDensityInput.value = (Number.isFinite(densityFromFile)
                                        ? Math.max(densityFromFile, 0)
                                        : DEFAULT_REST_DENSITY).toString()
                        }
                        if (rigidFrictionInput) {
                                const frictionFromFile = Number(simulation.rigidFriction)
                                rigidFrictionInput.value = (Number.isFinite(frictionFromFile)
                                        ? Math.min(Math.max(frictionFromFile, 0), 1)
                                        : DEFAULT_RIGID_FRICTION).toString()
                        }
                        resolveRigidDensity()
                        if (simulation.dem) {
                                if (demStiffnessInput) {
                                        demStiffnessInput.value = (Number(simulation.dem.stiffness) || DEFAULT_DEM_NORMAL_STIFFNESS).toString()
                                }
                                if (demDampingInput) {
                                        demDampingInput.value = (Number(simulation.dem.damping) || DEFAULT_DEM_DAMPING).toString()
                                }
                                if (demFrictionInput) {
                                        demFrictionInput.value = (Number(simulation.dem.friction) || DEFAULT_DEM_FRICTION).toString()
                                }
                                if (demDensityInput) {
                                        demDensityInput.value = (Number(simulation.dem.density) || DEFAULT_DEM_PARTICLE_DENSITY).toString()
                                }
                        }
                        if (exportFpsInput) {
                                const fps = Number(simulation.fps)
                                if (Number.isFinite(fps) && fps > 0) {
                                        exportFpsInput.value = Math.max(1, Math.floor(fps)).toString()
                                }
                        }
                        applyFluidProperties()
                        applyDemProperties()
                        applyRigidProperties()
                        applyCouplingSettings()
                }

                const resolutionFromFile = Number(sceneFile.metadata?.sceneResolution)
                if (Number.isFinite(resolutionFromFile)) {
                        applySceneResolution(resolutionFromFile, false)
                } else {
                        rebuildSceneIfNeeded(true)
                        requestFrameIfNeeded()
                }

                setOutputPath(directoryHandle.name)
        }

        const resolveVTKExportOptions = (): VTKExportOptions => ({
                includeVelocity: exportVelocityCheckbox ? exportVelocityCheckbox.checked : true,
                includePressureForce: exportPressureForceCheckbox ? exportPressureForceCheckbox.checked : true,
                includeViscousForce: exportViscousForceCheckbox ? exportViscousForceCheckbox.checked : true,
        })

        const expandPanel = (panel: HTMLElement | null) => {
                if (!panel) return
                panel.classList.remove('collapsed')
                const toggle = panel.querySelector<HTMLElement>('.collapsible-toggle')
                const content = panel.querySelector<HTMLElement>('.collapsible-content')
                toggle?.setAttribute('aria-expanded', 'true')
                content?.setAttribute('aria-hidden', 'false')
        }

        const resetExportStatus = (hide = true) => {
                exportStatusPercent = 0
                exportStatusMessage = 'Ready to compute'
                if (computeStatusText) {
                        computeStatusText.textContent = exportStatusMessage
                }
                if (computeStatusPercent) {
                        computeStatusPercent.textContent = '0%'
                }
                if (computeProgressBar) {
                        computeProgressBar.style.width = '0%'
                }
                if (computeStatus && hide) {
                        computeStatus.style.display = 'none'
                }
        }

        const setExportStatus = (message: string, percent: number, forceShow = false) => {
                exportStatusMessage = message
                exportStatusPercent = Math.max(0, Math.min(100, Math.round(percent)))
                if (computeStatusText) {
                        computeStatusText.textContent = exportStatusMessage
                }
                if (computeStatusPercent) {
                        computeStatusPercent.textContent = `${exportStatusPercent}%`
                }
                if (computeProgressBar) {
                        computeProgressBar.style.width = `${exportStatusPercent}%`
                }
                if (forceShow) {
                        expandPanel(computationPanel)
                }
                if (computeStatus && (forceShow || exportInProgress)) {
                        computeStatus.style.display = 'flex'
                }
                if (exportStatusHideHandle !== null) {
                        window.clearTimeout(exportStatusHideHandle)
                        exportStatusHideHandle = null
                }
        }

        const hideExportStatusSoon = () => {
                if (exportStatusHideHandle !== null) {
                        window.clearTimeout(exportStatusHideHandle)
                }
                exportStatusHideHandle = window.setTimeout(() => {
                        resetExportStatus()
                }, 1400)
        }

        resetExportStatus()

        const updateExportControlButtons = () => {
                if (pauseExportButton) {
                        pauseExportButton.disabled = !exportInProgress
                        pauseExportButton.textContent = exportPaused ? 'Resume Export' : 'Pause Export'
                }
                if (cancelExportButton) {
                        cancelExportButton.disabled = !exportInProgress
                }
                if (computeControls) {
                        computeControls.style.display = exportInProgress ? 'flex' : 'none'
                }
                if (exportButton) {
                        exportButton.disabled = exportInProgress
                        exportButton.textContent = exportInProgress ? 'Computing…' : 'Compute'
                }
        }

        const releaseExportPause = () => {
                if (exportPauseResolver) {
                        exportPauseResolver()
                        exportPauseResolver = null
                }
        }

        const waitForExportControl = async (): Promise<void> => {
                if (exportCancelRequested) {
                        throw new Error('EXPORT_CANCELLED')
                }
                if (exportPaused) {
                        await new Promise<void>((resolve) => {
                                exportPauseResolver = resolve
                        })
                        exportPauseResolver = null
                        if (exportCancelRequested) {
                                throw new Error('EXPORT_CANCELLED')
                        }
                }
        }

        const toggleExportPause = () => {
                if (!exportInProgress) return
                exportPaused = !exportPaused
                if (!exportPaused) {
                        setExportStatus('Resuming export…', exportStatusPercent, true)
                        releaseExportPause()
                } else {
                        setExportStatus('Paused — resume to continue', exportStatusPercent, true)
                }
                updateExportControlButtons()
        }

        const cancelExport = () => {
                if (!exportInProgress) return
                exportCancelRequested = true
                exportPaused = false
                setExportStatus('Cancelling…', exportStatusPercent, true)
                releaseExportPause()
                updateExportControlButtons()
        }

        const resetSimulationState = () => {
                if (exportInProgress) {
                        cancelExport()
                }
                resetTimelineState()
                clearFrameParticleCache()
                sceneEditorHandle?.updateParticles(null)
                sceneEditorHandle?.updateRigidBodies(null)
                sceneEditorHandle?.setTimelineFrame(0)
                inletEmissionHistory.clear()
                inletEmissionBudget.clear()
                pendingNavigatorReadback = null
                solverTimingSamples.length = 0
                updateSolverUsageUI()
                renderPending = true
                sceneDirty = true
                setExportStatus('Reset to start', 0, true)
                rebuildSceneIfNeeded(true)
                requestFrameIfNeeded()
        }

        updateExportControlButtons()

        async function exportSequenceToVTK(
                startFrame = 0,
                endFrame = 0,
                stepsPerFrame = 1,
                onProgress?: (completed: number, frameNumber: number, totalFrames: number) => void,
                options: VTKExportOptions = resolveVTKExportOptions(),
        ) {
                if (endFrame < startFrame) {
                        throw new Error('End frame must be greater than or equal to start frame.');
                }

                const totalFrames = endFrame - startFrame + 1;
                exportInProgress = true
                exportCancelRequested = false
                exportPaused = false
                setExportStatus('Preparing export…', 0, true)
                let lastExportStepDurationMs = BASE_FRAME_MS
                const wasPlaying = isPlaying
                const queuedBeforeExport = queuedSteps
                isPlaying = false
                queuedSteps = 0
                updatePlayButtonLabel()
                updateExportControlButtons()

                const directoryHandle = await ensureOutputDirectoryAccess()
                if (!directoryHandle) {
                        exportInProgress = false
                        updateExportControlButtons()
                        return false
                }
                try {
                        rebuildSceneIfNeeded(true, true)


                        const totalParticles = fluidSimulator.numParticles + demParticleCount + rigidParticleCount
                        const fluidParticleCount = fluidSimulator.numParticles
                        if (!totalParticles) {
                                throw new Error('There are no particles to export yet.')
                        }
                        const meshDirectoryHandle = exportMeshCheckbox?.checked
                                ? await ensureMeshDirectoryAccess(directoryHandle)
                                : null

                        const throttleExportStep = async (durationMs: number) => {
                                if (gpuUsagePercent >= 100) {
                                        return
                                }
                                const desiredCycleMs = Math.max(
                                        minStepIntervalMs,
                                        durationMs * (100 / gpuUsagePercent),
                                )
                                const idleMs = Math.max(0, desiredCycleMs - durationMs)
                                if (idleMs > 0) {
                                        await new Promise<void>((resolve) => {
                                                window.setTimeout(resolve, idleMs)
                                        })
                                }
                        }

                        const advanceSimulation = async (framesToAdvance: number) => {
                                for (let f = 0; f < framesToAdvance; f++) {
                                        await waitForExportControl()
                                        for (let s = 0; s < stepsPerFrame; s++) {
                                                await waitForExportControl()
                                                const stepStart = performance.now()
                                                const enc = device.createCommandEncoder();
                                                stepOnce(enc);
                                                device.queue.submit([enc.finish()]);
                                                await device.queue.onSubmittedWorkDone();
                                                const stepDuration = Math.max(performance.now() - stepStart, 0)
                                                lastExportStepDurationMs = stepDuration
                                                await throttleExportStep(lastExportStepDurationMs)
                                        }
                                }
                        }

                        await advanceSimulation(startFrame)

                        let framesExported = 0
                        for (let frameNumber = startFrame; frameNumber <= endFrame; frameNumber++) {
                                await waitForExportControl()
                                const { vtkFiles, floats, floatStride } = await exportCurrentFrameToVTK(
                                        frameNumber,
                                        totalParticles,
                                        fluidParticleCount,
                                        demParticleCount,
                                        options,
                                )
                                for (const { fname, vtk } of vtkFiles) {
                                        await writeVTKToOutput(fname, vtk, directoryHandle)
                                }
                                if (meshDirectoryHandle) {
                                        await exportMeshesForFrame(
                                                meshDirectoryHandle,
                                                frameNumber,
                                                floats,
                                                floatStride,
                                                fluidParticleCount,
                                                demParticleCount,
                                        )
                                }
                                framesExported += 1
                                onProgress?.(framesExported, frameNumber, totalFrames)

                                if (exportCancelRequested) {
                                        break
                                }

                                if (frameNumber < endFrame) {
                                        await advanceSimulation(1)
                                }
                        }

                        return !exportCancelRequested
                } catch (err) {
                        if (err instanceof Error && err.message === 'EXPORT_CANCELLED') {
                                return false
                        }
                        throw err
                } finally {
                        rebuildSceneIfNeeded(true, true)
                        renderPending = true
                        queuedSteps = queuedBeforeExport
                        if (wasPlaying) {
                                isPlaying = true
                                updatePlayButtonLabel()
                        }
                        requestFrameIfNeeded()
                        exportInProgress = false
                        exportPaused = false
                        exportCancelRequested = false
                        releaseExportPause()
                        updateExportControlButtons()
                }
        }

        pauseExportButton?.addEventListener('click', (event) => {
                event.preventDefault()
                toggleExportPause()
        })

        cancelExportButton?.addEventListener('click', (event) => {
                event.preventDefault()
                cancelExport()
        })
        timelineResetCacheButton?.addEventListener('click', (event) => {
                event.preventDefault()
                resetSimulationState()
        })
        if (exportButton) {
                exportButton.addEventListener('click', async (event) => {
                        event.preventDefault();
                        if (exportButton.disabled) return;

                        const original = exportButton.textContent;
                        exportButton.disabled = true;

                        const startFrame = readFrameInputValue(exportStartFrameInput, 0);
                        const endFrame = readFrameInputValue(exportEndFrameInput, Math.max(startFrame, 0));

                        if (endFrame < startFrame) {
                                exportButton.disabled = false;
                                exportButton.textContent = original ?? 'Compute';
                                alert('End frame must be greater than or equal to start frame.');
                                return;
                        }

                        const totalFrames = endFrame - startFrame + 1;
                        const fps = resolveExportFps();
                        const stepSeconds = Math.max(fluidSimulator.stepSeconds, MIN_TIME_STEP);
                        const stepsPerFrame = Math.max(1, Math.floor((1 / fps) / stepSeconds));
                        setExportStatus(`Computing ${totalFrames} frame${totalFrames === 1 ? '' : 's'}…`, 0, true)
                        const vtkOptions = resolveVTKExportOptions()

                        const updateExportProgress = (completed: number, frameNumber: number, frameTotal: number) => {
                                const percent = Math.round((completed / frameTotal) * 100);
                                setExportStatus(`Exporting frame ${frameNumber} of ${frameTotal}`, percent, true)
                        };

                        let exportCompleted = false
                        let exportCancelled = false
                        try {
                                exportCompleted = await exportSequenceToVTK(startFrame, endFrame, stepsPerFrame, updateExportProgress, vtkOptions);
                                exportCancelled = !exportCompleted
                        } catch (err) {
                                console.error('Export sequence failed', err);
                                alert(err instanceof Error ? err.message : 'Export sequence failed');
                        } finally {
                                exportInProgress = false
                                exportButton.disabled = false;
                                exportButton.textContent = original ?? 'Compute';
                                const finalLabel = exportCancelled
                                        ? 'Export cancelled'
                                        : exportCompleted
                                                ? 'Export complete'
                                                : 'Export failed'
                                const finalPercent = exportCancelled ? exportStatusPercent : exportCompleted ? 100 : exportStatusPercent
                                setExportStatus(finalLabel, finalPercent, true)
                                hideExportStatusSoon()
                                updateExportControlButtons()
                        }
                });
        }




        const initDataGenerator = () => {
                const panel = document.getElementById('datagen-panel');
                const closeBtn = document.getElementById('datagen-close');
                const toggleBtn = document.getElementById('datagen-toggle');
                const addVariationBtn = document.getElementById('datagen-add-variation');
                const variationList = document.getElementById('datagen-variation-list');
                const startBtn = document.getElementById('datagen-start') as HTMLButtonElement | null;
                const pauseBtn = document.getElementById('datagen-pause') as HTMLButtonElement | null;
                const cancelBtn = document.getElementById('datagen-cancel') as HTMLButtonElement | null;
                const runsInput = document.getElementById('datagen-runs') as HTMLInputElement | null;
                const stepsInput = document.getElementById('datagen-steps') as HTMLInputElement | null;
                const statusPanel = document.getElementById('datagen-status');
                const statusText = document.getElementById('datagen-status-text');
                const statusCount = document.getElementById('datagen-status-count');
                const progressBar = document.getElementById('datagen-progress-bar');

                const onReset = () => {
                        resetSimulationState();
                        isPlaying = true;
                        updatePlayButtonLabel();
                };

                const onApplyVariation = (target: string, prop: string, val: number) => {
                        try {
                                sceneEditorHandle?.setObjectProperty(target, prop, val);
                        } catch (e) {
                                console.error(`[DataGen] Failed to apply variation ${target}.${prop}:`, e);
                        }
                };

                const onExport = async (run: number, step: number, runLabel: string) => {
                        if (!outputDirectoryHandle) {
                                await ensureOutputDirectoryAccess();
                        }
                        if (!outputDirectoryHandle) {
                                console.error('[DataGen] Failed to get output directory handle');
                                return false;
                        }

                        try {
                                const datasetsHandle = await outputDirectoryHandle.getDirectoryHandle('datasets', { create: true });

                                const runHandle = await datasetsHandle.getDirectoryHandle(runLabel, { create: true });

                                const total = fluidSimulator.numParticles + demParticleCount + rigidParticleCount;
                                const { vtkFiles } = await exportCurrentFrameToVTK(step, total, fluidSimulator.numParticles, demParticleCount, resolveVTKExportOptions());

                                for (const { fname, vtk } of vtkFiles) {
                                        await writeVTKToOutput(fname, vtk, runHandle);
                                }
                                return true;
                        } catch (e) {
                                console.error('[DataGen] Export failed:', e);
                                alert(`Export failed: ${e}`);
                                return false;
                        }
                };

                const onFinished = () => {
                        isPlaying = false;
                        updatePlayButtonLabel();
                        if (statusPanel) statusPanel.classList.add('hidden');
                };




                let isFrameProcessing = false
                async function frame() {
                        rafScheduled = false
                        if (isFrameProcessing) return
                        isFrameProcessing = true

                        try {
                                rebuildSceneIfNeeded()

                                const hasQueuedSteps = queuedSteps > 0
                                const shouldAdvance = (isPlaying || hasQueuedSteps)
                                const now = performance.now()
                                const desiredCycleMs = Math.max(
                                        minStepIntervalMs,
                                        lastPhysicsStepDurationMs * (100 / gpuUsagePercent),
                                )
                                const idleMs = Math.max(0, desiredCycleMs - lastPhysicsStepDurationMs)
                                const nextAllowedStepTime = lastPhysicsStepEndTime + idleMs

                                if (shouldAdvance && now < nextAllowedStepTime) {
                                        requestFrameIfNeeded()
                                        return
                                }

                                if (!shouldAdvance && !renderPending) {
                                        return
                                }


                                if (shouldAdvance) {
                                        const stepStartTime = performance.now()
                                        renderSimulation(true, currentFrameIndex + 1)

                                        const stepEndTime = performance.now()
                                        lastPhysicsStepDurationMs = Math.max(stepEndTime - stepStartTime, 0)
                                        lastPhysicsStepEndTime = stepEndTime
                                        lastFrameBudgetMs = Math.max(
                                                minStepIntervalMs,
                                                lastPhysicsStepDurationMs * (100 / gpuUsagePercent),
                                        )
                                        currentFrameIndex += 1
                                        if (queuedSteps > 0) {
                                                queuedSteps = Math.max(0, queuedSteps - 1)
                                        }
                                        if (currentFrameIndex >= maxTimelineFrames) {
                                                currentFrameIndex = Math.min(currentFrameIndex, maxTimelineFrames)
                                                isPlaying = false
                                                updatePlayButtonLabel()
                                        }
                                } else if (renderPending) {
                                        renderSimulation(false, currentFrameIndex)
                                }

                                renderPending = false
                                updateTimelineUI()

                                if (navigatorParticlesEnabled && !renderPending && !shouldAdvance) {
                                        void syncNavigatorParticles(currentFrameIndex, true)
                                }

                                if (isPlaying || queuedSteps > 0 || renderPending) {
                                        requestFrameIfNeeded()
                                }

                                if (shouldAdvance) {
                                        const outletShapes = sceneShapes.filter(s => s.phase === 'outlet' && s.visible !== false)
                                        const outletData = outletShapes.map(s => {
                                                const snapshot = applyKeyframesToShape(s, currentFrameIndex)
                                                const rot = snapshot.rotation || [0, 0, 0]
                                                const halfSize: [number, number, number] = [
                                                        (snapshot.bounds.max[0] - snapshot.bounds.min[0]) * 0.5,
                                                        (snapshot.bounds.max[1] - snapshot.bounds.min[1]) * 0.5,
                                                        (snapshot.bounds.max[2] - snapshot.bounds.min[2]) * 0.5
                                                ]
                                                return {
                                                        center: snapshot.position,
                                                        radiusSq: (snapshot.radius || 0) ** 2,
                                                        halfSize: halfSize,
                                                        shapeType: snapshot.primitive === 'sphere' ? 1 : 2,
                                                        orientation: eulerToQuaternion(rot[0], rot[1], rot[2])
                                                }
                                        })
                                        fluidSimulator.updateOutletState(outletData)
                                        demSimulator.updateOutletState(outletData)
                                }

                                sceneEditorHandle?.setTimelineFrame(currentFrameIndex)
                        } finally {
                                isFrameProcessing = false
                        }
                }

                window.addEventListener('keydown', (event) => {
                        const isCtrl = event.ctrlKey || event.metaKey
                        if (isCtrl && sceneEditorHandle) {
                                if (event.key === 'z' || event.key === 'Z') {
                                        event.preventDefault()
                                        if (event.shiftKey) {
                                                sceneEditorHandle.redo()
                                        } else {
                                                sceneEditorHandle.undo()
                                        }
                                } else if (event.key === 'y' || event.key === 'Y') {
                                        event.preventDefault()
                                        sceneEditorHandle.redo()
                                }
                        }
                })

                renderPending = true
                requestFrameIfNeeded()
        }

}

main()