<p align="left">
  <img src="./dori-unified-logo.svg" width="400" />
</p>

# Dori Unified

Dori Unified is a GPU-accelerated multiphysics simulation engine built on the WebGPU API, designed to run directly in the browser. It unifies multiple physics domains into a single, portable, zero-install framework.

Try online: https://playground.doriunified.com
## Features

### GPU-based Multiphysics Solver
Dori Unified leverages WebGPU to execute physics solvers entirely on the GPU, enabling high-performance simulations directly in the browser.
*   Real-time or near real-time performance
*   Full utilization of modern GPU parallelism
*   No native installation required

### Unified Physics Coupling
Dori Unified supports tight coupling between multiple physics systems, allowing realistic interaction across domains.
*   Fluid · Rigid · Granular · Cloth phases combined
*   Bidirectional force exchange
*   Stable, scalable multiphysics simulation

### Browser-Native & Zero-Install
Dori Unified runs entirely in the browser, removing platform and installation barriers.
*   Cross-platform compatibility
*   Zero-install execution
*   Easy web-based deployment

### Visualization & Rendering Ready
Designed to integrate seamlessly with modern web rendering pipelines.
*   Real-time particle/mesh visualization
*   WebGPU renderer integration
*   Interactive simulation exploration
*   Instant feedback on variable changes

## Build & Run Instructions

The core physics engine is pre-bundled for ease of use and distribution, while the entire application layer is fully open for modification.

### Prerequisites
*   Node.js (v18+ recommended)

### Installation
Clone the repository:
```bash
git clone https://github.com/your-username/Doriflow_webgpu.git
cd Doriflow_webgpu
```

Install dependencies:
```bash
npm install
```

### Running Locally
To start the development server and run the app:
```bash
npm run serve
# or
npx vite
```

### Building for Production
To build the application:
```bash
npm run build
```
The output will be in the `dist/` directory.

### Modifying the App
**Application Logic**: All editable application code is in `src/app/`. You can modify the UI, scenes, initialization logic (`main.ts`), and more. Changes here will be updated when running `npm run serve`.

## License
This project is licensed under the MIT License. See the LICENSE file for details.
