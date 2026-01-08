export type SimulationUnit = 'm' | 'dm' | 'cm' | 'mm' | 'um';

type UnitOption = {
  key: SimulationUnit;
  label: string;
  scale: number;
};

export const SIMULATION_UNITS: UnitOption[] = [
  { key: 'm', label: 'meters', scale: 1 },
  { key: 'dm', label: 'dm', scale: 0.1 },
  { key: 'cm', label: 'cm', scale: 0.01 },
  { key: 'mm', label: 'mm', scale: 0.001 },
  { key: 'um', label: 'um', scale: 0.000001 },
];

let currentUnitIndex = 0;
let simulationUnitScale = SIMULATION_UNITS[currentUnitIndex].scale;

export const getSimulationUnitScale = () => simulationUnitScale;
export const getSimulationUnitLabel = () => SIMULATION_UNITS[currentUnitIndex].label;
export const getSimulationUnitKey = () => SIMULATION_UNITS[currentUnitIndex].key;

export const setSimulationUnit = (unit: SimulationUnit) => {
  const nextIndex = SIMULATION_UNITS.findIndex((entry) => entry.key === unit);
  if (nextIndex < 0) {
    return SIMULATION_UNITS[currentUnitIndex];
  }
  currentUnitIndex = nextIndex;
  simulationUnitScale = SIMULATION_UNITS[currentUnitIndex].scale;
  return SIMULATION_UNITS[currentUnitIndex];
};

export const cycleSimulationUnit = () => {
  currentUnitIndex = (currentUnitIndex + 1) % SIMULATION_UNITS.length;
  simulationUnitScale = SIMULATION_UNITS[currentUnitIndex].scale;
  return SIMULATION_UNITS[currentUnitIndex];
};
