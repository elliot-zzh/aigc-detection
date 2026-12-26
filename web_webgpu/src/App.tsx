import { useMemo } from "react";
import { DetectorApp } from "@shared/DetectorApp";
import { createWebGPUAdapter } from "./webgpuAdapter";

export function App() {
  const adapter = useMemo(() => createWebGPUAdapter(), []);
  return <DetectorApp adapter={adapter} />;
}
