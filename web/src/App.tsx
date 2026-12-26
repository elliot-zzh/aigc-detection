import { useMemo } from "react";
import { DetectorApp } from "@shared/DetectorApp";
import { createServerAdapter } from "./api";

export function App() {
  const adapter = useMemo(() => createServerAdapter(), []);
  return <DetectorApp adapter={adapter} />;
}
