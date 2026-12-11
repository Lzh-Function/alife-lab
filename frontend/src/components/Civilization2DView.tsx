// High-DPI 2D Illustrated Civilization Atlas renderer for `civilization_world` (`civ_v1` codec,
// with graceful fallback to legacy `field_u8` frames for older checkpoints).
// Also exports the shared `civ_v1` binary decoder and climate/event helpers used by Civilization3DView.
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { Frame } from "../lib/api";
import { useT } from "../i18n";

export interface CivV1Structure {
  id: number;
  kind: "granary" | "workshop" | "library" | string;
  x: number;
  y: number;
  era: number;
  uses: number;
  skills: number;
  food: number;
}

export interface CivV1Ruin {
  id: number;
  kind: string;
  x: number;
  y: number;
  era: number;
  skills: number;
  excavations: number;
  age_frac: number;
}

export interface CivV1Polity {
  id: number;
  members: number;
  cx: number;
  cy: number;
  hex: string;
}

export interface CivV1Fx {
  kind: "trade" | "share" | "sanction" | "build" | "excavate" | "ruin_collapse" | "birth" | string;
  x?: number;
  y?: number;
  x1?: number;
  y1?: number;
  x2?: number;
  y2?: number;
  struct_kind?: string;
  rediscovered?: boolean;
}

export interface CivV1ChronicleEvent {
  event_id: number;
  tick: number;
  era: number;
  kind: string;
  detail?: Record<string, unknown>;
}

export interface CivV1Header {
  codec: "civ_v1";
  width: number;
  height: number;
  world_width: number;
  world_height: number;
  tick: number;
  era: number;
  climate: string;
  population: number;
  road_coverage: number;
  grid_layers: number;
  num_agents: number;
  agent_stride?: number;
  structures: CivV1Structure[];
  ruins: CivV1Ruin[];
  polities: CivV1Polity[];
  fx: CivV1Fx[];
  recent_chronicle: CivV1ChronicleEvent[];
}

export interface DecodedCivFrame {
  header: CivV1Header;
  r: number;
  elevation: Uint8Array;
  food: Uint8Array;
  matA: Uint8Array;
  matB: Uint8Array;
  road: Uint8Array;
  agents: Float32Array;
  agentStride: number;
  numAgents: number;
}

export function decodeCivV1Frame(frame: Frame): DecodedCivFrame | null {
  if (frame.header.codec !== "civ_v1") return null;
  const h = frame.header as unknown as CivV1Header;
  const r = Math.max(2, Math.floor(h.width || 40));
  const layers = Math.max(5, Math.floor(h.grid_layers || 5));
  const plane = r * r;
  const gridBytes = layers * plane;
  if (frame.bits.byteLength < gridBytes) return null;

  const elevation = frame.bits.subarray(0, plane);
  const food = frame.bits.subarray(plane, 2 * plane);
  const matA = frame.bits.subarray(2 * plane, 3 * plane);
  const matB = frame.bits.subarray(3 * plane, 4 * plane);
  const road = frame.bits.subarray(4 * plane, 5 * plane);

  const pad = (4 - (gridBytes % 4)) % 4;
  const agentOffset = gridBytes + pad;
  const stride = Math.max(8, Math.floor(h.agent_stride || 9));
  const availBytes = Math.max(0, frame.bits.byteLength - agentOffset);
  const maxAgents = Math.floor(availBytes / (stride * 4));
  const numAgents = Math.min(Math.max(0, Math.floor(h.num_agents || 0)), maxAgents);
  const floatBytes = numAgents * stride * 4;
  const aligned = new Uint8Array(floatBytes);
  if (floatBytes > 0) {
    aligned.set(frame.bits.subarray(agentOffset, agentOffset + floatBytes));
  }
  const agents = new Float32Array(aligned.buffer);
  return {
    header: h,
    r,
    elevation,
    food,
    matA,
    matB,
    road,
    agents,
    agentStride: stride,
    numAgents,
  };
}

export interface ClimateTheme {
  icon: string;
  accent: string;
  skyHex: number;
  fogHex: number;
  sunHex: number;
  sunIntensity: number;
  hemiSkyHex: number;
  hemiGroundHex: number;
  meadowRgb: [number, number, number];
  highlandRgb: [number, number, number];
  peakRgb: [number, number, number];
  valleyRgb: [number, number, number];
  particleHex: number;
  particleOpacity: number;
}

export const CLIMATE_THEMES: Record<string, ClimateTheme> = {
  temperate: {
    icon: "🌿",
    accent: "#22c55e",
    skyHex: 0x0f1b2d,
    fogHex: 0x132238,
    sunHex: 0xfff4dc,
    sunIntensity: 1.55,
    hemiSkyHex: 0x8ec5ff,
    hemiGroundHex: 0x26382b,
    meadowRgb: [54, 152, 86],
    highlandRgb: [86, 102, 92],
    peakRgb: [152, 162, 174],
    valleyRgb: [36, 78, 72],
    particleHex: 0xd9f99d,
    particleOpacity: 0.4,
  },
  abundance: {
    icon: "🌾",
    accent: "#10b981",
    skyHex: 0x112432,
    fogHex: 0x17313d,
    sunHex: 0xffe8a3,
    sunIntensity: 1.85,
    hemiSkyHex: 0x9be7ff,
    hemiGroundHex: 0x284b34,
    meadowRgb: [46, 186, 104],
    highlandRgb: [94, 126, 86],
    peakRgb: [176, 184, 168],
    valleyRgb: [32, 98, 86],
    particleHex: 0xfde047,
    particleOpacity: 0.68,
  },
  drought: {
    icon: "☀️",
    accent: "#f97316",
    skyHex: 0x2a180f,
    fogHex: 0x3a2114,
    sunHex: 0xffb86c,
    sunIntensity: 1.95,
    hemiSkyHex: 0xffd29d,
    hemiGroundHex: 0x5c361d,
    meadowRgb: [176, 134, 62],
    highlandRgb: [152, 96, 62],
    peakRgb: [198, 154, 118],
    valleyRgb: [112, 74, 48],
    particleHex: 0xfdba74,
    particleOpacity: 0.62,
  },
  ice_age: {
    icon: "❄️",
    accent: "#38bdf8",
    skyHex: 0x0c1b2e,
    fogHex: 0x142c47,
    sunHex: 0xd6eeff,
    sunIntensity: 1.45,
    hemiSkyHex: 0xbfe6ff,
    hemiGroundHex: 0x29445e,
    meadowRgb: [104, 156, 178],
    highlandRgb: [156, 184, 206],
    peakRgb: [236, 245, 255],
    valleyRgb: [46, 88, 118],
    particleHex: 0xe0f2fe,
    particleOpacity: 0.85,
  },
  mineral_surge: {
    icon: "💎",
    accent: "#a855f7",
    skyHex: 0x17102a,
    fogHex: 0x20163a,
    sunHex: 0xe9d5ff,
    sunIntensity: 1.65,
    hemiSkyHex: 0xc4b5fd,
    hemiGroundHex: 0x2e1f4a,
    meadowRgb: [66, 134, 128],
    highlandRgb: [94, 78, 140],
    peakRgb: [184, 156, 232],
    valleyRgb: [46, 56, 98],
    particleHex: 0xd8b4fe,
    particleOpacity: 0.78,
  },
};

export const CHRONICLE_ICONS: Record<string, string> = {
  era_started: "🌅",
  climate_shift: "🌦️",
  settlement_founded: "🏛️",
  tech_breakthrough: "⚡",
  ruin_formed: "🏚️",
  ruin_rediscovered: "🧭",
  collapse: "📉",
  wiring_shifted: "🧠",
  polity_emerged: "🛡️",
  polity_split: "🔱",
  polity_dissolved: "🌫️",
  norms_abolished: "📜",
  symbols_shuffled: "🎨",
};

export function trWithFallback(t: (k: string) => string, key: string, fallback: string): string {
  const v = t(key);
  return v !== key ? v : fallback;
}

export function formatCivTickerEvent(ev: CivV1ChronicleEvent, t: (k: string) => string): string {
  const d = ev.detail ?? {};
  const climateLabel = (key: unknown) => {
    const s = String(key ?? "temperate");
    return trWithFallback(t, `civ.climate.${s}`, s);
  };
  const structLabel = (key: unknown) => {
    const s = String(key ?? "workshop");
    return trWithFallback(t, `civ.struct.${s}`, s);
  };
  const wiringStateLabel = d.shuffled
    ? trWithFallback(t, "civ.event.wiring_state.shuffled", "shuffled")
    : trWithFallback(t, "civ.event.wiring_state.intact", "intact");
  const normsStateLabel = d.norms_enabled
    ? trWithFallback(t, "civ.event.norms_state.enabled", "restored")
    : trWithFallback(t, "civ.event.norms_state.disabled", "abolished");
  const tpl = t(`civ.event.${ev.kind}`);
  if (tpl === `civ.event.${ev.kind}`) return ev.kind;
  return tpl
    .replace("{population}", String(d.population ?? 0))
    .replace("{climate}", climateLabel(d.climate))
    .replace("{from}", climateLabel(d.from))
    .replace("{to}", climateLabel(d.to))
    .replace("{structures}", String(d.structures ?? 0))
    .replace("{depth}", String(d.depth ?? 0))
    .replace("{efficiency}", String(d.efficiency ?? 0))
    .replace("{kind}", structLabel(d.kind ?? d.original_kind))
    .replace("{sealed_skills}", String(d.sealed_skills ?? d.skills ?? 0))
    .replace("{origin_era}", String(d.origin_era ?? d.from_era ?? 1))
    .replace("{peak}", String(d.peak ?? d.peak_population ?? 0))
    .replace("{remaining}", String(d.remaining ?? d.remaining_population ?? 0))
    .replace("{state}", wiringStateLabel)
    .replace("{id}", String(d.polity_id ?? 0))
    .replace("{parent}", String(d.parent_polity_id ?? 0))
    .replace("{child}", String(d.child_polity_id ?? 0))
    .replace("{members}", String(d.members ?? 0))
    .replace("{ticks}", String(d.age_ticks ?? 0))
    .replace("{count}", String(d.cleared_agents ?? d.agents_shuffled ?? 0))
    .replace("{norms_state}", normsStateLabel);
}

/** Compute terrain RGB [0..255] at a grid cell for both 2D atlas and 3D terrain vertex colors. */
export function computeTerrainRgb(
  elev: number,
  food: number,
  matA: number,
  matB: number,
  road: number,
  theme: ClimateTheme,
): [number, number, number] {
  // Base biome gradient from elevation
  let r: number;
  let g: number;
  let b: number;
  if (elev < 0.25) {
    const k = elev / 0.25;
    r = theme.valleyRgb[0] + (theme.meadowRgb[0] - theme.valleyRgb[0]) * k;
    g = theme.valleyRgb[1] + (theme.meadowRgb[1] - theme.valleyRgb[1]) * k;
    b = theme.valleyRgb[2] + (theme.meadowRgb[2] - theme.valleyRgb[2]) * k;
  } else if (elev < 0.68) {
    const k = (elev - 0.25) / 0.43;
    r = theme.meadowRgb[0] + (theme.highlandRgb[0] - theme.meadowRgb[0]) * k;
    g = theme.meadowRgb[1] + (theme.highlandRgb[1] - theme.meadowRgb[1]) * k;
    b = theme.meadowRgb[2] + (theme.highlandRgb[2] - theme.meadowRgb[2]) * k;
  } else {
    const k = (elev - 0.68) / 0.32;
    r = theme.highlandRgb[0] + (theme.peakRgb[0] - theme.highlandRgb[0]) * k;
    g = theme.highlandRgb[1] + (theme.peakRgb[1] - theme.highlandRgb[1]) * k;
    b = theme.highlandRgb[2] + (theme.peakRgb[2] - theme.highlandRgb[2]) * k;
  }

  // Lush meadow vegetation from food
  const fBlend = Math.min(0.75, food * 0.8);
  r = r * (1 - fBlend) + (theme.meadowRgb[0] * 0.7 + 22) * fBlend;
  g = g * (1 - fBlend) + Math.min(235, theme.meadowRgb[1] * 1.15 + 32) * fBlend;
  b = b * (1 - fBlend) + (theme.meadowRgb[2] * 0.75 + 16) * fBlend;

  // Copper/ochre ore veins (matA) & sapphire/crystal outcrops (matB)
  const aBlend = Math.min(0.65, matA * 0.72);
  if (aBlend > 0.04) {
    r = r * (1 - aBlend) + 226 * aBlend;
    g = g * (1 - aBlend) + 142 * aBlend;
    b = b * (1 - aBlend) + 64 * aBlend;
  }
  const bBlend = Math.min(0.68, matB * 0.75);
  if (bBlend > 0.04) {
    r = r * (1 - bBlend) + 82 * bBlend;
    g = g * (1 - bBlend) + 158 * bBlend;
    b = b * (1 - bBlend) + 244 * bBlend;
  }

  // Golden cobblestone roads
  if (road > 0.06) {
    const rd = Math.min(1, Math.pow(road, 0.72) * 1.15);
    r = r * (1 - rd) + 245 * rd;
    g = g * (1 - rd) + 206 * rd;
    b = b * (1 - rd) + 104 * rd;
  }

  return [
    Math.max(0, Math.min(255, Math.round(r))),
    Math.max(0, Math.min(255, Math.round(g))),
    Math.max(0, Math.min(255, Math.round(b))),
  ];
}

export const ROLE_COLORS = [
  "#cbd5e1", // 0: naive (silver)
  "#fbbf24", // 1: inventor (amber)
  "#e879f9", // 2: learner (magenta)
  "#34d399", // 3: scholar (emerald)
] as const;

export interface Civilization2DViewHandle {
  draw: (frame: Frame) => void;
}

interface ActiveFx2D {
  fx: CivV1Fx;
  born: number;
  duration: number;
}

interface HudSnapshot {
  tick: number;
  era: number;
  climate: string;
  population: number;
  structures: number;
  ruins: number;
  polities: number;
  recentChronicle: CivV1ChronicleEvent[];
}

export const Civilization2DView = forwardRef<
  Civilization2DViewHandle,
  {
    worldWidth: number;
    worldHeight: number;
    toolRadius: number | null;
    onPoint: (x: number, y: number) => void;
    onDisplayFps: (fps: number) => void;
    maxPixels?: number;
    testId?: string;
  }
>(function Civilization2DView({ worldWidth, worldHeight, toolRadius, onPoint, onDisplayFps, maxPixels = 720, testId }, ref) {
  const t = useT();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const terrainOffscreen = useRef<HTMLCanvasElement | null>(null);
  const latestDecoded = useRef<DecodedCivFrame | null>(null);
  const legacyFrame = useRef<Frame | null>(null);
  const fxQueue = useRef<ActiveFx2D[]>([]);
  const lastFxTick = useRef<number>(-1);
  const hoverWorld = useRef<[number, number] | null>(null);
  const rafId = useRef<number>(0);
  const fpsCounter = useRef<{ frames: number; since: number }>({ frames: 0, since: performance.now() });

  const [hud, setHud] = useState<HudSnapshot | null>(null);
  const [legendOpen, setLegendOpen] = useState<boolean>(true);
  const lastHudAt = useRef<number>(0);

  const size = Math.max(320, Math.min(maxPixels, 920));

  const renderNow = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const px = Math.round(size * dpr);
    if (canvas.width !== px || canvas.height !== px) {
      canvas.width = px;
      canvas.height = px;
    }
    ctx.save();
    ctx.scale(dpr, dpr);

    const decoded = latestDecoded.current;
    if (!decoded) {
      // Legacy `field_u8` fallback
      const lf = legacyFrame.current;
      if (lf && lf.header.codec === "field_u8") {
        const w = lf.header.width ?? 64;
        const h = lf.header.height ?? 64;
        const off = terrainOffscreen.current ?? document.createElement("canvas");
        terrainOffscreen.current = off;
        off.width = w;
        off.height = h;
        const octx = off.getContext("2d");
        if (octx) {
          const img = octx.createImageData(w, h);
          const ch = (lf.header as { channels?: number }).channels ?? 3;
          for (let i = 0; i < w * h; i++) {
            img.data[i * 4] = lf.bits[i * ch] ?? 0;
            img.data[i * 4 + 1] = ch > 1 ? lf.bits[i * ch + 1] : lf.bits[i * ch];
            img.data[i * 4 + 2] = ch > 2 ? lf.bits[i * ch + 2] : lf.bits[i * ch];
            img.data[i * 4 + 3] = 255;
          }
          octx.putImageData(img, 0, 0);
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(off, 0, 0, size, size);
        }
      } else {
        ctx.fillStyle = "#0e1726";
        ctx.fillRect(0, 0, size, size);
      }
      ctx.restore();
      return;
    }

    const { header, r, elevation, food, matA, matB, road, agents, agentStride, numAgents } = decoded;
    const ww = header.world_width || worldWidth || 100;
    const wh = header.world_height || worldHeight || 100;
    const sx = size / ww;
    const sy = size / wh;
    const theme = CLIMATE_THEMES[header.climate] ?? CLIMATE_THEMES.temperate;

    // 1. Interpolated topographic terrain + roads
    const off = terrainOffscreen.current ?? document.createElement("canvas");
    terrainOffscreen.current = off;
    if (off.width !== r || off.height !== r) {
      off.width = r;
      off.height = r;
    }
    const octx = off.getContext("2d");
    if (octx) {
      const img = octx.createImageData(r, r);
      const data = img.data;
      for (let i = 0; i < r * r; i++) {
        const [cr, cg, cb] = computeTerrainRgb(
          elevation[i] / 255,
          food[i] / 255,
          matA[i] / 255,
          matB[i] / 255,
          road[i] / 255,
          theme,
        );
        data[i * 4] = cr;
        data[i * 4 + 1] = cg;
        data[i * 4 + 2] = cb;
        data[i * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, 0, 0, size, size);
    }

    // Subtle map grid lines
    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    const step = size / 8;
    ctx.beginPath();
    for (let k = 1; k < 8; k++) {
      ctx.moveTo(k * step, 0);
      ctx.lineTo(k * step, size);
      ctx.moveTo(0, k * step);
      ctx.lineTo(size, k * step);
    }
    ctx.stroke();

    // 2. Polity territory halos
    for (const p of header.polities ?? []) {
      const px0 = p.cx * sx;
      const py0 = p.cy * sy;
      const rad = Math.max(24, Math.min(size * 0.28, Math.sqrt(Math.max(1, p.members)) * 9.5));
      const grad = ctx.createRadialGradient(px0, py0, 4, px0, py0, rad);
      grad.addColorStop(0, `${p.hex}44`);
      grad.addColorStop(0.7, `${p.hex}18`);
      grad.addColorStop(1, `${p.hex}00`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(px0, py0, rad, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = `${p.hex}aa`;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(px0, py0, rad * 0.72, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Polity label badge
      const label = `#${p.id} (${p.members})`;
      ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(10, 15, 28, 0.78)";
      ctx.beginPath();
      ctx.roundRect(px0 - tw / 2 - 5, py0 - rad * 0.72 - 14, tw + 10, 15, 4);
      ctx.fill();
      ctx.strokeStyle = p.hex;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, px0, py0 - rad * 0.72 - 6.5);
    }

    const now = performance.now();

    // 3. Ancient Ruins
    for (const ru of header.ruins ?? []) {
      const rx = ru.x * sx;
      const ry = ru.y * sy;
      const pulse = 0.5 + 0.5 * Math.sin(now * 0.005 + ru.id);
      if (ru.skills > 0) {
        ctx.strokeStyle = `rgba(192, 132, 252, ${0.4 + 0.45 * pulse})`;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(rx, ry, 9 + pulse * 3, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      // Broken pillars icon
      ctx.fillStyle = "#c4b5fd";
      ctx.strokeStyle = "#1e1b4b";
      ctx.lineWidth = 1.2;
      ctx.fillRect(rx - 5, ry - 5, 3.2, 9);
      ctx.strokeRect(rx - 5, ry - 5, 3.2, 9);
      ctx.fillRect(rx + 1.8, ry - 2, 3.2, 6);
      ctx.strokeRect(rx + 1.8, ry - 2, 3.2, 6);
    }

    // 4. Structures (Granary / Workshop / Library)
    for (const st of header.structures ?? []) {
      const x = st.x * sx;
      const y = st.y * sy;
      ctx.save();
      ctx.translate(x, y);
      // Soft ground shadow
      ctx.fillStyle = "rgba(0, 0, 0, 0.32)";
      ctx.beginPath();
      ctx.ellipse(0, 4, 8, 4.5, 0, 0, Math.PI * 2);
      ctx.fill();

      if (st.kind === "granary") {
        // Golden domed silo
        ctx.fillStyle = "#f59e0b";
        ctx.strokeStyle = "#451a03";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(0, -1, 6.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fde68a";
        ctx.beginPath();
        ctx.arc(-1.5, -2.5, 2.4, 0, Math.PI * 2);
        ctx.fill();
      } else if (st.kind === "workshop") {
        // Orange forge hall
        ctx.fillStyle = "#ea580c";
        ctx.strokeStyle = "#431407";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(-6.5, 4);
        ctx.lineTo(-6.5, -2);
        ctx.lineTo(0, -7);
        ctx.lineTo(6.5, -2);
        ctx.lineTo(6.5, 4);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        // Glowing hearth
        ctx.fillStyle = "#fef08a";
        ctx.beginPath();
        ctx.arc(0, 0.5, 2.2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Cyan stepped library temple
        ctx.fillStyle = "#06b6d4";
        ctx.strokeStyle = "#083344";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(0, -8);
        ctx.lineTo(7, 0);
        ctx.lineTo(0, 7);
        ctx.lineTo(-7, 0);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#cffafe";
        ctx.beginPath();
        ctx.arc(0, -0.5, 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 5. Animated Citizens
    for (let i = 0; i < numAgents; i++) {
      const base = i * agentStride;
      const ax = agents[base] * sx;
      const ay = agents[base + 1] * sy;
      const heading = agents[base + 2];
      const energy = agents[base + 3];
      const role = Math.max(0, Math.min(3, Math.round(agents[base + 4])));
      const pr = agents[base + 5];
      const pg = agents[base + 6];
      const pb = agentStride >= 9 ? agents[base + 7] : pr >= 0 ? 0.65 : -1;
      const carry = agentStride >= 9 ? agents[base + 8] : agents[base + 7];

      const hasPolity = pr >= 0 && pg >= 0 && pb >= 0;
      const fill = hasPolity
        ? `rgb(${Math.round(pr * 255)}, ${Math.round(pg * 255)}, ${Math.round(pb * 255)})`
        : ROLE_COLORS[role];
      const rad = 2.6 + Math.min(1.6, energy * 0.9);

      ctx.save();
      ctx.translate(ax, ay);
      ctx.rotate(heading);
      ctx.fillStyle = fill;
      ctx.strokeStyle = role > 0 ? ROLE_COLORS[role] : "rgba(15, 23, 42, 0.85)";
      ctx.lineWidth = role > 0 ? 1.4 : 0.9;
      ctx.beginPath();
      ctx.moveTo(rad * 1.35, 0);
      ctx.lineTo(-rad * 0.9, -rad * 0.85);
      ctx.lineTo(-rad * 0.55, 0);
      ctx.lineTo(-rad * 0.9, rad * 0.85);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (carry > 0.12) {
        ctx.fillStyle = "#fef08a";
        ctx.beginPath();
        ctx.arc(-rad * 0.6, 0, 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 6. Animated storytelling FX (trade arcs, generosity arcs, excavation ripples)
    const aliveFx: ActiveFx2D[] = [];
    for (const item of fxQueue.current) {
      const age = (now - item.born) / item.duration;
      if (age >= 1) continue;
      aliveFx.push(item);
      const alpha = Math.max(0, 1 - age);
      const fx = item.fx;
      if ((fx.kind === "trade" || fx.kind === "share") && fx.x1 !== undefined && fx.y1 !== undefined && fx.x2 !== undefined && fx.y2 !== undefined) {
        const x1 = fx.x1 * sx;
        const y1 = fx.y1 * sy;
        const x2 = fx.x2 * sx;
        const y2 = fx.y2 * sy;
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5 - Math.min(28, Math.hypot(x2 - x1, y2 - y1) * 0.35 + 8);
        ctx.strokeStyle = fx.kind === "trade" ? `rgba(250, 204, 21, ${alpha})` : `rgba(52, 211, 153, ${alpha})`;
        ctx.lineWidth = fx.kind === "trade" ? 2.2 : 2.0;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo(mx, my, x2, y2);
        ctx.stroke();
      } else if (fx.x !== undefined && fx.y !== undefined) {
        const cx = fx.x * sx;
        const cy = fx.y * sy;
        const maxR = fx.kind === "excavate" && fx.rediscovered ? 30 : fx.kind === "build" ? 22 : 16;
        const color =
          fx.kind === "excavate"
            ? fx.rediscovered
              ? `rgba(52, 211, 153, ${alpha})`
              : `rgba(192, 132, 252, ${alpha})`
            : fx.kind === "build"
              ? `rgba(251, 191, 36, ${alpha})`
              : fx.kind === "sanction"
                ? `rgba(244, 63, 94, ${alpha})`
                : `rgba(226, 232, 240, ${alpha * 0.8})`;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 4 + age * maxR, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    fxQueue.current = aliveFx;

    // Hover tool ring
    if (toolRadius !== null && hoverWorld.current) {
      const [hx, hy] = hoverWorld.current;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(hx * sx, hy * sy, Math.max(6, toolRadius * sx), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();
  };

  useEffect(() => {
    let mounted = true;
    const loop = () => {
      if (!mounted) return;
      renderNow();
      if (fxQueue.current.length > 0 || (latestDecoded.current?.header.ruins?.some((ru) => ru.skills > 0) ?? false)) {
        rafId.current = requestAnimationFrame(loop);
      } else {
        rafId.current = 0;
      }
    };
    const ensureLoop = () => {
      if (!rafId.current) rafId.current = requestAnimationFrame(loop);
    };
    ensureLoop();
    return () => {
      mounted = false;
      if (rafId.current) cancelAnimationFrame(rafId.current);
      rafId.current = 0;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size, toolRadius]);

  useImperativeHandle(ref, () => ({
    draw: (frame: Frame) => {
      const decoded = decodeCivV1Frame(frame);
      if (decoded) {
        latestDecoded.current = decoded;
        legacyFrame.current = null;
        const now = performance.now();
        if (
          lastFxTick.current >= 0 &&
          (decoded.header.tick < lastFxTick.current || decoded.header.tick - lastFxTick.current > 25)
        ) {
          fxQueue.current = [];
        }
        if (decoded.header.tick !== lastFxTick.current) {
          lastFxTick.current = decoded.header.tick;
          for (const fx of decoded.header.fx ?? []) {
            fxQueue.current.push({
              fx,
              born: now,
              duration: fx.kind === "excavate" && fx.rediscovered ? 1400 : 950,
            });
          }
          if (fxQueue.current.length > 64) {
            fxQueue.current.splice(0, fxQueue.current.length - 64);
          }
        }
        if (now - lastHudAt.current >= 120) {
          lastHudAt.current = now;
          setHud({
            tick: decoded.header.tick,
            era: decoded.header.era,
            climate: decoded.header.climate,
            population: decoded.header.population,
            structures: decoded.header.structures?.length ?? 0,
            ruins: decoded.header.ruins?.length ?? 0,
            polities: decoded.header.polities?.length ?? 0,
            recentChronicle: decoded.header.recent_chronicle ?? [],
          });
        }
      } else {
        latestDecoded.current = null;
        legacyFrame.current = frame;
      }

      renderNow();
      if (!rafId.current && (fxQueue.current.length > 0 || (decoded?.header.ruins?.some((ru) => ru.skills > 0) ?? false))) {
        const tickLoop = () => {
          renderNow();
          if (fxQueue.current.length > 0 || (latestDecoded.current?.header.ruins?.some((ru) => ru.skills > 0) ?? false)) {
            rafId.current = requestAnimationFrame(tickLoop);
          } else {
            rafId.current = 0;
          }
        };
        rafId.current = requestAnimationFrame(tickLoop);
      }

      fpsCounter.current.frames++;
      const nowFps = performance.now();
      if (nowFps - fpsCounter.current.since >= 1000) {
        onDisplayFps((fpsCounter.current.frames * 1000) / (nowFps - fpsCounter.current.since));
        fpsCounter.current = { frames: 0, since: nowFps };
      }
    },
  }));

  const mapPointer = (ev: React.MouseEvent<HTMLCanvasElement>): [number, number] | null => {
    const rect = ev.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ww = latestDecoded.current?.header.world_width || worldWidth || 100;
    const wh = latestDecoded.current?.header.world_height || worldHeight || 100;
    const x = Math.max(0, Math.min(ww, ((ev.clientX - rect.left) / rect.width) * ww));
    const y = Math.max(0, Math.min(wh, ((ev.clientY - rect.top) / rect.height) * wh));
    return [x, y];
  };

  const climateTheme = CLIMATE_THEMES[hud?.climate ?? "temperate"] ?? CLIMATE_THEMES.temperate;
  const tickerEvents = (hud?.recentChronicle ?? []).slice(-3).reverse();

  return (
    <div
      style={{
        position: "relative",
        width: `${size}px`,
        maxWidth: "100%",
        aspectRatio: "1 / 1",
        borderRadius: "10px",
        overflow: "hidden",
        border: "1px solid var(--border)",
        background: "#0e1726",
      }}
      data-testid="civ-2d-atlas"
    >
      <canvas
        ref={canvasRef}
        data-testid={testId ?? "world-canvas"}
        style={{
          width: "100%",
          height: "100%",
          display: "block",
          cursor: toolRadius !== null ? "crosshair" : "default",
        }}
        onMouseMove={(ev) => {
          hoverWorld.current = mapPointer(ev);
          if (toolRadius !== null) renderNow();
        }}
        onMouseLeave={() => {
          hoverWorld.current = null;
          if (toolRadius !== null) renderNow();
        }}
        onClick={(ev) => {
          const pt = mapPointer(ev);
          if (pt) onPoint(pt[0], pt[1]);
        }}
      />

      {/* Top-left compact HUD */}
      {hud && (
        <div
          style={{
            position: "absolute",
            top: "0.55rem",
            left: "0.55rem",
            display: "flex",
            flexWrap: "wrap",
            gap: "0.35rem",
            pointerEvents: "none",
          }}
        >
          <span
            className="small"
            style={{
              padding: "0.2rem 0.5rem",
              borderRadius: "6px",
              background: "rgba(10, 15, 28, 0.78)",
              border: `1px solid ${climateTheme.accent}88`,
              color: "#f8fafc",
              backdropFilter: "blur(6px)",
            }}
          >
            {climateTheme.icon} {trWithFallback(t, "civ.panel.era", "Era {era}").replace("{era}", String(hud.era))} ·{" "}
            {trWithFallback(t, `civ.climate.${hud.climate}`, hud.climate)}
          </span>
          <span
            className="small mono"
            style={{
              padding: "0.2rem 0.5rem",
              borderRadius: "6px",
              background: "rgba(10, 15, 28, 0.74)",
              color: "#e2e8f0",
              backdropFilter: "blur(6px)",
            }}
          >
            👥 {hud.population} · 🏛️ {hud.structures} · 🏚️ {hud.ruins}
            {hud.polities > 0 ? ` · 🛡️ ${hud.polities}` : ""}
          </span>
        </div>
      )}

      {/* Top-right floating live event ticker (parity with 3D diorama) */}
      {tickerEvents.length > 0 && (
        <div
          data-testid="civ-2d-ticker"
          style={{
            position: "absolute",
            top: "0.55rem",
            right: "0.55rem",
            maxWidth: "260px",
            pointerEvents: "none",
          }}
        >
          <div
            className="small"
            style={{
              padding: "0.3rem 0.5rem",
              borderRadius: "7px",
              background: "rgba(10, 15, 28, 0.78)",
              border: "1px solid rgba(148, 163, 184, 0.28)",
              color: "#e2e8f0",
              backdropFilter: "blur(6px)",
              fontSize: "0.7rem",
            }}
          >
            <div style={{ fontWeight: 600, marginBottom: "0.15rem", color: "#93c5fd" }}>
              📜 {trWithFallback(t, "civ.view.ticker_title", "最新のできごと")}
            </div>
            {tickerEvents.map((ev) => (
              <div
                key={ev.event_id}
                style={{ display: "flex", gap: "0.28rem", alignItems: "baseline", lineHeight: 1.3, marginBottom: "0.12rem" }}
              >
                <span>{CHRONICLE_ICONS[ev.kind] ?? "•"}</span>
                <span className="mono" style={{ opacity: 0.7, fontSize: "0.64rem", whiteSpace: "nowrap" }}>
                  t={ev.tick}
                </span>
                <span>{formatCivTickerEvent(ev, t)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Bottom-left collapsible Visual Legend */}
      <div
        style={{
          position: "absolute",
          bottom: "0.5rem",
          left: "0.5rem",
          maxWidth: "380px",
        }}
      >
        <button
          type="button"
          className="small"
          onClick={() => setLegendOpen((v) => !v)}
          style={{
            padding: "0.18rem 0.5rem",
            background: "rgba(10, 15, 28, 0.8)",
            color: "#f8fafc",
            border: "1px solid rgba(148, 163, 184, 0.35)",
            borderRadius: "6px",
            marginBottom: legendOpen ? "0.28rem" : 0,
          }}
        >
          🗺️ {trWithFallback(t, "civ.legend.toggle", trWithFallback(t, "civ.legend.title", "凡例"))}
        </button>
        {legendOpen && (
          <div
            className="small"
            style={{
              padding: "0.45rem 0.6rem",
              borderRadius: "7px",
              background: "rgba(10, 15, 28, 0.82)",
              color: "#e2e8f0",
              border: "1px solid rgba(148, 163, 184, 0.3)",
              backdropFilter: "blur(6px)",
              display: "grid",
              gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
              gap: "0.2rem 0.65rem",
              fontSize: "0.72rem",
              pointerEvents: "none",
            }}
          >
            <span>🟡 {trWithFallback(t, "civ.legend.granary", "穀物倉")}</span>
            <span>🟠 {trWithFallback(t, "civ.legend.workshop", "工房")}</span>
            <span>🔷 {trWithFallback(t, "civ.legend.library", "図書館")}</span>
            <span>🟣 {trWithFallback(t, "civ.legend.ruin", "古代遺跡")}</span>
            <span>🛣️ {trWithFallback(t, "civ.legend.road", "黄金の街道")}</span>
            <span>✨ {trWithFallback(t, "civ.legend.trade", "交易アーク")}</span>
            <span>💚 {trWithFallback(t, "civ.legend.share", "分け合い")}</span>
            <span>🔮 {trWithFallback(t, "civ.legend.excavate", "遺跡発掘")}</span>
            <span style={{ color: ROLE_COLORS[0] }}>● {trWithFallback(t, "civ.legend.citizen_naive", "一般の住民")}</span>
            <span style={{ color: ROLE_COLORS[1] }}>● {trWithFallback(t, "civ.legend.citizen_inventor", "新しい技の発明者")}</span>
            <span style={{ color: ROLE_COLORS[2] }}>● {trWithFallback(t, "civ.legend.citizen_learner", "技を学んだ住民")}</span>
            <span style={{ color: ROLE_COLORS[3] }}>● {trWithFallback(t, "civ.legend.citizen_scholar", "遺跡の発掘者")}</span>
          </div>
        )}
      </div>
    </div>
  );
});
