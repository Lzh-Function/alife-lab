// GPU-accelerated Three.js 3D Living Civilization Diorama for `civilization_world` (`civ_v1` codec).
// Renders displaced living terrain with golden roads & biome shading, animated 3D architectural
// landmarks (Granaries, Workshops, Libraries with rotating knowledge rings, pulsing Ancient Ruins),
// polity territory halos & banners, up to 1024 instanced animated citizens, parabolic trade/share
// arcs, excavation light bursts, climate weather particles, Bloom post-processing, and raycast
// click-to-inspect / click-to-add-resource.
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import type { Frame } from "../lib/api";
import { useT } from "../i18n";
import {
  CHRONICLE_ICONS,
  CLIMATE_THEMES,
  ROLE_COLORS,
  computeTerrainRgb,
  decodeCivV1Frame,
  formatCivTickerEvent,
  trWithFallback,
  type CivV1ChronicleEvent,
  type CivV1Fx,
  type CivV1Header,
  type DecodedCivFrame,
} from "./Civilization2DView";

export interface Civilization3DViewHandle {
  draw: (frame: Frame) => void;
  focusPoint: (wx: number, wy: number) => void;
}

type CameraPreset = "iso" | "top" | "close";

const WORLD_SPAN = 24;
const HALF_SPAN = WORLD_SPAN / 2;
const ELEV_SCALE = 2.65;
const MAX_STRUCT = 64;
const MAX_RUINS = 64;
const MAX_POLITIES = 12;
const MAX_AGENTS = 1024;
const WEATHER_COUNT = 450;
const MAX_ACTIVE_FX = 64;

const CAMERA_PRESETS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  iso: { pos: [0, 17.5, 21.5], target: [0, 0.5, 0] },
  top: { pos: [0, 29.5, 0.6], target: [0, 0, 0] },
  close: { pos: [6.8, 7.6, 10.2], target: [0, 0.9, 0] },
};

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

interface ActiveFx3D {
  kind: "arc" | "ring" | "beacon";
  born: number;
  duration: number;
  object: THREE.Object3D;
  ownedGeometries: THREE.BufferGeometry[];
  ownedMaterials: THREE.Material[];
  spark?: THREE.Mesh;
  curve?: THREE.QuadraticBezierCurve3;
  baseScale?: number;
  maxScale?: number;
  pillar?: THREE.Mesh;
}

function parseHexColor(hex: string, out: THREE.Color): THREE.Color {
  try {
    return out.set(hex);
  } catch {
    return out.setHex(0x38bdf8);
  }
}

export const Civilization3DView = forwardRef<
  Civilization3DViewHandle,
  {
    worldWidth: number;
    worldHeight: number;
    toolRadius: number | null;
    onPoint: (x: number, y: number) => void;
    onDisplayFps: (fps: number) => void;
    width: number;
    testId?: string;
  }
>(function Civilization3DView({ worldWidth, worldHeight, toolRadius, onPoint, onDisplayFps, width, testId }, ref) {
  const t = useT();
  const hostRef = useRef<HTMLDivElement | null>(null);
  const onPointRef = useRef(onPoint);
  const onFpsRef = useRef(onDisplayFps);
  const toolRadiusRef = useRef<number | null>(toolRadius);
  const worldDimRef = useRef({ w: worldWidth || 100, h: worldHeight || 100 });
  onPointRef.current = onPoint;
  onFpsRef.current = onDisplayFps;
  toolRadiusRef.current = toolRadius;

  const latestFrameRef = useRef<DecodedCivFrame | null>(null);
  const pendingFrameRef = useRef<DecodedCivFrame | null>(null);
  const cameraGoalRef = useRef<{
    fromPos: THREE.Vector3;
    toPos: THREE.Vector3;
    fromTarget: THREE.Vector3;
    toTarget: THREE.Vector3;
    startedAt: number;
    duration: number;
  } | null>(null);
  const triggerCameraRef = useRef<(preset: CameraPreset) => void>(() => undefined);
  const triggerFocusRef = useRef<(wx: number, wy: number) => void>(() => undefined);

  const [webglError, setWebglError] = useState<string | null>(null);
  const [legacyFrameNotice, setLegacyFrameNotice] = useState<boolean>(false);
  const [hud, setHud] = useState<HudSnapshot | null>(null);
  const [legendOpen, setLegendOpen] = useState<boolean>(true);
  const lastHudAt = useRef<number>(0);

  const viewWidth = Math.max(360, width);
  const viewHeight = Math.max(380, Math.min(680, Math.round(viewWidth * 0.68)));

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance",
      });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : "WebGL2 unavailable");
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(viewWidth, viewHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.domElement.dataset.testid = testId ?? "world-canvas";
    renderer.domElement.style.display = "block";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    host.appendChild(renderer.domElement);

    const disposedGeos: THREE.BufferGeometry[] = [];
    const disposedMats: THREE.Material[] = [];
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
      disposedGeos.push(g);
      return g;
    };
    const trackMat = <T extends THREE.Material>(m: T): T => {
      disposedMats.push(m);
      return m;
    };

    const scene = new THREE.Scene();
    const skyColor = new THREE.Color(CLIMATE_THEMES.temperate.skyHex);
    const fogColor = new THREE.Color(CLIMATE_THEMES.temperate.fogHex);
    scene.background = skyColor;
    scene.fog = new THREE.FogExp2(fogColor.getHex(), 0.0145);

    const camera = new THREE.PerspectiveCamera(44, viewWidth / viewHeight, 0.2, 140);
    camera.position.set(...CAMERA_PRESETS.iso.pos);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI * 0.47;
    controls.minDistance = 7;
    controls.maxDistance = 46;
    controls.target.set(...CAMERA_PRESETS.iso.target);
    controls.update();

    triggerCameraRef.current = (preset: CameraPreset) => {
      const cfg = CAMERA_PRESETS[preset];
      cameraGoalRef.current = {
        fromPos: camera.position.clone(),
        toPos: new THREE.Vector3(...cfg.pos),
        fromTarget: controls.target.clone(),
        toTarget: new THREE.Vector3(...cfg.target),
        startedAt: performance.now(),
        duration: 460,
      };
    };

    triggerFocusRef.current = (wx: number, wy: number) => {
      const [x3, z3] = to3D(wx, wy);
      const y3 = terrainHeightAt(wx, wy);
      cameraGoalRef.current = {
        fromPos: camera.position.clone(),
        toPos: new THREE.Vector3(x3 + 4.4, y3 + 6.2, z3 + 6.4),
        fromTarget: controls.target.clone(),
        toTarget: new THREE.Vector3(x3, y3 + 0.4, z3),
        startedAt: performance.now(),
        duration: 520,
      };
    };

    // Post-processing with subtle GPU bloom
    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(viewWidth, viewHeight), 0.36, 0.55, 0.78);
    composer.addPass(bloomPass);
    composer.addPass(new OutputPass());

    // Lighting
    const hemiLight = new THREE.HemisphereLight(
      CLIMATE_THEMES.temperate.hemiSkyHex,
      CLIMATE_THEMES.temperate.hemiGroundHex,
      0.85,
    );
    scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(CLIMATE_THEMES.temperate.sunHex, CLIMATE_THEMES.temperate.sunIntensity);
    sunLight.position.set(16, 26, 14);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(1024, 1024);
    sunLight.shadow.camera.left = -16;
    sunLight.shadow.camera.right = 16;
    sunLight.shadow.camera.top = 16;
    sunLight.shadow.camera.bottom = -16;
    sunLight.shadow.camera.near = 2;
    sunLight.shadow.camera.far = 65;
    sunLight.shadow.bias = -0.0005;
    scene.add(sunLight);

    const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.42);
    rimLight.position.set(-18, 12, -16);
    scene.add(rimLight);

    // Diorama Tabletop Plinth
    const plinthGeo = trackGeo(new THREE.BoxGeometry(WORLD_SPAN + 0.9, 1.15, WORLD_SPAN + 0.9));
    const plinthMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x111827,
        roughness: 0.75,
        metalness: 0.2,
      }),
    );
    const plinthMesh = new THREE.Mesh(plinthGeo, plinthMat);
    plinthMesh.position.set(0, -0.58, 0);
    plinthMesh.receiveShadow = true;
    scene.add(plinthMesh);

    const trimGeo = trackGeo(new THREE.BoxGeometry(WORLD_SPAN + 1.05, 0.09, WORLD_SPAN + 1.05));
    const trimMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x334155,
        emissive: 0x1e293b,
        emissiveIntensity: 0.4,
        roughness: 0.35,
        metalness: 0.65,
      }),
    );
    const trimMesh = new THREE.Mesh(trimGeo, trimMat);
    trimMesh.position.set(0, -0.02, 0);
    scene.add(trimMesh);

    // Translucent Valley Water Basin
    const waterGeo = trackGeo(new THREE.PlaneGeometry(WORLD_SPAN - 0.1, WORLD_SPAN - 0.1));
    waterGeo.rotateX(-Math.PI / 2);
    const waterMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: 0x0e7490,
        emissive: 0x083344,
        emissiveIntensity: 0.25,
        roughness: 0.18,
        metalness: 0.1,
        transparent: true,
        opacity: 0.46,
      }),
    );
    const waterMesh = new THREE.Mesh(waterGeo, waterMat);
    waterMesh.position.y = 0.22;
    scene.add(waterMesh);

    // Dynamic Terrain Mesh (rebuilt if resolution `r` changes)
    let terrainR = 0;
    let terrainGeo: THREE.PlaneGeometry | null = null;
    const terrainMat = trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.84,
        metalness: 0.06,
      }),
    );
    let terrainMesh: THREE.Mesh | null = null;

    const ensureTerrain = (r: number) => {
      if (terrainR === r && terrainMesh && terrainGeo) return;
      if (terrainMesh) scene.remove(terrainMesh);
      if (terrainGeo) terrainGeo.dispose();
      terrainR = r;
      terrainGeo = new THREE.PlaneGeometry(WORLD_SPAN, WORLD_SPAN, r - 1, r - 1);
      terrainGeo.rotateX(-Math.PI / 2);
      const count = r * r;
      terrainGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
      terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
      terrainMesh.receiveShadow = true;
      terrainMesh.castShadow = false;
      scene.add(terrainMesh);
    };
    ensureTerrain(40);

    // Helpers for world <-> 3D coordinates & terrain height sampling
    const to3D = (wx: number, wy: number): [number, number] => {
      const { w, h } = worldDimRef.current;
      return [(wx / w - 0.5) * WORLD_SPAN, (wy / h - 0.5) * WORLD_SPAN];
    };

    const terrainHeightAt = (wx: number, wy: number): number => {
      const dec = latestFrameRef.current;
      if (!dec) return 0.3;
      const { w, h } = worldDimRef.current;
      const r = dec.r;
      const fx = Math.max(0, Math.min(r - 1.001, (wx / w) * (r - 1)));
      const fy = Math.max(0, Math.min(r - 1.001, (wy / h) * (r - 1)));
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = fx - x0;
      const ty = fy - y0;
      const e00 = dec.elevation[y0 * r + x0] / 255;
      const e10 = dec.elevation[y0 * r + x0 + 1] / 255;
      const e01 = dec.elevation[(y0 + 1) * r + x0] / 255;
      const e11 = dec.elevation[(y0 + 1) * r + x0 + 1] / 255;
      const e0 = e00 + (e10 - e00) * tx;
      const e1 = e01 + (e11 - e01) * tx;
      const elev = e0 + (e1 - e0) * ty;
      const road = dec.road[y0 * r + x0] / 255;
      return Math.max(0.16, elev * ELEV_SCALE - road * 0.08);
    };

    // --- 3D Architectural Landmarks (InstancedMesh) ---
    // 1. Granaries: sandstone silo + golden cone roof + base ring
    const granaryBaseGeo = trackGeo(new THREE.CylinderGeometry(0.42, 0.48, 0.14, 14));
    const granaryBodyGeo = trackGeo(new THREE.CylinderGeometry(0.32, 0.36, 0.62, 14));
    const granaryRoofGeo = trackGeo(new THREE.ConeGeometry(0.42, 0.44, 14));
    const stonePlinthMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.85 }));
    const granaryBodyMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.55, metalness: 0.12 }),
    );
    const granaryRoofMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0x92400e,
        emissiveIntensity: 0.25,
        roughness: 0.45,
      }),
    );
    const granaryBases = new THREE.InstancedMesh(granaryBaseGeo, stonePlinthMat, MAX_STRUCT);
    const granaryBodies = new THREE.InstancedMesh(granaryBodyGeo, granaryBodyMat, MAX_STRUCT);
    const granaryRoofs = new THREE.InstancedMesh(granaryRoofGeo, granaryRoofMat, MAX_STRUCT);
    granaryBodies.castShadow = true;
    granaryRoofs.castShadow = true;
    granaryBases.count = granaryBodies.count = granaryRoofs.count = 0;
    scene.add(granaryBases, granaryBodies, granaryRoofs);

    // 2. Workshops: timber hall + terracotta roof + chimney + glowing forge hearth
    const wsBodyGeo = trackGeo(new THREE.BoxGeometry(0.68, 0.44, 0.54));
    const wsRoofGeo = trackGeo(new THREE.ConeGeometry(0.56, 0.36, 4));
    wsRoofGeo.rotateY(Math.PI / 4);
    const wsChimneyGeo = trackGeo(new THREE.BoxGeometry(0.14, 0.46, 0.14));
    const wsHearthGeo = trackGeo(new THREE.SphereGeometry(0.13, 8, 8));
    const wsBodyMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x78716c, roughness: 0.8 }));
    const wsRoofMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xc2410c, roughness: 0.6 }));
    const wsChimneyMat = trackMat(new THREE.MeshStandardMaterial({ color: 0x44403c, roughness: 0.9 }));
    const wsHearthMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xfb923c,
        emissive: 0xff5a00,
        emissiveIntensity: 2.2,
        roughness: 0.2,
      }),
    );
    const wsBodies = new THREE.InstancedMesh(wsBodyGeo, wsBodyMat, MAX_STRUCT);
    const wsRoofs = new THREE.InstancedMesh(wsRoofGeo, wsRoofMat, MAX_STRUCT);
    const wsChimneys = new THREE.InstancedMesh(wsChimneyGeo, wsChimneyMat, MAX_STRUCT);
    const wsHearths = new THREE.InstancedMesh(wsHearthGeo, wsHearthMat, MAX_STRUCT);
    wsBodies.castShadow = true;
    wsRoofs.castShadow = true;
    wsBodies.count = wsRoofs.count = wsChimneys.count = wsHearths.count = 0;
    scene.add(wsBodies, wsRoofs, wsChimneys, wsHearths);

    // 3. Libraries: stepped ivory temple + glowing cyan dome + floating rotating turquoise knowledge ring
    const libBaseGeo = trackGeo(new THREE.CylinderGeometry(0.46, 0.56, 0.24, 8));
    const libDomeGeo = trackGeo(new THREE.SphereGeometry(0.32, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.55));
    const libRingGeo = trackGeo(new THREE.TorusGeometry(0.34, 0.045, 8, 22));
    const libBaseMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.4, metalness: 0.15 }));
    const libDomeMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x22d3ee,
        emissive: 0x06b6d4,
        emissiveIntensity: 1.35,
        roughness: 0.2,
        metalness: 0.25,
      }),
    );
    const libRingMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x67e8f9,
        emissive: 0x22d3ee,
        emissiveIntensity: 2.0,
        roughness: 0.15,
      }),
    );
    const libBases = new THREE.InstancedMesh(libBaseGeo, libBaseMat, MAX_STRUCT);
    const libDomes = new THREE.InstancedMesh(libDomeGeo, libDomeMat, MAX_STRUCT);
    const libRings = new THREE.InstancedMesh(libRingGeo, libRingMat, MAX_STRUCT);
    libBases.castShadow = true;
    libBases.count = libDomes.count = libRings.count = 0;
    scene.add(libBases, libDomes, libRings);
    const libraryAnchors: Array<{ x3: number; y3: number; z3: number; skills: number }> = [];

    // 4. Ancient Ruins: asymmetric broken lavender pillars + pulsing violet arcane ring
    const ruinPillarAGeo = trackGeo(new THREE.BoxGeometry(0.16, 0.62, 0.16));
    const ruinPillarBGeo = trackGeo(new THREE.BoxGeometry(0.15, 0.36, 0.15));
    const ruinAuraGeo = trackGeo(new THREE.RingGeometry(0.38, 0.52, 24));
    ruinAuraGeo.rotateX(-Math.PI / 2);
    const ruinStoneMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xa78bfa, roughness: 0.82, metalness: 0.08 }),
    );
    const ruinAuraMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xc084fc,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    const ruinPillarsA = new THREE.InstancedMesh(ruinPillarAGeo, ruinStoneMat, MAX_RUINS);
    const ruinPillarsB = new THREE.InstancedMesh(ruinPillarBGeo, ruinStoneMat, MAX_RUINS);
    const ruinAuras = new THREE.InstancedMesh(ruinAuraGeo, ruinAuraMat, MAX_RUINS);
    ruinPillarsA.castShadow = true;
    ruinPillarsA.count = ruinPillarsB.count = ruinAuras.count = 0;
    scene.add(ruinPillarsA, ruinPillarsB, ruinAuras);
    const ruinAuraAnchors: Array<{ x3: number; y3: number; z3: number; id: number }> = [];

    // 5. Emergent Polity Territory Rings & Cultural Banners
    const polityRingGeo = trackGeo(new THREE.RingGeometry(0.86, 1.0, 36));
    polityRingGeo.rotateX(-Math.PI / 2);
    const polityPoleGeo = trackGeo(new THREE.CylinderGeometry(0.03, 0.04, 1.55, 6));
    const polityFlagGeo = trackGeo(new THREE.BoxGeometry(0.58, 0.32, 0.04));
    polityFlagGeo.translate(0.29, 0, 0); // Pivot smoothly from the flagpole
    const polityOrbGeo = trackGeo(new THREE.SphereGeometry(0.11, 10, 8));
    const polityRingMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.42,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    const polityPoleMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.6, roughness: 0.3 }));
    const polityFlagMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        emissive: 0x334155,
        emissiveIntensity: 0.45,
        roughness: 0.4,
      }),
    );
    const polityOrbMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xffffff,
      }),
    );
    const polityRings = new THREE.InstancedMesh(polityRingGeo, polityRingMat, MAX_POLITIES);
    const polityPoles = new THREE.InstancedMesh(polityPoleGeo, polityPoleMat, MAX_POLITIES);
    const polityFlags = new THREE.InstancedMesh(polityFlagGeo, polityFlagMat, MAX_POLITIES);
    const polityOrbs = new THREE.InstancedMesh(polityOrbGeo, polityOrbMat, MAX_POLITIES);
    // Pre-allocate instanceColor buffers before frame 0 so WebGL2 shaders compile with USE_INSTANCING_COLOR
    const initWhite = new THREE.Color(0xffffff);
    polityRings.setColorAt(0, initWhite);
    polityFlags.setColorAt(0, initWhite);
    polityOrbs.setColorAt(0, initWhite);
    polityRings.count = polityPoles.count = polityFlags.count = polityOrbs.count = 0;
    scene.add(polityRings, polityPoles, polityFlags, polityOrbs);
    const polityBannerAnchors: Array<{ x3: number; y3: number; z3: number; id: number; color: THREE.Color }> = [];

    // 6. Animated 3D Citizens (InstancedMesh up to 1024)
    const bodyGeo = trackGeo(new THREE.ConeGeometry(0.145, 0.34, 7));
    const headGeo = trackGeo(new THREE.SphereGeometry(0.095, 8, 6));
    const packGeo = trackGeo(new THREE.BoxGeometry(0.11, 0.11, 0.11));
    const bodyMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.45, metalness: 0.1 }));
    const headMat = trackMat(new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.05 }));
    const packMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xfef08a,
        emissive: 0xd97706,
        emissiveIntensity: 0.9,
        roughness: 0.3,
      }),
    );
    const citizenBodies = new THREE.InstancedMesh(bodyGeo, bodyMat, MAX_AGENTS);
    const citizenHeads = new THREE.InstancedMesh(headGeo, headMat, MAX_AGENTS);
    const citizenPacks = new THREE.InstancedMesh(packGeo, packMat, MAX_AGENTS);
    citizenBodies.setColorAt(0, initWhite);
    citizenHeads.setColorAt(0, initWhite);
    citizenBodies.castShadow = true;
    citizenBodies.count = citizenHeads.count = citizenPacks.count = 0;
    scene.add(citizenBodies, citizenHeads, citizenPacks);

    // 7. Real-Time Storytelling FX group + shared primitives
    const fxGroup = new THREE.Group();
    scene.add(fxGroup);
    const sharedSparkGeo = trackGeo(new THREE.SphereGeometry(0.11, 8, 6));
    const sharedRingGeo = trackGeo(new THREE.RingGeometry(0.75, 1.0, 28));
    sharedRingGeo.rotateX(-Math.PI / 2);
    const sharedPillarGeo = trackGeo(new THREE.CylinderGeometry(0.08, 0.36, 4.6, 12, 1, true));
    const activeFx: ActiveFx3D[] = [];
    let lastFxTick = -1;

    const disposeFxItem = (item: ActiveFx3D) => {
      fxGroup.remove(item.object);
      for (const g of item.ownedGeometries) g.dispose();
      for (const m of item.ownedMaterials) m.dispose();
    };

    const spawnFx = (fx: CivV1Fx, now: number) => {
      if (activeFx.length >= MAX_ACTIVE_FX) {
        const oldest = activeFx.shift();
        if (oldest) disposeFxItem(oldest);
      }
      if (
        (fx.kind === "trade" || fx.kind === "share") &&
        fx.x1 !== undefined &&
        fx.y1 !== undefined &&
        fx.x2 !== undefined &&
        fx.y2 !== undefined
      ) {
        const [ax, az] = to3D(fx.x1, fx.y1);
        const [bx, bz] = to3D(fx.x2, fx.y2);
        const ay = terrainHeightAt(fx.x1, fx.y1) + 0.32;
        const by = terrainHeightAt(fx.x2, fx.y2) + 0.32;
        const dist = Math.hypot(bx - ax, bz - az);
        // Skip wrap-around across torus edges
        if (dist > WORLD_SPAN * 0.52) return;
        const mid = new THREE.Vector3((ax + bx) * 0.5, Math.max(ay, by) + 1.0 + Math.min(2.4, dist * 0.28), (az + bz) * 0.5);
        const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(ax, ay, az), mid, new THREE.Vector3(bx, by, bz));
        const pts = curve.getPoints(18);
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const hex = fx.kind === "trade" ? 0xfacc15 : 0x34d399;
        const lineMat = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: 0.95,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const line = new THREE.Line(lineGeo, lineMat);
        const sparkMat = new THREE.MeshBasicMaterial({
          color: fx.kind === "trade" ? 0xfef9c3 : 0xa7f3d0,
          transparent: true,
          opacity: 1,
          blending: THREE.AdditiveBlending,
        });
        const spark = new THREE.Mesh(sharedSparkGeo, sparkMat);
        spark.position.copy(curve.getPoint(0));
        const grp = new THREE.Group();
        grp.add(line, spark);
        fxGroup.add(grp);
        activeFx.push({
          kind: "arc",
          born: now,
          duration: 1050,
          object: grp,
          ownedGeometries: [lineGeo],
          ownedMaterials: [lineMat, sparkMat],
          spark,
          curve,
        });
      } else if (fx.x !== undefined && fx.y !== undefined) {
        const [cx, cz] = to3D(fx.x, fx.y);
        const cy = terrainHeightAt(fx.x, fx.y) + 0.08;
        const isRediscovery = fx.kind === "excavate" && Boolean(fx.rediscovered);
        const hex =
          fx.kind === "excavate"
            ? isRediscovery
              ? 0x34d399
              : 0xc084fc
            : fx.kind === "build"
              ? 0xfbbf24
              : fx.kind === "sanction"
                ? 0xf43f5e
                : fx.kind === "ruin_collapse"
                  ? 0xa78bfa
                  : 0xf8fafc;
        const ringMat = new THREE.MeshBasicMaterial({
          color: hex,
          transparent: true,
          opacity: 0.92,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const ring = new THREE.Mesh(sharedRingGeo, ringMat);
        ring.position.set(cx, cy, cz);
        ring.scale.setScalar(0.35);

        const grp = new THREE.Group();
        grp.add(ring);
        const ownedMats: THREE.Material[] = [ringMat];
        let pillar: THREE.Mesh | undefined;

        if (isRediscovery) {
          const pillarMat = new THREE.MeshBasicMaterial({
            color: 0x6ee7b7,
            transparent: true,
            opacity: 0.62,
            side: THREE.DoubleSide,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          });
          pillar = new THREE.Mesh(sharedPillarGeo, pillarMat);
          pillar.position.set(cx, cy + 2.3, cz);
          grp.add(pillar);
          ownedMats.push(pillarMat);
        }

        fxGroup.add(grp);
        activeFx.push({
          kind: isRediscovery ? "beacon" : "ring",
          born: now,
          duration: isRediscovery ? 1650 : fx.kind === "build" ? 1150 : 880,
          object: grp,
          ownedGeometries: [],
          ownedMaterials: ownedMats,
          baseScale: 0.35,
          maxScale: isRediscovery ? 3.2 : fx.kind === "build" ? 2.1 : 1.45,
          pillar,
        });
      }
    };

    // 8. GPU Atmospheric Weather Particles
    const weatherPositions = new Float32Array(WEATHER_COUNT * 3);
    const weatherSeeds = new Float32Array(WEATHER_COUNT);
    for (let i = 0; i < WEATHER_COUNT; i++) {
      weatherPositions[i * 3] = (Math.random() - 0.5) * (WORLD_SPAN + 2);
      weatherPositions[i * 3 + 1] = 0.6 + Math.random() * 10.5;
      weatherPositions[i * 3 + 2] = (Math.random() - 0.5) * (WORLD_SPAN + 2);
      weatherSeeds[i] = Math.random() * Math.PI * 2;
    }
    const weatherGeo = trackGeo(new THREE.BufferGeometry());
    weatherGeo.setAttribute("position", new THREE.BufferAttribute(weatherPositions, 3));
    const weatherMat = trackMat(
      new THREE.PointsMaterial({
        color: CLIMATE_THEMES.temperate.particleHex,
        size: 0.16,
        transparent: true,
        opacity: CLIMATE_THEMES.temperate.particleOpacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    const weatherPoints = new THREE.Points(weatherGeo, weatherMat);
    scene.add(weatherPoints);

    // Scratch objects (zero per-frame allocations)
    const dummy = new THREE.Object3D();
    const tmpColor = new THREE.Color();
    const targetSky = new THREE.Color(CLIMATE_THEMES.temperate.skyHex);
    const targetFog = new THREE.Color(CLIMATE_THEMES.temperate.fogHex);
    const targetSun = new THREE.Color(CLIMATE_THEMES.temperate.sunHex);
    const targetHemiSky = new THREE.Color(CLIMATE_THEMES.temperate.hemiSkyHex);
    const targetHemiGround = new THREE.Color(CLIMATE_THEMES.temperate.hemiGroundHex);
    const targetParticle = new THREE.Color(CLIMATE_THEMES.temperate.particleHex);
    const roleThreeColors = ROLE_COLORS.map((hex) => new THREE.Color(hex));

    let currentClimate = "temperate";

    // Apply a decoded `civ_v1` frame to all terrain/structure/polity/citizen GPU buffers
    const applyDecodedFrame = (dec: DecodedCivFrame, now: number) => {
      latestFrameRef.current = dec;
      const h: CivV1Header = dec.header;
      worldDimRef.current = {
        w: h.world_width || worldWidth || 100,
        h: h.world_height || worldHeight || 100,
      };
      currentClimate = h.climate || "temperate";
      const theme = CLIMATE_THEMES[currentClimate] ?? CLIMATE_THEMES.temperate;

      targetSky.setHex(theme.skyHex);
      targetFog.setHex(theme.fogHex);
      targetSun.setHex(theme.sunHex);
      targetHemiSky.setHex(theme.hemiSkyHex);
      targetHemiGround.setHex(theme.hemiGroundHex);
      targetParticle.setHex(theme.particleHex);

      // Update terrain geometry & vertex colors
      ensureTerrain(dec.r);
      if (terrainGeo) {
        const posAttr = terrainGeo.getAttribute("position") as THREE.BufferAttribute;
        const colAttr = terrainGeo.getAttribute("color") as THREE.BufferAttribute;
        const posArr = posAttr.array as Float32Array;
        const colArr = colAttr.array as Float32Array;
        const r = dec.r;

        // Precompute polity centers in grid coordinates for subtle territory ground tint
        const pols = (h.polities ?? []).map((p) => {
          const c = new THREE.Color();
          parseHexColor(p.hex, c);
          return {
            gx: (p.cx / worldDimRef.current.w) * (r - 1),
            gy: (p.cy / worldDimRef.current.h) * (r - 1),
            rad2: Math.max(16, p.members * 1.4),
            r: c.r,
            g: c.g,
            b: c.b,
          };
        });

        for (let iy = 0; iy < r; iy++) {
          for (let ix = 0; ix < r; ix++) {
            const idx = iy * r + ix;
            const elev = dec.elevation[idx] / 255;
            const food = dec.food[idx] / 255;
            const ma = dec.matA[idx] / 255;
            const mb = dec.matB[idx] / 255;
            const rd = dec.road[idx] / 255;

            posArr[idx * 3 + 1] = Math.max(0.08, elev * ELEV_SCALE - rd * 0.08);
            const [cr, cg, cb] = computeTerrainRgb(elev, food, ma, mb, rd, theme);
            // Convert sRGB palette into linear working space for rich ACESFilmic shading
            tmpColor.setRGB(cr / 255, cg / 255, cb / 255, THREE.SRGBColorSpace);
            let rf = tmpColor.r;
            let gf = tmpColor.g;
            let bf = tmpColor.b;

            // Soft territory ground tint (both already in linear space)
            for (let k = 0; k < pols.length; k++) {
              const p = pols[k];
              const dx = ix - p.gx;
              const dy = iy - p.gy;
              const d2 = dx * dx + dy * dy;
              if (d2 < p.rad2) {
                const w = (1 - d2 / p.rad2) * 0.28;
                rf = rf * (1 - w) + p.r * w;
                gf = gf * (1 - w) + p.g * w;
                bf = bf * (1 - w) + p.b * w;
              }
            }

            colArr[idx * 3] = rf;
            colArr[idx * 3 + 1] = gf;
            colArr[idx * 3 + 2] = bf;
          }
        }
        posAttr.needsUpdate = true;
        colAttr.needsUpdate = true;
        terrainGeo.computeVertexNormals();
      }

      // Update Architectural Landmarks
      let gIdx = 0;
      let wIdx = 0;
      let lIdx = 0;
      libraryAnchors.length = 0;

      for (const st of h.structures ?? []) {
        const [x3, z3] = to3D(st.x, st.y);
        const y3 = terrainHeightAt(st.x, st.y);
        if (st.kind === "granary" && gIdx < MAX_STRUCT) {
          const foodScale = 1 + Math.min(0.45, (st.food ?? 0) * 0.12);
          dummy.position.set(x3, y3 + 0.06, z3);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          granaryBases.setMatrixAt(gIdx, dummy.matrix);

          dummy.position.set(x3, y3 + 0.12 + 0.31 * foodScale, z3);
          dummy.scale.set(1, foodScale, 1);
          dummy.updateMatrix();
          granaryBodies.setMatrixAt(gIdx, dummy.matrix);

          dummy.position.set(x3, y3 + 0.12 + 0.62 * foodScale + 0.21, z3);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          granaryRoofs.setMatrixAt(gIdx, dummy.matrix);
          gIdx++;
        } else if (st.kind === "workshop" && wIdx < MAX_STRUCT) {
          const yaw = (st.id * 1.1) % (Math.PI * 2);
          dummy.position.set(x3, y3 + 0.22, z3);
          dummy.rotation.set(0, yaw, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          wsBodies.setMatrixAt(wIdx, dummy.matrix);

          dummy.position.set(x3, y3 + 0.61, z3);
          dummy.updateMatrix();
          wsRoofs.setMatrixAt(wIdx, dummy.matrix);

          dummy.position.set(x3 + Math.cos(yaw) * 0.22, y3 + 0.58, z3 - Math.sin(yaw) * 0.22);
          dummy.updateMatrix();
          wsChimneys.setMatrixAt(wIdx, dummy.matrix);

          dummy.position.set(x3 - Math.cos(yaw) * 0.28, y3 + 0.18, z3 + Math.sin(yaw) * 0.28);
          dummy.updateMatrix();
          wsHearths.setMatrixAt(wIdx, dummy.matrix);
          wIdx++;
        } else if (lIdx < MAX_STRUCT) {
          dummy.position.set(x3, y3 + 0.12, z3);
          dummy.rotation.set(0, 0, 0);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          libBases.setMatrixAt(lIdx, dummy.matrix);

          dummy.position.set(x3, y3 + 0.24, z3);
          dummy.updateMatrix();
          libDomes.setMatrixAt(lIdx, dummy.matrix);

          libraryAnchors.push({ x3, y3, z3, skills: st.skills ?? 0 });
          lIdx++;
        }
      }
      granaryBases.count = granaryBodies.count = granaryRoofs.count = gIdx;
      wsBodies.count = wsRoofs.count = wsChimneys.count = wsHearths.count = wIdx;
      libBases.count = libDomes.count = libRings.count = lIdx;
      if (gIdx > 0) {
        granaryBases.instanceMatrix.needsUpdate = true;
        granaryBodies.instanceMatrix.needsUpdate = true;
        granaryRoofs.instanceMatrix.needsUpdate = true;
      }
      if (wIdx > 0) {
        wsBodies.instanceMatrix.needsUpdate = true;
        wsRoofs.instanceMatrix.needsUpdate = true;
        wsChimneys.instanceMatrix.needsUpdate = true;
        wsHearths.instanceMatrix.needsUpdate = true;
      }
      if (lIdx > 0) {
        libBases.instanceMatrix.needsUpdate = true;
        libDomes.instanceMatrix.needsUpdate = true;
      }

      // Update Ancient Ruins
      let rIdx = 0;
      ruinAuraAnchors.length = 0;
      for (const ru of h.ruins ?? []) {
        if (rIdx >= MAX_RUINS) break;
        const [x3, z3] = to3D(ru.x, ru.y);
        const y3 = terrainHeightAt(ru.x, ru.y);
        const yaw = (ru.id * 1.7) % (Math.PI * 2);

        dummy.position.set(x3 - 0.16, y3 + 0.3, z3);
        dummy.rotation.set(0.08, yaw, -0.09);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        ruinPillarsA.setMatrixAt(rIdx, dummy.matrix);

        dummy.position.set(x3 + 0.18, y3 + 0.18, z3 + 0.08);
        dummy.rotation.set(-0.12, yaw + 0.6, 0.15);
        dummy.updateMatrix();
        ruinPillarsB.setMatrixAt(rIdx, dummy.matrix);

        if (ru.skills > 0) {
          ruinAuraAnchors.push({ x3, y3, z3, id: ru.id });
        }
        rIdx++;
      }
      ruinPillarsA.count = ruinPillarsB.count = rIdx;
      ruinAuras.count = ruinAuraAnchors.length;
      if (rIdx > 0) {
        ruinPillarsA.instanceMatrix.needsUpdate = true;
        ruinPillarsB.instanceMatrix.needsUpdate = true;
      }

      // Update Emergent Polities (territory rings + cultural banners)
      let pIdx = 0;
      polityBannerAnchors.length = 0;
      for (const p of h.polities ?? []) {
        if (pIdx >= MAX_POLITIES) break;
        const [x3, z3] = to3D(p.cx, p.cy);
        const y3 = terrainHeightAt(p.cx, p.cy);
        const radius = Math.max(1.2, Math.min(5.2, Math.sqrt(Math.max(1, p.members)) * 0.42));
        const col = parseHexColor(p.hex, tmpColor).clone();

        dummy.position.set(x3, y3 + 0.12, z3);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(radius, 1, radius);
        dummy.updateMatrix();
        polityRings.setMatrixAt(pIdx, dummy.matrix);
        polityRings.setColorAt(pIdx, col);

        dummy.position.set(x3, y3 + 0.78, z3);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        polityPoles.setMatrixAt(pIdx, dummy.matrix);

        dummy.position.set(x3, y3 + 1.62, z3);
        dummy.updateMatrix();
        polityOrbs.setMatrixAt(pIdx, dummy.matrix);
        polityOrbs.setColorAt(pIdx, col);

        polityBannerAnchors.push({ x3, y3, z3, id: p.id, color: col });
        pIdx++;
      }
      polityRings.count = polityPoles.count = polityFlags.count = polityOrbs.count = pIdx;
      if (pIdx > 0) {
        polityRings.instanceMatrix.needsUpdate = true;
        if (polityRings.instanceColor) polityRings.instanceColor.needsUpdate = true;
        polityPoles.instanceMatrix.needsUpdate = true;
        polityOrbs.instanceMatrix.needsUpdate = true;
        if (polityOrbs.instanceColor) polityOrbs.instanceColor.needsUpdate = true;
      }

      // Clear stale FX on timeline seek / restore / run switch, then spawn new storytelling FX
      if (lastFxTick >= 0 && (h.tick < lastFxTick || h.tick - lastFxTick > 25)) {
        for (const item of activeFx) disposeFxItem(item);
        activeFx.length = 0;
      }
      if (h.tick !== lastFxTick) {
        lastFxTick = h.tick;
        for (const fx of h.fx ?? []) {
          spawnFx(fx, now);
        }
      }
    };

    // Update animated citizens + rotating library rings + pulsing ruin auras + fluttering banners
    const animateDynamicEntities = (now: number, dt: number) => {
      const tSec = now * 0.001;
      const dec = latestFrameRef.current;

      // Smoothly interpolate climate lighting & atmosphere
      const lerpK = Math.min(1, dt * 2.2);
      skyColor.lerp(targetSky, lerpK);
      fogColor.lerp(targetFog, lerpK);
      (scene.fog as THREE.FogExp2).color.copy(fogColor);
      sunLight.color.lerp(targetSun, lerpK);
      const theme = CLIMATE_THEMES[currentClimate] ?? CLIMATE_THEMES.temperate;
      sunLight.intensity += (theme.sunIntensity - sunLight.intensity) * lerpK;
      hemiLight.color.lerp(targetHemiSky, lerpK);
      hemiLight.groundColor.lerp(targetHemiGround, lerpK);
      weatherMat.color.lerp(targetParticle, lerpK);
      weatherMat.opacity += (theme.particleOpacity - weatherMat.opacity) * lerpK;

      // Subtle valley water shimmer & ice-age freeze tint
      waterMesh.position.y = 0.22 + Math.sin(tSec * 1.4) * 0.015;
      waterMat.color.lerp(tmpColor.setHex(currentClimate === "ice_age" ? 0x7dd3fc : 0x0e7490), lerpK);

      // Gentle forge hearth pulse
      wsHearthMat.emissiveIntensity = 1.9 + 0.65 * Math.sin(tSec * 7.5);

      // Rotating Library knowledge rings
      for (let i = 0; i < libraryAnchors.length; i++) {
        const a = libraryAnchors[i];
        const speed = a.skills > 0 ? 1.8 : 0.7;
        dummy.position.set(a.x3, a.y3 + 0.84 + Math.sin(tSec * 2.5 + i) * 0.06, a.z3);
        dummy.rotation.set(Math.PI * 0.38, tSec * speed + i, Math.sin(tSec + i) * 0.2);
        dummy.scale.setScalar(a.skills > 0 ? 1.08 : 0.85);
        dummy.updateMatrix();
        libRings.setMatrixAt(i, dummy.matrix);
      }
      if (libraryAnchors.length > 0) libRings.instanceMatrix.needsUpdate = true;

      // Pulsing Ancient Ruin auras
      for (let i = 0; i < ruinAuraAnchors.length; i++) {
        const a = ruinAuraAnchors[i];
        const pulse = 1.0 + 0.22 * Math.sin(tSec * 3.4 + a.id);
        dummy.position.set(a.x3, a.y3 + 0.09, a.z3);
        dummy.rotation.set(0, tSec * 0.6, 0);
        dummy.scale.set(pulse, 1, pulse);
        dummy.updateMatrix();
        ruinAuras.setMatrixAt(i, dummy.matrix);
      }
      if (ruinAuraAnchors.length > 0) ruinAuras.instanceMatrix.needsUpdate = true;

      // Fluttering Polity Banners (pivoted directly from flagpole)
      for (let i = 0; i < polityBannerAnchors.length; i++) {
        const b = polityBannerAnchors[i];
        const wave = Math.sin(tSec * 4.2 + b.id * 1.3) * 0.28;
        dummy.position.set(b.x3, b.y3 + 1.32, b.z3);
        dummy.rotation.set(0, wave, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        polityFlags.setMatrixAt(i, dummy.matrix);
        polityFlags.setColorAt(i, b.color);
      }
      if (polityBannerAnchors.length > 0) {
        polityFlags.instanceMatrix.needsUpdate = true;
        if (polityFlags.instanceColor) polityFlags.instanceColor.needsUpdate = true;
      }

      // Citizens (animated bobbing + polity/role colors + carried cargo packs)
      if (dec) {
        const { agents, agentStride, numAgents } = dec;
        const count = Math.min(numAgents, MAX_AGENTS);
        let packIdx = 0;
        for (let i = 0; i < count; i++) {
          const base = i * agentStride;
          const ax = agents[base];
          const ay = agents[base + 1];
          const heading = agents[base + 2];
          const energy = agents[base + 3];
          const role = Math.max(0, Math.min(3, Math.round(agents[base + 4])));
          const pr = agents[base + 5];
          const pg = agents[base + 6];
          const pb = agentStride >= 9 ? agents[base + 7] : pr >= 0 ? 0.65 : -1;
          const carry = agentStride >= 9 ? agents[base + 8] : agents[base + 7];

          const [x3, z3] = to3D(ax, ay);
          const y3 = terrainHeightAt(ax, ay);
          const bob = Math.abs(Math.sin(tSec * 8.5 + i * 1.37)) * 0.055;
          const scale = 0.85 + Math.min(0.45, energy * 0.28);

          dummy.position.set(x3, y3 + 0.17 * scale + bob, z3);
          dummy.rotation.order = "YXZ";
          dummy.rotation.set(0.24, Math.PI / 2 - heading, 0);
          dummy.scale.setScalar(scale);
          dummy.updateMatrix();
          citizenBodies.setMatrixAt(i, dummy.matrix);

          const hasPolity = pr >= 0 && pg >= 0 && pb >= 0;
          if (hasPolity) {
            tmpColor.setRGB(pr, pg, pb, THREE.SRGBColorSpace);
            citizenBodies.setColorAt(i, tmpColor);
          } else {
            citizenBodies.setColorAt(i, roleThreeColors[role]);
          }

          // Head shifted slightly forward along heading so facing direction reads immediately
          dummy.position.set(
            x3 + Math.cos(heading) * 0.055 * scale,
            y3 + 0.39 * scale + bob,
            z3 + Math.sin(heading) * 0.055 * scale,
          );
          dummy.rotation.set(0, 0, 0);
          dummy.scale.setScalar(scale);
          dummy.updateMatrix();
          citizenHeads.setMatrixAt(i, dummy.matrix);
          citizenHeads.setColorAt(i, role > 0 ? roleThreeColors[role] : tmpColor.setHex(0xf8fafc));

          if (carry > 0.1 && packIdx < MAX_AGENTS) {
            const backX = x3 - Math.cos(heading) * 0.13 * scale;
            const backZ = z3 - Math.sin(heading) * 0.13 * scale;
            dummy.position.set(backX, y3 + 0.22 * scale + bob, backZ);
            dummy.rotation.set(0, -heading, 0);
            dummy.scale.setScalar(0.8 + carry * 0.55);
            dummy.updateMatrix();
            citizenPacks.setMatrixAt(packIdx, dummy.matrix);
            packIdx++;
          }
        }
        citizenBodies.count = count;
        citizenHeads.count = count;
        citizenPacks.count = packIdx;
        if (count > 0) {
          citizenBodies.instanceMatrix.needsUpdate = true;
          citizenHeads.instanceMatrix.needsUpdate = true;
          if (citizenBodies.instanceColor) citizenBodies.instanceColor.needsUpdate = true;
          if (citizenHeads.instanceColor) citizenHeads.instanceColor.needsUpdate = true;
        }
        if (packIdx > 0) citizenPacks.instanceMatrix.needsUpdate = true;
      }

      // Animate storytelling FX
      for (let i = activeFx.length - 1; i >= 0; i--) {
        const item = activeFx[i];
        const u = (now - item.born) / item.duration;
        if (u >= 1) {
          disposeFxItem(item);
          activeFx.splice(i, 1);
          continue;
        }
        const fade = Math.max(0, 1 - u);
        if (item.kind === "arc" && item.curve && item.spark) {
          item.spark.position.copy(item.curve.getPoint(Math.min(1, u * 1.15)));
          item.spark.scale.setScalar(0.8 + 0.5 * Math.sin(u * Math.PI));
          for (const m of item.ownedMaterials) {
            if ("opacity" in m) (m as THREE.Material & { opacity: number }).opacity = fade;
          }
        } else {
          const s = (item.baseScale ?? 0.3) + ((item.maxScale ?? 1.8) - (item.baseScale ?? 0.3)) * Math.pow(u, 0.7);
          const ringChild = item.object.children[0];
          if (ringChild) ringChild.scale.setScalar(s);
          if (item.pillar) {
            item.pillar.scale.set(1 - u * 0.5, 1 + u * 0.4, 1 - u * 0.5);
          }
          for (const m of item.ownedMaterials) {
            if ("opacity" in m) (m as THREE.Material & { opacity: number }).opacity = fade * 0.9;
          }
        }
      }

      // Animate GPU Atmospheric Weather Particles
      const posAttr = weatherGeo.getAttribute("position") as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let i = 0; i < WEATHER_COUNT; i++) {
        const i3 = i * 3;
        const sd = weatherSeeds[i];
        if (currentClimate === "ice_age") {
          arr[i3] += Math.sin(tSec * 1.3 + sd) * dt * 0.65;
          arr[i3 + 1] -= dt * 2.1;
          arr[i3 + 2] += Math.cos(tSec * 1.1 + sd) * dt * 0.55;
        } else if (currentClimate === "drought") {
          arr[i3] += dt * 3.2;
          arr[i3 + 1] += Math.sin(tSec * 2.4 + sd) * dt * 0.3;
          arr[i3 + 2] += dt * 0.9;
        } else if (currentClimate === "mineral_surge") {
          arr[i3] += Math.sin(tSec * 1.5 + sd) * dt * 0.4;
          arr[i3 + 1] += dt * 1.35;
          arr[i3 + 2] += Math.cos(tSec * 1.5 + sd) * dt * 0.4;
        } else if (currentClimate === "abundance") {
          arr[i3] += Math.sin(tSec * 0.9 + sd) * dt * 0.7;
          arr[i3 + 1] += Math.sin(tSec * 1.6 + sd) * dt * 0.45 + dt * 0.25;
          arr[i3 + 2] += Math.cos(tSec * 0.8 + sd) * dt * 0.55;
        } else {
          arr[i3] += Math.sin(tSec * 0.6 + sd) * dt * 0.35;
          arr[i3 + 1] += Math.sin(tSec * 0.9 + sd) * dt * 0.2;
          arr[i3 + 2] += Math.cos(tSec * 0.6 + sd) * dt * 0.35;
        }
        // Wrap within diorama airspace
        if (arr[i3] > HALF_SPAN + 1) arr[i3] = -HALF_SPAN - 1;
        if (arr[i3] < -HALF_SPAN - 1) arr[i3] = HALF_SPAN + 1;
        if (arr[i3 + 2] > HALF_SPAN + 1) arr[i3 + 2] = -HALF_SPAN - 1;
        if (arr[i3 + 2] < -HALF_SPAN - 1) arr[i3 + 2] = HALF_SPAN + 1;
        if (arr[i3 + 1] < 0.4) arr[i3 + 1] = 11.0;
        if (arr[i3 + 1] > 11.2) arr[i3 + 1] = 0.5;
      }
      posAttr.needsUpdate = true;

      // Smooth camera preset transition
      if (toolRadiusRef.current === null && hoverRing.visible) hoverRing.visible = false;
      if (cameraGoalRef.current) {
        const g = cameraGoalRef.current;
        const u = Math.min(1, (now - g.startedAt) / g.duration);
        const ease = 1 - Math.pow(1 - u, 3);
        camera.position.lerpVectors(g.fromPos, g.toPos, ease);
        controls.target.lerpVectors(g.fromTarget, g.toTarget, ease);
        if (u >= 1) cameraGoalRef.current = null;
      }
    };

    // Interactive 3D ground hover cursor ring (shown when Inspect / Add Resource tool is active)
    const hoverRingGeo = trackGeo(new THREE.RingGeometry(0.84, 1.0, 32));
    hoverRingGeo.rotateX(-Math.PI / 2);
    const hoverRingMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    const hoverRing = new THREE.Mesh(hoverRingGeo, hoverRingMat);
    hoverRing.visible = false;
    scene.add(hoverRing);

    // Raycast click-to-inspect / click-to-add-resource + ground hover cursor (ignores drags)
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    let downPt: { x: number; y: number } | null = null;
    const hitTerrain = (clientX: number, clientY: number): THREE.Vector3 | null => {
      if (!terrainMesh) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      ndc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(terrainMesh, false);
      return hits.length > 0 ? hits[0].point : null;
    };
    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return;
      downPt = { x: ev.clientX, y: ev.clientY };
    };
    const onPointerMove = (ev: PointerEvent) => {
      const tr = toolRadiusRef.current;
      if (tr === null) {
        hoverRing.visible = false;
        return;
      }
      const pt = hitTerrain(ev.clientX, ev.clientY);
      if (pt) {
        const { w } = worldDimRef.current;
        const r3 = Math.max(0.42, (tr / Math.max(1, w)) * WORLD_SPAN);
        hoverRing.position.set(pt.x, pt.y + 0.14, pt.z);
        hoverRing.scale.setScalar(r3);
        hoverRing.visible = true;
      } else {
        hoverRing.visible = false;
      }
    };
    const onPointerLeave = () => {
      hoverRing.visible = false;
    };
    const onPointerUp = (ev: PointerEvent) => {
      if (!downPt || ev.button !== 0) return;
      const dist = Math.hypot(ev.clientX - downPt.x, ev.clientY - downPt.y);
      downPt = null;
      if (dist > 5) return;
      const pt = hitTerrain(ev.clientX, ev.clientY);
      if (pt) {
        const { w, h } = worldDimRef.current;
        const wx = Math.max(0, Math.min(w, (pt.x / WORLD_SPAN + 0.5) * w));
        const wy = Math.max(0, Math.min(h, (pt.z / WORLD_SPAN + 0.5) * h));
        onPointRef.current(wx, wy);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerleave", onPointerLeave);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    // Resize observer
    const ro = new ResizeObserver(() => {
      const cw = Math.max(320, host.clientWidth);
      const ch = Math.max(340, host.clientHeight);
      camera.aspect = cw / ch;
      camera.updateProjectionMatrix();
      renderer.setSize(cw, ch);
      composer.setSize(cw, ch);
      bloomPass.resolution.set(cw, ch);
    });
    ro.observe(host);

    // Animation loop
    let raf = 0;
    let prev = performance.now();
    let fpsFrames = 0;
    let fpsSince = prev;

    const renderLoop = (now: number) => {
      raf = requestAnimationFrame(renderLoop);
      const dt = Math.min(0.05, Math.max(0.001, (now - prev) * 0.001));
      prev = now;

      if (pendingFrameRef.current) {
        const pf = pendingFrameRef.current;
        pendingFrameRef.current = null;
        applyDecodedFrame(pf, now);
      }

      animateDynamicEntities(now, dt);
      controls.update();
      composer.render();

      fpsFrames++;
      if (now - fpsSince >= 1000) {
        onFpsRef.current((fpsFrames * 1000) / (now - fpsSince));
        fpsFrames = 0;
        fpsSince = now;
      }
    };
    raf = requestAnimationFrame(renderLoop);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerleave", onPointerLeave);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();
      for (const item of activeFx) disposeFxItem(item);
      activeFx.length = 0;
      if (terrainGeo) terrainGeo.dispose();
      for (const g of disposedGeos) g.dispose();
      for (const m of disposedMats) m.dispose();
      bloomPass.dispose();
      composer.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === host) {
        host.removeChild(renderer.domElement);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useImperativeHandle(ref, () => ({
    focusPoint: (wx: number, wy: number) => {
      triggerFocusRef.current(wx, wy);
    },
    draw: (frame: Frame) => {
      const dec = decodeCivV1Frame(frame);
      if (!dec) {
        setLegacyFrameNotice(true);
        return;
      }
      setLegacyFrameNotice(false);
      pendingFrameRef.current = dec;
      const now = performance.now();
      if (now - lastHudAt.current >= 140) {
        lastHudAt.current = now;
        setHud({
          tick: dec.header.tick,
          era: dec.header.era,
          climate: dec.header.climate,
          population: dec.header.population,
          structures: dec.header.structures?.length ?? 0,
          ruins: dec.header.ruins?.length ?? 0,
          polities: dec.header.polities?.length ?? 0,
          recentChronicle: dec.header.recent_chronicle ?? [],
        });
      }
    },
  }));

  const climateTheme = CLIMATE_THEMES[hud?.climate ?? "temperate"] ?? CLIMATE_THEMES.temperate;
  const tickerEvents = (hud?.recentChronicle ?? []).slice(-3).reverse();

  return (
    <div style={{ width: `${viewWidth}px`, maxWidth: "100%" }}>
      <div
        data-testid="civ-3d-diorama"
        style={{
          position: "relative",
          width: "100%",
          height: `${viewHeight}px`,
          borderRadius: "10px",
          overflow: "hidden",
          border: "1px solid var(--border)",
          background: "#0f1b2d",
          cursor: toolRadius !== null ? "crosshair" : "grab",
        }}
      >
        <div ref={hostRef} style={{ width: "100%", height: "100%" }} />

        {webglError && (
          <div
            className="error small"
            style={{
              position: "absolute",
              inset: "1rem",
              display: "grid",
              placeItems: "center",
              textAlign: "center",
            }}
          >
            WebGL2 unavailable: {webglError}
          </div>
        )}

        {legacyFrameNotice && !webglError && (
          <div
            className="small"
            data-testid="civ-3d-legacy-hint"
            style={{
              position: "absolute",
              inset: "auto 1rem 3.2rem auto",
              padding: "0.35rem 0.65rem",
              borderRadius: "7px",
              background: "rgba(15, 23, 42, 0.88)",
              color: "#fef08a",
              border: "1px solid rgba(250, 204, 21, 0.45)",
              backdropFilter: "blur(6px)",
            }}
          >
            {trWithFallback(
              t,
              "civ.view.legacy_hint",
              "旧形式の保存データです。「2D」表示に切り替えると確認できます。",
            )}
          </div>
        )}

        {/* Top-Left HUD: Era, Climate, KPI Pills, Camera Presets */}
        <div
          style={{
            position: "absolute",
            top: "0.6rem",
            left: "0.6rem",
            display: "flex",
            flexDirection: "column",
            gap: "0.4rem",
            pointerEvents: "none",
            maxWidth: "calc(100% - 1.2rem)",
          }}
        >
          {hud && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem", alignItems: "center" }}>
              <span
                className="small"
                data-testid="civ-3d-climate-pill"
                style={{
                  padding: "0.24rem 0.58rem",
                  borderRadius: "7px",
                  background: "rgba(10, 15, 28, 0.78)",
                  border: `1px solid ${climateTheme.accent}99`,
                  color: "#f8fafc",
                  fontWeight: 600,
                  backdropFilter: "blur(8px)",
                }}
              >
                {climateTheme.icon}{" "}
                {trWithFallback(t, "civ.panel.era", "Era {era}").replace("{era}", String(hud.era))} ·{" "}
                {trWithFallback(t, `civ.climate.${hud.climate}`, hud.climate)}
              </span>
              <span
                className="small mono"
                data-testid="civ-3d-kpi-pill"
                style={{
                  padding: "0.24rem 0.55rem",
                  borderRadius: "7px",
                  background: "rgba(10, 15, 28, 0.74)",
                  border: "1px solid rgba(148, 163, 184, 0.25)",
                  color: "#e2e8f0",
                  backdropFilter: "blur(8px)",
                }}
              >
                👥 {hud.population} · 🏛️ {hud.structures} · 🏚️ {hud.ruins}
                {hud.polities > 0 ? ` · 🛡️ ${hud.polities}` : ""}
              </span>
            </div>
          )}

          <div
            style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap", pointerEvents: "auto" }}
            role="group"
            aria-label="3D camera presets"
          >
            {(
              [
                ["iso", "civ.view.cam_iso", "斜め俯瞰"],
                ["top", "civ.view.cam_top", "真上マップ"],
                ["close", "civ.view.cam_close", "クローズアップ"],
              ] as const
            ).map(([id, key, fb]) => (
              <button
                key={id}
                type="button"
                data-testid={`civ-cam-${id}`}
                className="small"
                onClick={() => triggerCameraRef.current(id)}
                style={{
                  padding: "0.18rem 0.52rem",
                  borderRadius: "6px",
                  background: "rgba(15, 23, 42, 0.78)",
                  color: "#f8fafc",
                  border: "1px solid rgba(148, 163, 184, 0.35)",
                  backdropFilter: "blur(6px)",
                  fontSize: "0.74rem",
                }}
              >
                🎥 {trWithFallback(t, key, fb)}
              </button>
            ))}
          </div>
        </div>

        {/* Top-Right Floating Live Event Ticker */}
        {tickerEvents.length > 0 && (
          <div
            data-testid="civ-3d-ticker"
            style={{
              position: "absolute",
              top: "0.6rem",
              right: "0.6rem",
              maxWidth: "300px",
              display: "flex",
              flexDirection: "column",
              gap: "0.25rem",
              pointerEvents: "none",
            }}
          >
            <div
              className="small"
              style={{
                padding: "0.32rem 0.55rem",
                borderRadius: "8px",
                background: "rgba(10, 15, 28, 0.76)",
                border: "1px solid rgba(148, 163, 184, 0.28)",
                color: "#e2e8f0",
                backdropFilter: "blur(8px)",
                fontSize: "0.72rem",
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: "0.2rem", color: "#93c5fd" }}>
                📜 {trWithFallback(t, "civ.view.ticker_title", "最新のできごと")}
              </div>
              {tickerEvents.map((ev) => (
                <div
                  key={ev.event_id}
                  style={{
                    display: "flex",
                    gap: "0.3rem",
                    alignItems: "baseline",
                    lineHeight: 1.32,
                    marginBottom: "0.15rem",
                  }}
                >
                  <span>{CHRONICLE_ICONS[ev.kind] ?? "•"}</span>
                  <span className="mono" style={{ opacity: 0.7, fontSize: "0.66rem", whiteSpace: "nowrap" }}>
                    t={ev.tick}
                  </span>
                  <span>{formatCivTickerEvent(ev, t)}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Bottom-Left Collapsible Visual Legend */}
        <div
          data-testid="civ-3d-legend"
          style={{
            position: "absolute",
            bottom: "0.55rem",
            left: "0.55rem",
            maxWidth: "390px",
          }}
        >
          <button
            type="button"
            className="small"
            data-testid="civ-3d-legend-toggle"
            onClick={() => setLegendOpen((v) => !v)}
            style={{
              padding: "0.2rem 0.55rem",
              borderRadius: "6px",
              background: "rgba(10, 15, 28, 0.8)",
              color: "#f8fafc",
              border: "1px solid rgba(148, 163, 184, 0.35)",
              backdropFilter: "blur(6px)",
              marginBottom: legendOpen ? "0.28rem" : 0,
              fontSize: "0.74rem",
            }}
          >
            🗺️ {trWithFallback(t, "civ.legend.toggle", trWithFallback(t, "civ.legend.title", "マップの見方"))}
          </button>
          {legendOpen && (
            <div
              className="small"
              style={{
                padding: "0.45rem 0.65rem",
                borderRadius: "8px",
                background: "rgba(10, 15, 28, 0.82)",
                border: "1px solid rgba(148, 163, 184, 0.28)",
                color: "#e2e8f0",
                backdropFilter: "blur(8px)",
                display: "grid",
                gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                gap: "0.2rem 0.7rem",
                fontSize: "0.72rem",
                pointerEvents: "none",
              }}
            >
              <span>🟡 {trWithFallback(t, "civ.legend.granary", "穀物倉（金の塔）")}</span>
              <span>🟠 {trWithFallback(t, "civ.legend.workshop", "工房（赤い炉）")}</span>
              <span>🔷 {trWithFallback(t, "civ.legend.library", "図書館（光る輪）")}</span>
              <span>🟣 {trWithFallback(t, "civ.legend.ruin", "古代遺跡（紫の柱）")}</span>
              <span>🛣️ {trWithFallback(t, "civ.legend.road", "黄金の街道")}</span>
              <span>✨ {trWithFallback(t, "civ.legend.trade", "交易の光のアーチ")}</span>
              <span>💚 {trWithFallback(t, "civ.legend.share", "食料の分け合い")}</span>
              <span>🔮 {trWithFallback(t, "civ.legend.excavate", "遺跡の発掘波")}</span>
              <span style={{ color: ROLE_COLORS[0] }}>● {trWithFallback(t, "civ.legend.citizen_naive", "一般の住民")}</span>
              <span style={{ color: ROLE_COLORS[1] }}>● {trWithFallback(t, "civ.legend.citizen_inventor", "新しい技の発明者")}</span>
              <span style={{ color: ROLE_COLORS[2] }}>● {trWithFallback(t, "civ.legend.citizen_learner", "技を学んだ住民")}</span>
              <span style={{ color: ROLE_COLORS[3] }}>● {trWithFallback(t, "civ.legend.citizen_scholar", "遺跡の発掘者")}</span>
            </div>
          )}
        </div>
      </div>

      <div className="small muted" style={{ marginTop: "0.25rem" }}>
        {trWithFallback(
          t,
          "civ.view.hint",
          "ドラッグで回転・ホイールで拡大縮小・右ドラッグで移動。ツール選択中は地形クリックで住民検査や資源追加ができます。",
        )}
      </div>
    </div>
  );
});
