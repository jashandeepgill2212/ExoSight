"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { ExoplanetFallback } from "./ExoplanetFallback";

const PLANET_VERTEX = /* glsl */ `
  varying vec3 vNormalWorld;
  varying vec3 vPosLocal;
  varying vec3 vWorldPos;

  void main() {
    vPosLocal = normalize(position);
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const PLANET_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;

  varying vec3 vNormalWorld;
  varying vec3 vPosLocal;
  varying vec3 vWorldPos;

  // Compact 3D value noise for procedural atmospheric/ocean exoplanet bands.
  float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
          mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
          mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
      f.z
    );
  }

  float fbm(vec3 p) {
    float val = 0.0;
    float amp = 0.52;
    for (int i = 0; i < 5; i++) {
      val += amp * noise(p);
      p = p * 2.04 + vec3(1.7, 9.2, 4.3);
      amp *= 0.5;
    }
    return val;
  }

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);

    // Subtle zonal flow simulating deep atmospheric circulation.
    vec3 p = vPosLocal * 3.1;
    p.x += sin(p.y * 2.4 + uTime * 0.05) * 0.38;
    float n1 = fbm(p);
    float n2 = fbm(p * 1.9 + vec3(n1 * 1.35, uTime * 0.025, -uTime * 0.015));

    // Deep sapphire ocean / cobalt storm palette.
    vec3 deepOcean = vec3(0.018, 0.055, 0.16);
    vec3 midBlue   = vec3(0.04, 0.19, 0.42);
    vec3 cyanBand  = vec3(0.14, 0.54, 0.78);
    vec3 violetHaze= vec3(0.24, 0.18, 0.52);

    float band = smoothstep(0.25, 0.85, n1);
    vec3 surface = mix(deepOcean, midBlue, band);
    surface = mix(surface, violetHaze, smoothstep(0.55, 0.92, sin(vPosLocal.y * 5.2 + n1 * 2.8) * 0.5 + 0.5) * 0.38);
    surface = mix(surface, cyanBand, smoothstep(0.56, 0.88, n2) * 0.58);

    // Diffuse illumination with soft terminator wrap.
    float ndl = dot(N, L);
    float diff = smoothstep(-0.18, 0.95, ndl);

    // Subtle specular glint over sunlit oceans.
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 34.0) * smoothstep(0.0, 0.5, ndl) * 0.38;

    // Atmospheric Fresnel rim scattering (cyan sunlit limb -> indigo shadow limb).
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.1);
    vec3 rimColor = mix(vec3(0.26, 0.22, 0.78), vec3(0.26, 0.82, 1.0), smoothstep(-0.25, 0.65, ndl));
    float rimStrength = fresnel * (0.25 + 0.95 * smoothstep(-0.35, 0.8, ndl));

    // Faint night-side ambient starshine so silhouette feels cinematic, never muddy.
    vec3 nightAmbient = vec3(0.014, 0.028, 0.068) * (0.55 + 0.45 * band);
    vec3 color = mix(nightAmbient, surface * (0.2 + 1.08 * diff) + vec3(0.58, 0.88, 1.0) * spec, diff);
    color += rimColor * rimStrength;

    gl_FragColor = vec4(color, 1.0);
  }
`;

const CLOUDS_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;

  varying vec3 vNormalWorld;
  varying vec3 vPosLocal;
  varying vec3 vWorldPos;

  float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
          mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
          mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
      f.z
    );
  }

  float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = p * 2.1 + vec3(3.1, 1.7, 7.2);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 L = normalize(uSunDir);
    float ndl = smoothstep(-0.1, 0.85, dot(N, L));

    vec3 p = vPosLocal * 3.8 + vec3(uTime * 0.03, 0.0, uTime * 0.015);
    float w = fbm(p);
    float cloud = smoothstep(0.55, 0.83, w);
    vec3 col = mix(vec3(0.45, 0.72, 0.98), vec3(0.95, 0.98, 1.0), ndl);
    gl_FragColor = vec4(col, cloud * (0.04 + 0.34 * ndl));
  }
`;

const ATMOS_VERTEX = /* glsl */ `
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;

  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const ATMOS_FRAGMENT = /* glsl */ `
  uniform vec3 uSunDir;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    float viewRim = pow(clamp(0.68 - dot(N, -V), 0.0, 1.0), 3.6);
    float sunBias = 0.25 + 0.85 * smoothstep(-0.3, 0.85, dot(N, L));
    vec3 glow = mix(vec3(0.46, 0.36, 0.96), vec3(0.22, 0.76, 1.0), sunBias);
    gl_FragColor = vec4(glow, viewRim * sunBias * 0.72);
  }
`;

function canCreateWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    const gl =
      canvas.getContext("webgl2", { antialias: true, alpha: true }) ||
      canvas.getContext("webgl", { antialias: true, alpha: true });
    return Boolean(gl);
  } catch {
    return false;
  }
}

function makeStarGlowTexture(): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  if (ctx) {
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    g.addColorStop(0.0, "rgba(255, 250, 235, 1.0)");
    g.addColorStop(0.18, "rgba(253, 230, 138, 0.72)");
    g.addColorStop(0.45, "rgba(56, 189, 248, 0.16)");
    g.addColorStop(1.0, "rgba(0, 0, 0, 0.0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

export default function ExoplanetScene({ className = "" }: { className?: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (!canCreateWebGL()) {
      setFallback(true);
      return;
    }

    const isMobile = window.innerWidth < 768;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const maxDpr = isMobile ? 1.25 : 1.75;
    const segs = isMobile ? 40 : 64;
    const starCount = isMobile ? 420 : 900;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isMobile,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      setFallback(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    renderer.setClearColor(0x000000, 0);
    renderer.setSize(container.clientWidth || 480, container.clientHeight || 420);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setFallback(true);
    };
    renderer.domElement.addEventListener("webglcontextlost", onContextLost, false);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      38,
      (container.clientWidth || 480) / Math.max(container.clientHeight || 420, 1),
      0.1,
      100
    );
    camera.position.set(0, 0.25, 5.4);

    const sunDir = new THREE.Vector3(2.4, 1.35, 1.8).normalize();

    const planetGroup = new THREE.Group();
    planetGroup.rotation.z = -0.18;
    scene.add(planetGroup);

    // Core exoplanet sphere with procedural GLSL shader
    const planetGeo = new THREE.SphereGeometry(1.58, segs, segs);
    const planetMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uSunDir: { value: sunDir },
      },
      vertexShader: PLANET_VERTEX,
      fragmentShader: PLANET_FRAGMENT,
    });
    const planetMesh = new THREE.Mesh(planetGeo, planetMat);
    planetGroup.add(planetMesh);

    // Slightly faster-drifting upper cloud layer
    const cloudGeo = new THREE.SphereGeometry(1.61, segs, segs);
    const cloudMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uSunDir: { value: sunDir },
      },
      vertexShader: PLANET_VERTEX,
      fragmentShader: CLOUDS_FRAGMENT,
      transparent: true,
      depthWrite: false,
    });
    const cloudMesh = new THREE.Mesh(cloudGeo, cloudMat);
    planetGroup.add(cloudMesh);

    // Outer atmospheric rim halo (BackSide additive glow)
    const atmosGeo = new THREE.SphereGeometry(1.86, isMobile ? 32 : 48, isMobile ? 32 : 48);
    const atmosMat = new THREE.ShaderMaterial({
      uniforms: { uSunDir: { value: sunDir } },
      vertexShader: ATMOS_VERTEX,
      fragmentShader: ATMOS_FRAGMENT,
      side: THREE.BackSide,
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    planetGroup.add(new THREE.Mesh(atmosGeo, atmosMat));

    // Delicate tilted orbital ring
    const ringGeo = new THREE.TorusGeometry(2.35, 0.008, 8, 128);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.24,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.rotation.x = Math.PI * 0.44;
    planetGroup.add(ringMesh);

    const ringGeo2 = new THREE.TorusGeometry(2.12, 0.005, 8, 128);
    const ringMat2 = new THREE.MeshBasicMaterial({
      color: 0xa78bfa,
      transparent: true,
      opacity: 0.16,
    });
    const ringMesh2 = new THREE.Mesh(ringGeo2, ringMat2);
    ringMesh2.rotation.x = Math.PI * 0.44;
    planetGroup.add(ringMesh2);

    // Distant host star flare sprite
    const starTex = makeStarGlowTexture();
    const starMat = new THREE.SpriteMaterial({
      map: starTex,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      opacity: 0.92,
    });
    const starSprite = new THREE.Sprite(starMat);
    starSprite.position.set(2.35, 1.38, -2.1);
    starSprite.scale.set(2.1, 2.1, 1.0);
    scene.add(starSprite);

    // Subtle multi-tint starfield particles
    const starPositions = new Float32Array(starCount * 3);
    const starColors = new Float32Array(starCount * 3);
    const palette = [
      new THREE.Color(0xe2e8f0),
      new THREE.Color(0xbae6fd),
      new THREE.Color(0xc4b5fd),
      new THREE.Color(0xfef3c7),
    ];
    for (let i = 0; i < starCount; i++) {
      const r = 8 + Math.random() * 14;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPositions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      starPositions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      starPositions[i * 3 + 2] = -Math.abs(r * Math.cos(phi)) - 2;
      const c = palette[i % palette.length];
      starColors[i * 3] = c.r;
      starColors[i * 3 + 1] = c.g;
      starColors[i * 3 + 2] = c.b;
    }
    const starsGeo = new THREE.BufferGeometry();
    starsGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    starsGeo.setAttribute("color", new THREE.BufferAttribute(starColors, 3));
    const starsMat = new THREE.PointsMaterial({
      size: isMobile ? 0.055 : 0.048,
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
    });
    const starsPoints = new THREE.Points(starsGeo, starsMat);
    scene.add(starsPoints);

    // Pause rendering when off-screen or tab hidden
    let inView = true;
    let tabVisible = document.visibilityState === "visible";
    let rafId = 0;
    const clock = new THREE.Clock();

    const renderFrame = (elapsed: number) => {
      planetMat.uniforms.uTime.value = elapsed;
      cloudMat.uniforms.uTime.value = elapsed;
      planetMesh.rotation.y = elapsed * 0.085;
      cloudMesh.rotation.y = elapsed * 0.115;
      starsPoints.rotation.y = elapsed * 0.008;
      planetGroup.position.y = Math.sin(elapsed * 0.45) * 0.05;
      renderer.render(scene, camera);
    };

    // Resize handling — always re-render immediately so canvas never clears blank.
    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 480;
      const h = Math.max(container.clientHeight || 420, 1);
      const mobileNow = window.innerWidth < 768;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, mobileNow ? 1.25 : 1.75));
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, true);
      renderFrame(reducedMotion ? 1.2 : clock.getElapsedTime());
    };
    window.addEventListener("resize", handleResize);
    const resizeObserver = new ResizeObserver(() => handleResize());
    resizeObserver.observe(container);

    const tick = () => {
      if (reducedMotion || !inView || !tabVisible) {
        rafId = 0;
        return;
      }
      renderFrame(clock.getElapsedTime());
      rafId = window.requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (!reducedMotion && inView && tabVisible && rafId === 0) {
        clock.start();
        rafId = window.requestAnimationFrame(tick);
      }
    };

    const observer = new IntersectionObserver(
      ([entry]) => {
        inView = entry.isIntersecting;
        if (inView) startLoop();
      },
      { threshold: 0.05 }
    );
    observer.observe(container);

    const onVisibility = () => {
      tabVisible = document.visibilityState === "visible";
      if (tabVisible) startLoop();
    };
    document.addEventListener("visibilitychange", onVisibility);

    // Initial crisp frame (also satisfies prefers-reduced-motion)
    renderFrame(1.2);
    if (!reducedMotion) {
      startLoop();
    }

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      observer.disconnect();
      resizeObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("resize", handleResize);
      renderer.domElement.removeEventListener("webglcontextlost", onContextLost);
      planetGeo.dispose();
      planetMat.dispose();
      cloudGeo.dispose();
      cloudMat.dispose();
      atmosGeo.dispose();
      atmosMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      ringGeo2.dispose();
      ringMat2.dispose();
      starTex.dispose();
      starMat.dispose();
      starsGeo.dispose();
      starsMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (fallback) {
    return (
      <ExoplanetFallback
        className={className}
        label="Static fallback atmospheric exoplanet illustration"
      />
    );
  }

  return (
    <div
      ref={containerRef}
      role="img"
      aria-label="Interactive rotating 3D exoplanet with atmospheric rim lighting and orbital rings"
      className={`h-full w-full ${className}`}
    />
  );
}
