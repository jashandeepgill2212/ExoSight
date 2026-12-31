import type { MetadataRoute } from "next";

const SITE_URL = "https://exo-sight-mu.vercel.app";

const PUBLIC_ROUTES = [
  "",
  "/overview",
  "/predict",
  "/performance",
  "/methodology",
  "/about",
  "/showcase",
  "/explain",
  "/uncertainty",
  "/reports",
  "/data-quality",
  "/models",
  "/explorer",
] as const;

export default function sitemap(): MetadataRoute.Sitemap {
  return PUBLIC_ROUTES.map((route) => ({
    url: `${SITE_URL}${route}`,
  }));
}
