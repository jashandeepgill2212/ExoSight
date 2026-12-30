import type { Metadata, Viewport } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

const SITE_URL = "https://exo-sight-mu.vercel.app";
const DEFAULT_TITLE =
  "ExoSight | Kepler Transit Screening & Deep Learning Platform";
const DEFAULT_DESCRIPTION =
  "An independent scientific AI platform for screening NASA Kepler DR25 transit-centered light-curve windows using a PyTorch 1D Convolutional Neural Network.";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: DEFAULT_TITLE,
  description: DEFAULT_DESCRIPTION,
  alternates: {
    canonical: "/",
  },
  openGraph: {
    type: "website",
    siteName: "ExoSight",
    title: DEFAULT_TITLE,
    description: DEFAULT_DESCRIPTION,
    url: SITE_URL,
  },
  twitter: {
    card: "summary_large_image",
    title: DEFAULT_TITLE,
    description: DEFAULT_DESCRIPTION,
  },
};

export const viewport: Viewport = {
  themeColor: "#02050c",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased text-slate-200 selection:bg-cosmos-cyan/30 selection:text-white">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
