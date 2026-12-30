import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/data-quality",
  },
};

export default function DataQualityLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
