import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/explorer",
  },
};

export default function ExplorerLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
