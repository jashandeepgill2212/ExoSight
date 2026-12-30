import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/models",
  },
};

export default function ModelsLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
