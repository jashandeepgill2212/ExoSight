import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/uncertainty",
  },
};

export default function UncertaintyLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
