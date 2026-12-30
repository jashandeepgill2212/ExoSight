import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/explain",
  },
};

export default function ExplainLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
