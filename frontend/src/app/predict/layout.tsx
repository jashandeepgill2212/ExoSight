import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/predict",
  },
};

export default function PredictLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return children;
}
