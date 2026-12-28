import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "ExoSight | Kepler Transit Screening & Deep Learning Platform",
  description:
    "An independent scientific AI platform for screening NASA Kepler DR25 transit-centered light-curve windows using a PyTorch 1D Convolutional Neural Network.",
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
