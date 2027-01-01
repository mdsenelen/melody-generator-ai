import type { Metadata } from "next";
import localFont from "next/font/local";
import "../styles/globals.css";
import Header from "../components/header";
import Nav from "../components/nav";
import ErrorBoundary from "../components/error-boundary";
import Footer from "../components/footer";
import { Providers } from "./providers";

// The fonts ship with the app (Fontsource's variable builds, OFL-1.1), so
// neither `next build` nor a visitor's browser fetches them from Google.
// next/font/local serves them from this site and sizes the fallback font to match,
// so text doesn't jump when the real font arrives. Latin subset only, as
// before: the UI is in English.
const inter = localFont({
  src: "../node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2",
  weight: "100 900",
  style: "normal",
  variable: "--font-inter",
  display: "swap",
});

const fraunces = localFont({
  src: [
    {
      path: "../node_modules/@fontsource-variable/fraunces/files/fraunces-latin-wght-normal.woff2",
      weight: "100 900",
      style: "normal",
    },
    {
      path: "../node_modules/@fontsource-variable/fraunces/files/fraunces-latin-wght-italic.woff2",
      weight: "100 900",
      style: "italic",
    },
  ],
  variable: "--font-fraunces",
  display: "swap",
});

const jetbrainsMono = localFont({
  src: "../node_modules/@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2",
  weight: "100 800",
  style: "normal",
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "MelodyAI",
  description: "Analyse melodies, render progressions, and generate music variants.",
  icons: {
    icon: "/logo.svg",
    apple: "/logo.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${fraunces.variable} ${jetbrainsMono.variable}`}>
      {/* Browser extensions (e.g. Grammarly) add attributes to <body> before React
          hydrates; suppressHydrationWarning only covers this element's own attributes. */}
      <body
        suppressHydrationWarning
        className="bg-background text-foreground min-h-screen overflow-x-hidden font-sans antialiased"
      >
        <Providers>
          <div className="flex min-h-screen w-full flex-col">
            <header className="border-border flex flex-col gap-3 border-b px-6 py-4 md:flex-row md:items-center md:justify-between md:px-10">
              <Header />
              <Nav />
            </header>
            <ErrorBoundary>
              <main className="flex-1 px-4 py-8 sm:px-6 lg:px-10">{children}</main>
            </ErrorBoundary>
            <Footer />
          </div>
        </Providers>
      </body>
    </html>
  );
}
