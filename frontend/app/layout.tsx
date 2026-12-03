import type { Metadata } from "next";
// Three Google fonts: Inter (body), Fraunces (headings) and JetBrains Mono (code/numbers).
import { Fraunces, Inter, JetBrains_Mono } from "next/font/google";
// The global styles.
import "../styles/globals.css";
// The page parts that appear on every page: header, navigation, error boundary and footer.
import Header from "../components/header";
import Nav from "../components/nav";
import ErrorBoundary from "../components/error-boundary";
import Footer from "../components/footer";
// Wraps the app with React Query.
import { Providers } from "./providers";

// Inter font settings; "variable" makes it available as a CSS variable.
const inter = Inter({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600"],
  variable: "--font-inter",
  // "swap" shows normal text first and swaps when the font is loaded, so no invisible text.
  display: "swap",
});

const fraunces = Fraunces({
  subsets: ["latin"],
  weight: ["300", "400", "500"],
  style: ["normal", "italic"],
  variable: "--font-fraunces",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

// The page title and description (for the browser tab and for search engines).
export const metadata: Metadata = {
  title: "MelodyAI",
  description: "Analyse melodies, render progressions, and generate music variants.",
  // The tab icon.
  icons: {
    icon: "/logo.svg",
    apple: "/logo.svg",
  },
};

// The layout that wraps every page. "children" is the current page.
export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    // The html tag: language English, and the three font variables as CSS classes.
    <html lang="en" className={`${inter.variable} ${fraunces.variable} ${jetbrainsMono.variable}`}>
      {/* Browser extensions (e.g. Grammarly) add attributes to <body> before React
          hydrates; suppressHydrationWarning only covers this element's own attributes. */}
      {/* The body: full height, theme colours, no sideways scrolling. */}
      <body
        suppressHydrationWarning
        className="bg-background text-foreground min-h-screen overflow-x-hidden font-sans antialiased"
      >
        {/* Everything inside can use React Query. */}
        <Providers>
          {/* One column: header, page content, footer. */}
          <div className="flex min-h-screen w-full flex-col">
            {/* The top bar with logo and navigation. */}
            <header className="border-border flex flex-col gap-3 border-b px-6 py-4 md:flex-row md:items-center md:justify-between md:px-10">
              <Header />
              <Nav />
            </header>
            {/* If a page crashes, the error boundary shows a message instead of a white screen. */}
            <ErrorBoundary>
              {/* The page itself goes here. */}
              <main className="flex-1 px-4 py-8 sm:px-6 lg:px-10">{children}</main>
            </ErrorBoundary>
            {/* The footer. */}
            <Footer />
          </div>
        </Providers>
      </body>
    </html>
  );
}
