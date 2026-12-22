import { render, screen } from "@testing-library/react";

import Footer from "../../components/footer";
import Nav from "../../components/nav";

jest.mock("next/navigation", () => ({ usePathname: () => "/analyse" }));

// The darker muted grey (#6b6560) is 3.44:1 on the plain page and dropped to
// 2.73:1 over the homepage background; the secondary grey (#a09a90) is 7:1.
describe("menu and footer text contrast", () => {
  it("draws inactive menu links in the lighter grey, still distinct from the active one", () => {
    render(<Nav />);
    const inactive = screen.getByRole("link", { name: "Progressions" });
    expect(inactive).toHaveClass("text-secondary-foreground", "hover:text-foreground");
    expect(inactive).not.toHaveClass("text-muted-foreground");
    const active = screen.getByRole("link", { name: "Analyse" });
    expect(active).toHaveAttribute("aria-current", "page");
    expect(active).toHaveClass("text-primary");
  });

  it("draws the footer in the lighter grey", () => {
    render(<Footer />);
    const footer = screen.getByRole("contentinfo");
    expect(footer).toHaveClass("text-secondary-foreground");
    expect(footer).not.toHaveClass("text-muted-foreground");
  });
});
