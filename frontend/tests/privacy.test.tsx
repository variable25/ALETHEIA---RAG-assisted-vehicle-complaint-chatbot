import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import PrivacyPage from "@/app/privacy/page";

afterEach(cleanup);

describe("NFR-PRIV-05 privacy page", () => {
  it("NFR_PRIV_05 shows the personal-data, cookie and Mistral EU notices", () => {
    render(<PrivacyPage />);
    expect(screen.getByText(/do not include personal data/)).toBeInTheDocument();
    expect(screen.getByText(/one strictly necessary cookie/)).toBeInTheDocument();
    expect(screen.getByText(/Mistral AI in the EU/)).toBeInTheDocument();
  });
});
