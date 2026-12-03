import { useState } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ListboxSelect } from "../../../components/ui/listbox-select";

const options = [
  { value: "", label: "System default" },
  { value: "a", label: "Headset Mic" },
  { value: "b", label: "USB Condenser" },
];

function Harness({
  disabled = false,
  onChange,
  onOpen,
}: {
  disabled?: boolean;
  onChange?: (value: string) => void;
  onOpen?: () => void;
}) {
  const [value, setValue] = useState("");
  return (
    <>
      <ListboxSelect
        label="Microphone"
        options={options}
        value={value}
        disabled={disabled}
        onOpen={onOpen}
        onChange={(next) => {
          setValue(next);
          onChange?.(next);
        }}
      />
      <button type="button">outside</button>
    </>
  );
}

const combobox = () => screen.getByRole("combobox", { name: /microphone/i });

describe("ListboxSelect", () => {
  it("shows the selected option's label while closed, with no list in the DOM", () => {
    render(<Harness />);
    expect(combobox()).toHaveTextContent("System default");
    expect(combobox()).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("opens on click and marks the current option as selected", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(combobox());

    expect(combobox()).toHaveAttribute("aria-expanded", "true");
    expect(screen.getAllByRole("option")).toHaveLength(3);
    expect(screen.getByRole("option", { name: "System default" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });

  it("picks an option by click, closes, and returns focus to the button", async () => {
    const user = userEvent.setup();
    const onChange = jest.fn();
    render(<Harness onChange={onChange} />);
    await user.click(combobox());
    await user.click(screen.getByRole("option", { name: "USB Condenser" }));

    expect(onChange).toHaveBeenCalledWith("b");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(combobox()).toHaveTextContent("USB Condenser");
    expect(combobox()).toHaveFocus();
  });

  it("works from the keyboard: arrows move, Enter picks", async () => {
    const user = userEvent.setup();
    const onChange = jest.fn();
    render(<Harness onChange={onChange} />);
    combobox().focus();

    await user.keyboard("{ArrowDown}"); // opens, highlight on the selected one
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    await user.keyboard("{ArrowDown}{ArrowDown}");
    expect(combobox()).toHaveAttribute(
      "aria-activedescendant",
      screen.getByRole("option", { name: "USB Condenser" }).id,
    );
    await user.keyboard("{Enter}");

    expect(onChange).toHaveBeenCalledWith("b");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("stops at the ends, and Home/End jump to them", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    combobox().focus();
    await user.keyboard("{ArrowDown}{End}");
    expect(combobox()).toHaveAttribute(
      "aria-activedescendant",
      screen.getByRole("option", { name: "USB Condenser" }).id,
    );
    await user.keyboard("{ArrowDown}");
    expect(combobox()).toHaveAttribute(
      "aria-activedescendant",
      screen.getByRole("option", { name: "USB Condenser" }).id,
    );
    await user.keyboard("{Home}");
    expect(combobox()).toHaveAttribute(
      "aria-activedescendant",
      screen.getByRole("option", { name: "System default" }).id,
    );
  });

  it("Escape closes without changing the value", async () => {
    const user = userEvent.setup();
    const onChange = jest.fn();
    render(<Harness onChange={onChange} />);
    combobox().focus();
    await user.keyboard("{ArrowDown}{ArrowDown}{Escape}");

    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(onChange).not.toHaveBeenCalled();
    expect(combobox()).toHaveFocus();
  });

  it("closes when you click elsewhere or Tab away", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(combobox());
    await user.click(screen.getByRole("button", { name: "outside" }));
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();

    await user.click(combobox());
    await user.tab();
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("tells the parent each time the list opens, by mouse or keyboard", async () => {
    const user = userEvent.setup();
    const onOpen = jest.fn();
    render(<Harness onOpen={onOpen} />);
    await user.click(combobox());
    await user.keyboard("{Escape}{ArrowDown}");
    expect(onOpen).toHaveBeenCalledTimes(2);
  });

  it("does not open when disabled", async () => {
    const user = userEvent.setup();
    render(<Harness disabled />);
    expect(combobox()).toBeDisabled();
    await user.click(combobox());
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });
});
