"use client";

import { useEffect, useId, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { cn } from "./cn";

export type ListboxOption = { value: string; label: string };

type ListboxSelectProps = {
  label: string;
  options: ListboxOption[];
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
  // Called every time the list opens, e.g. to fetch options lazily.
  onOpen?: () => void;
};

// A <select> replacement whose open list we draw ourselves. The browser's own
// popup can't be styled, which is the only reason this exists. It follows the
// ARIA "select-only combobox" pattern: focus never leaves the button, and
// aria-activedescendant tells screen readers which option is highlighted.
export function ListboxSelect({
  label,
  options,
  value,
  onChange,
  disabled,
  onOpen,
}: ListboxSelectProps) {
  const baseId = useId();
  const labelId = `${baseId}-label`;
  const listId = `${baseId}-list`;
  const optionId = (index: number) => `${baseId}-opt-${index}`;

  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);

  const selectedIndex = Math.max(
    0,
    options.findIndex((option) => option.value === value),
  );
  const selected = options[selectedIndex];

  function openList() {
    setActive(selectedIndex);
    setOpen(true);
    onOpen?.();
  }

  function choose(index: number) {
    const option = options[index];
    if (option) {
      onChange(option.value);
    }
    setOpen(false);
    buttonRef.current?.focus();
  }

  // Clicking anywhere else closes the list.
  useEffect(() => {
    if (!open) {
      return;
    }
    function onPointerDown(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  // Keep the highlighted row visible when the list scrolls.
  useEffect(() => {
    if (open) {
      document.getElementById(optionId(active))?.scrollIntoView?.({ block: "nearest" });
    }
    // optionId only depends on baseId, which never changes.
  }, [open, active]);

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    const last = options.length - 1;
    switch (event.key) {
      case "ArrowDown":
      case "ArrowUp": {
        event.preventDefault();
        if (!open) {
          openList();
          return;
        }
        const step = event.key === "ArrowDown" ? 1 : -1;
        setActive((current) => Math.min(last, Math.max(0, current + step)));
        return;
      }
      case "Home":
      case "End":
        if (open) {
          event.preventDefault();
          setActive(event.key === "Home" ? 0 : last);
        }
        return;
      case "Enter":
      case " ":
        event.preventDefault();
        if (open) {
          choose(active);
        } else {
          openList();
        }
        return;
      case "Escape":
        if (open) {
          event.preventDefault();
          setOpen(false);
        }
        return;
      default: {
        // Type a letter to jump to the next option starting with it.
        if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
          const letter = event.key.toLowerCase();
          const from = open ? active : selectedIndex;
          const ordered = [...options.keys()];
          const next = [...ordered.slice(from + 1), ...ordered.slice(0, from + 1)].find((i) =>
            options[i]?.label.toLowerCase().startsWith(letter),
          );
          if (next !== undefined) {
            if (open) {
              setActive(next);
            } else {
              onChange(options[next]!.value);
            }
          }
        }
      }
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <span
        id={labelId}
        className="text-muted-foreground font-mono text-[11px] tracking-widest uppercase"
      >
        {label}
      </span>
      <div ref={rootRef} className="relative">
        <button
          ref={buttonRef}
          type="button"
          role="combobox"
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={listId}
          aria-labelledby={labelId}
          aria-activedescendant={open ? optionId(active) : undefined}
          disabled={disabled}
          onClick={() => (open ? setOpen(false) : openList())}
          onKeyDown={onKeyDown}
          onBlur={() => setOpen(false)}
          className={cn(
            "border-border bg-background text-foreground w-full cursor-pointer truncate rounded-[var(--radius)] border py-2 pr-9 pl-3 text-left text-sm transition-colors",
            "hover:border-border-strong focus-visible:ring-primary focus-visible:ring-2 focus-visible:outline-none",
            "disabled:cursor-not-allowed disabled:opacity-60",
            open && "border-primary/60",
          )}
        >
          {selected?.label}
        </button>
        <svg
          aria-hidden="true"
          viewBox="0 0 20 20"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
          className={cn(
            "text-muted-foreground pointer-events-none absolute top-1/2 right-3 h-4 w-4 -translate-y-1/2",
            open && "rotate-180",
          )}
        >
          <path d="m5 8 5 5 5-5" />
        </svg>
        {open ? (
          <ul
            id={listId}
            role="listbox"
            aria-labelledby={labelId}
            // Keep focus on the button while the mouse is used inside the list.
            onMouseDown={(event) => event.preventDefault()}
            className="border-border bg-card absolute z-20 mt-1 max-h-60 w-full overflow-auto rounded-[var(--radius)] border p-1 shadow-lg shadow-black/40"
          >
            {options.map((option, index) => {
              const isSelected = index === selectedIndex;
              return (
                <li
                  key={option.value}
                  id={optionId(index)}
                  role="option"
                  aria-selected={isSelected}
                  onClick={() => choose(index)}
                  onMouseMove={() => setActive(index)}
                  className={cn(
                    "flex cursor-pointer items-center justify-between gap-2 rounded-[calc(var(--radius)-2px)] px-3 py-2 text-sm",
                    index === active
                      ? "bg-primary/14 text-foreground"
                      : "text-secondary-foreground",
                    isSelected && "text-foreground",
                  )}
                >
                  <span className="truncate">{option.label}</span>
                  {isSelected ? (
                    <svg
                      aria-hidden="true"
                      viewBox="0 0 20 20"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className="text-primary h-4 w-4 shrink-0"
                    >
                      <path d="m4 10 4 4 8-8" />
                    </svg>
                  ) : null}
                </li>
              );
            })}
          </ul>
        ) : null}
      </div>
    </div>
  );
}
