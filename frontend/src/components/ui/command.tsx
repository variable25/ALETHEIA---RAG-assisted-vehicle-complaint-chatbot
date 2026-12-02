"use client";

import { Command as CommandPrimitive } from "cmdk";
import * as React from "react";
import { cn } from "@/lib/utils";

const Command = React.forwardRef<React.ElementRef<typeof CommandPrimitive>, React.ComponentPropsWithoutRef<typeof CommandPrimitive>>(
  ({ className, ...props }, ref) => <CommandPrimitive ref={ref} className={cn("flex w-full flex-col overflow-hidden rounded-lg bg-surface", className)} {...props} />,
);
Command.displayName = "Command";

const CommandInput = React.forwardRef<React.ElementRef<typeof CommandPrimitive.Input>, React.ComponentPropsWithoutRef<typeof CommandPrimitive.Input>>(
  ({ className, ...props }, ref) => (
    <CommandPrimitive.Input ref={ref} className={cn("w-full rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px] outline-none placeholder:text-muted", className)} {...props} />
  ),
);
CommandInput.displayName = "CommandInput";

const CommandList = React.forwardRef<React.ElementRef<typeof CommandPrimitive.List>, React.ComponentPropsWithoutRef<typeof CommandPrimitive.List>>(
  ({ className, ...props }, ref) => <CommandPrimitive.List ref={ref} className={cn("mt-1 max-h-40 overflow-y-auto", className)} {...props} />,
);
CommandList.displayName = "CommandList";

const CommandEmpty = CommandPrimitive.Empty;

const CommandItem = React.forwardRef<React.ElementRef<typeof CommandPrimitive.Item>, React.ComponentPropsWithoutRef<typeof CommandPrimitive.Item>>(
  ({ className, ...props }, ref) => (
    <CommandPrimitive.Item
      ref={ref}
      className={cn("flex cursor-pointer items-center justify-between rounded-md px-2 py-1 text-[13px] data-[selected=true]:bg-sand", className)}
      {...props}
    />
  ),
);
CommandItem.displayName = "CommandItem";

export { Command, CommandEmpty, CommandInput, CommandItem, CommandList };
