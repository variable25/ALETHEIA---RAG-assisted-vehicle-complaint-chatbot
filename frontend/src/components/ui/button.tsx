import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import * as React from "react";
import { cn } from "@/lib/utils";

// shadcn/ui Button with the Direction D variants (ink = primary, oxblood = brand/send, outline = secondary pill).
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap text-sm font-semibold transition-colors disabled:pointer-events-none disabled:opacity-40",
  {
    variants: {
      variant: {
        ink: "rounded-xl bg-ink text-surface hover:opacity-90",
        oxblood: "rounded-xl bg-oxblood text-surface hover:opacity-90",
        outline: "rounded-full border border-line bg-surface text-[13px] font-medium text-cocoa hover:bg-sand",
        ghost: "rounded-lg text-slate hover:bg-sand",
        link: "font-medium text-terracotta underline",
      },
      size: { default: "px-4 py-2", sm: "px-3 py-1 text-[12px]", pill: "px-3 py-1.5", icon: "h-[34px] w-[34px] rounded-full p-0" },
    },
    defaultVariants: { variant: "ink", size: "default" },
  },
);

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(({ className, variant, size, asChild = false, type, ...props }, ref) => {
  const Comp = asChild ? Slot : "button";
  return <Comp ref={ref} type={asChild ? undefined : (type ?? "button")} className={cn(buttonVariants({ variant, size }), className)} {...props} />;
});
Button.displayName = "Button";

export { Button, buttonVariants };
