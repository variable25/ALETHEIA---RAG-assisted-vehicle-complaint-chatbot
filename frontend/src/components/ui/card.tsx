import * as React from "react";
import { cn } from "@/lib/utils";

const Card = React.forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(({ className, ...props }, ref) => (
  <div ref={ref} className={cn("rounded-tile border border-line bg-surface p-[18px]", className)} {...props} />
));
Card.displayName = "Card";

export { Card };
