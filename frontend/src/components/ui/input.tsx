import * as React from "react";
import { cn } from "@/lib/utils";

const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(({ className, type, ...props }, ref) => (
  <input ref={ref} type={type} className={cn("w-full rounded-[14px] border border-line bg-surface px-3 py-2.5 text-[15px] placeholder:text-muted", className)} {...props} />
));
Input.displayName = "Input";

export { Input };
