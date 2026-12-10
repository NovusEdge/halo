// Adapted from Magic UI "Number Ticker": https://magicui.design/docs/components/number-ticker
// Source: https://github.com/magicuidesign/magicui/blob/main/apps/www/registry/magicui/number-ticker.tsx
// Licence: MIT, Copyright (c) Magic UI. Full text in THIRD_PARTY_COMPONENTS.txt.
// Changes: a suffix, the final value kept in the layout so the row does not shift while it counts, and no
// counting under prefers-reduced-motion, and never a "-0".
import { useInView, useMotionValue, useReducedMotion, useSpring } from "motion/react";
import { useEffect, useRef, type ComponentPropsWithoutRef } from "react";

interface NumberTickerProps extends ComponentPropsWithoutRef<"span"> {
  value: number;
  startValue?: number;
  delay?: number;
  decimalPlaces?: number;
  suffix?: string;
}

export function NumberTicker({ value, startValue = 0, delay = 0, decimalPlaces = 0, suffix = "", className = "", ...props }: NumberTickerProps) {
  const ref = useRef<HTMLSpanElement>(null);
  const reducedMotion = useReducedMotion();
  const motionValue = useMotionValue(startValue);
  const springValue = useSpring(motionValue, { damping: 60, stiffness: 100 });
  const isInView = useInView(ref, { once: true, margin: "0px" });
  const format = (number: number) => `${number.toFixed(decimalPlaces)}${suffix}`;

  useEffect(() => {
    if (!isInView || reducedMotion) return undefined;
    const timer = setTimeout(() => motionValue.set(value), delay * 1000);
    return () => clearTimeout(timer);
  }, [motionValue, isInView, delay, value, reducedMotion]);

  useEffect(
    () =>
      springValue.on("change", (latest) => {
        // The spring can start a hair below zero, which toFixed prints as "-0".
        if (ref.current) ref.current.textContent = `${Math.max(latest, 0).toFixed(decimalPlaces)}${suffix}`;
      }),
    [springValue, decimalPlaces, suffix],
  );

  return (
    <span className={`inline-grid tabular-nums ${className}`} aria-label={format(value)} role="img" {...props}>
      <span className="invisible col-start-1 row-start-1" aria-hidden="true">
        {format(value)}
      </span>
      <span ref={ref} className="col-start-1 row-start-1 text-right" aria-hidden="true">
        {format(reducedMotion ? value : startValue)}
      </span>
    </span>
  );
}
