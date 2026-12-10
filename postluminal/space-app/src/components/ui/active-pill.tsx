// Adapted from Aceternity UI "Animated Tabs": https://ui.aceternity.com/components/tabs
// Source: https://ui.aceternity.com/registry/tabs.json (components/ui/tabs.tsx)
// Licence: Aceternity UI's stated terms, "free to use in unlimited personal and commercial projects. Reselling or
// redistributing the components as a competing library is not permitted." https://ui.aceternity.com/licence
// Changes: only the shared-layout highlight that slides between tabs is kept; the stacked content cards are gone.
import { motion } from "motion/react";

/** The highlight behind the active item of one group. Render it inside the active item only; `group` must be the
 * same for every item of a group and differ between groups on the page. */
export function ActivePill({ group }: { group: string }) {
  return (
    <motion.span
      layoutId={`active-pill-${group}`}
      transition={{ type: "spring", bounce: 0.15, duration: 0.4 }}
      className="absolute inset-0 rounded-lg bg-paper-lo"
      aria-hidden="true"
    />
  );
}
