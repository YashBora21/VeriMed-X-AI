// Scroll choreography helpers:
// - Adds "js" to <html> ONLY when prefers-reduced-motion !== "reduce"
// - Reveals observed elements via a single IntersectionObserver
// - Hero nodes reveal on requestAnimationFrame (never observed)

import { useEffect } from "react";

export function useScrollReveal(deps: unknown[] = []) {
  useEffect(() => {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      document.documentElement.classList.remove("js");
      return;
    }

    document.documentElement.classList.add("js");

    // Hero elements already in viewport reveal via rAF, never IntersectionObserver
    const rafId = window.requestAnimationFrame(() => {
      document.querySelectorAll<HTMLElement>(".hero-reveal").forEach((el) => {
        el.classList.add("in");
      });
    });

    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("in");
            io.unobserve(entry.target);
          }
        }
      },
      { rootMargin: "0px 0px -12% 0px", threshold: 0.08 },
    );

    document.querySelectorAll<HTMLElement>(".reveal").forEach((el) => {
      if (!el.classList.contains("in")) {
        io.observe(el);
      }
    });

    return () => {
      window.cancelAnimationFrame(rafId);
      io.disconnect();
    };
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps
}
