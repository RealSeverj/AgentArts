import { computed, nextTick, ref, watch } from "vue";

export const THEME_SEEDS = [
  { id: "sage", label: "鼠尾草", swatch: "var(--swatch-sage)" },
  { id: "slate", label: "雾霾蓝", swatch: "var(--swatch-slate)" },
  { id: "ink", label: "墨黑", swatch: "var(--swatch-ink)" },
  { id: "clay", label: "暖陶", swatch: "var(--swatch-clay)" },
];

const STORAGE_SEED_KEY = "retina-seed";
const STORAGE_SCHEME_KEY = "retina-scheme";

const validSeeds = new Set(THEME_SEEDS.map((s) => s.id));
const validSchemes = new Set(["system", "light", "dark"]);

function readInitialSeed() {
  try {
    const saved = localStorage.getItem(STORAGE_SEED_KEY);
    if (saved && validSeeds.has(saved)) return saved;
  } catch {
    // ignore storage restriction
  }
  return "sage";
}

function readInitialScheme() {
  try {
    const saved = localStorage.getItem(STORAGE_SCHEME_KEY);
    if (saved && validSchemes.has(saved)) return saved;
    // Migrate legacy doctor night preference if present
    if (localStorage.getItem("retina_doctor_night") === "1") return "dark";
  } catch {
    // ignore storage restriction
  }
  return "system";
}

const seed = ref(readInitialSeed());
const colorScheme = ref(readInitialScheme());

const systemPrefersDark = ref(
  typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
);

const resolvedScheme = computed(() => {
  if (colorScheme.value === "system") {
    return systemPrefersDark.value ? "dark" : "light";
  }
  return colorScheme.value;
});

const isDark = computed(() => resolvedScheme.value === "dark");

function applySeed(value) {
  if (typeof document !== "undefined") {
    document.documentElement.dataset.seed = value;
  }
}

function applyColorScheme(mode) {
  if (typeof document === "undefined") return;
  const metaContent = mode === "system" ? "light dark" : mode;
  let meta = document.querySelector('meta[name="color-scheme"]');
  if (!meta) {
    meta = document.createElement("meta");
    meta.name = "color-scheme";
    document.head.appendChild(meta);
  }
  meta.content = metaContent;
}

function resolveOrigin(trigger) {
  if (typeof window === "undefined") return { x: 0, y: 0 };
  if (trigger && "clientX" in trigger) {
    if (trigger.clientX !== 0 || trigger.clientY !== 0) {
      return { x: trigger.clientX, y: trigger.clientY };
    }
    if (trigger.currentTarget instanceof HTMLElement) {
      const rect = trigger.currentTarget.getBoundingClientRect();
      return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
    }
  } else if (trigger && typeof trigger.x === "number" && typeof trigger.y === "number") {
    return { x: trigger.x, y: trigger.y };
  }
  return { x: window.innerWidth - 64, y: 36 };
}

let activeTransition = null;

export function runThemeViewTransition(mutate, trigger) {
  if (typeof document === "undefined" || typeof window === "undefined") {
    mutate();
    return;
  }

  const prefersReduced =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const startVT = document.startViewTransition;
  if (prefersReduced || typeof startVT !== "function") {
    mutate();
    return;
  }

  activeTransition?.skipTransition?.();

  const { x, y } = resolveOrigin(trigger);
  const maxRadius = Math.hypot(
    Math.max(x, window.innerWidth - x),
    Math.max(y, window.innerHeight - y)
  );

  const root = document.documentElement;
  root.style.setProperty("--vt-x", `${Math.round(x)}px`);
  root.style.setProperty("--vt-y", `${Math.round(y)}px`);
  root.style.setProperty("--vt-r", `${Math.ceil(maxRadius)}px`);
  root.dataset.themeTransitioning = "true";

  const transition = startVT.call(document, async () => {
    mutate();
    await nextTick();
  });
  activeTransition = transition;

  transition.finished.catch(() => {}).finally(() => {
    if (activeTransition === transition) {
      activeTransition = null;
      delete root.dataset.themeTransitioning;
    }
  });
}

function setSeed(next, trigger) {
  if (next === seed.value || !validSeeds.has(next)) return;
  runThemeViewTransition(() => {
    seed.value = next;
    applySeed(next);
  }, trigger);
}

function setColorScheme(next, trigger) {
  if (next === colorScheme.value || !validSchemes.has(next)) return;
  runThemeViewTransition(() => {
    colorScheme.value = next;
    applyColorScheme(next);
  }, trigger);
}

function toggleNightMode(trigger) {
  const target = isDark.value ? "light" : "dark";
  setColorScheme(target, trigger);
}

applySeed(seed.value);
applyColorScheme(colorScheme.value);

if (typeof window !== "undefined") {
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", (event) => {
      systemPrefersDark.value = event.matches;
    });
  }

  window.addEventListener("storage", (event) => {
    if (event.key === STORAGE_SCHEME_KEY) {
      const next = event.newValue && validSchemes.has(event.newValue) ? event.newValue : "system";
      if (next !== colorScheme.value) {
        colorScheme.value = next;
        applyColorScheme(next);
      }
    } else if (event.key === STORAGE_SEED_KEY) {
      const next = event.newValue && validSeeds.has(event.newValue) ? event.newValue : "sage";
      if (next !== seed.value) {
        seed.value = next;
        applySeed(next);
      }
    }
  });
}

watch(seed, (next) => {
  applySeed(next);
  try {
    localStorage.setItem(STORAGE_SEED_KEY, next);
  } catch {
    // ignore
  }
});

watch(colorScheme, (next) => {
  applyColorScheme(next);
  try {
    if (next === "system") {
      localStorage.removeItem(STORAGE_SCHEME_KEY);
    } else {
      localStorage.setItem(STORAGE_SCHEME_KEY, next);
    }
    localStorage.setItem("retina_doctor_night", next === "dark" ? "1" : "0");
  } catch {
    // ignore
  }
});

export function useTheme() {
  return {
    seed,
    seeds: THEME_SEEDS,
    setSeed,
    colorScheme,
    resolvedScheme,
    isDark,
    systemPrefersDark,
    setColorScheme,
    toggleNightMode,
  };
}
