/// <reference types="vite/client" />

// Vite's typed env. Add custom vars here as `import.meta.env.VITE_*`
// so the rest of the codebase can read them with full type-safety.

interface ImportMetaEnv {
  readonly VITE_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
