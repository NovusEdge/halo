// Stands in, at build time, for the catalogues the diff library can load on demand: every Shiki language and
// theme, the WebAssembly regex engine and a second highlighter. ChangesPane registers the one language and the
// one theme it uses, so none of these is ever requested; see vite.config.ts.
export const bundledLanguages = {};
export const bundledThemes = {};
export default {};
