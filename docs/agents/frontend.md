# Frontend tooling

- Bun is the package manager and the runtime: `frontend/bun.lock` is the only lockfile.
- `frontend/bunfig.toml` makes `bun run` start the scripts' node tools on Bun instead of Node, and holds the `bun fmt` settings.
- `bun fmt` and `bun check` replace Prettier and `tsc`; `typescript` stays only because `typescript-eslint` needs it.
- `src/api/client.ts` is the only code that calls the backend. `src/features/<feature>/` (`scenes`, `upload`, `jobs`, `viewer`) holds a screen with its hooks and helpers, and a feature never imports another one; what two of them need goes to `src/shared/`. `src/App.tsx` chooses the screen.
- `SceneViewer` only lays the viewer out: loading is in `useSceneData`, asking a Query in `useSceneQuery`.
- `useSceneData` aborts its requests on cleanup: StrictMode runs effects twice in `bun dev`, and without the abort the whole point cloud downloads twice.
