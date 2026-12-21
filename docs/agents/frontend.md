# Frontend tooling

- Bun is the package manager and the runtime: `frontend/bun.lock` is the only lockfile.
- `frontend/bunfig.toml` makes `bun run` start the scripts' node tools on Bun instead of Node, and holds the `bun fmt` settings.
- `bun fmt` and `bun check` replace Prettier and `tsc`; `typescript` stays only because `typescript-eslint` needs it.
- `src/api/client.ts` is the only code that calls the backend. `src/features/<feature>/` (`scenes`, `upload`, `jobs`, `viewer`) holds a screen with its hooks and helpers, and a feature never imports another one; what two of them need goes to `src/shared/`. `src/App.tsx` chooses the screen.
- `SceneViewer` only lays the viewer out: loading is in `useSceneData`, asking a Query in `useSceneQuery`.
- `JobProgress` shows one step per `Stage`, in the same order, each with a short English label, its time and a three.js preview of its input and output (`previewScenes.ts`): the API schema names every `Stage`, so after a change to `Stage` in `domain/job.py` and `generate:api` the typecheck fails until `createPreviewScenes` covers it; add its step to `PIPELINE_STEPS` too.
- The previews show a built-in sample room (`sampleRoom.ts`), not the user's Scene: the API sends nothing a Stage makes before the job ends. One renderer draws all of them and copies each to its own 2D canvas, since browsers limit the WebGL contexts of a page.
- `useSceneData` aborts its requests on cleanup: StrictMode runs effects twice in `bun dev`, and without the abort the whole point cloud downloads twice.
