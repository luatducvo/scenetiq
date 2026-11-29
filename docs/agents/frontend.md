# Frontend tooling

- Bun is the package manager and the runtime: `frontend/bun.lock` is the only lockfile.
- `frontend/bunfig.toml` makes `bun run` start the scripts' node tools on Bun instead of Node, and holds the `bun fmt` settings.
- `bun fmt` and `bun check` replace Prettier and `tsc`; `typescript` stays only because `typescript-eslint` needs it.
