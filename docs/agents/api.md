# API contract

- `frontend/openapi.json` and `frontend/src/api-schema.ts` are generated and committed, so the frontend builds without the backend. After changing a route or its request or response models, regenerate both (the command in `CLAUDE.md`); never edit them by hand.
- Every JSON route returns a Pydantic model, so the schema names its shape.
- The export builds the app with a placeholder token and never starts it: constructing the model classes must stay free, since models load on first use.
- The tunnel to the GPU runtime is slow, so a reply holds only what the viewer uses and is compressed: `GZipMiddleware` covers JSON, and `/scenes/{id}/viewer-cloud` sends a file stored as gzip with `Content-Encoding: gzip`, which the browser unpacks.
