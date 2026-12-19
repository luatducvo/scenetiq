import type { BackendConfig } from '../api/client'

export const backendConfig: BackendConfig = {
  url: (import.meta.env.VITE_BACKEND_URL ?? '').trim(),
  token: (import.meta.env.VITE_BACKEND_TOKEN ?? '').trim(),
}
