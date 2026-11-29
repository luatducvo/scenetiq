export interface PreparedPhoto {
  id: string
  file: File
  thumbUrl: string
  originalBytes: number
  width: number
  height: number
}

export interface PrepareOptions {
  maxSide: number
  quality: number
}

export interface PrepareResult {
  photos: PreparedPhoto[]
  failed: string[]
}

const THUMB_SIDE = 160
const THUMB_QUALITY = 0.7
const CONCURRENCY = 3

export function fitWithin(width: number, height: number, maxSide: number): [number, number] {
  const scale = Math.min(1, maxSide / Math.max(width, height))
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))]
}

function encode(
  bitmap: ImageBitmap,
  width: number,
  height: number,
  quality: number,
): Promise<Blob> {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) return Promise.reject(new Error('no 2D canvas'))
  ctx.fillStyle = '#fff'
  ctx.fillRect(0, 0, width, height)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(bitmap, 0, 0, width, height)
  return new Promise((resolve, reject) =>
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('JPEG encoding failed'))),
      'image/jpeg',
      quality,
    ),
  )
}

function jpegName(name: string): string {
  const dot = name.lastIndexOf('.')
  return `${dot > 0 ? name.slice(0, dot) : name}.jpg`
}

export async function preparePhoto(file: File, opts: PrepareOptions): Promise<PreparedPhoto> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  try {
    const [width, height] = fitWithin(bitmap.width, bitmap.height, opts.maxSide)
    const [thumbW, thumbH] = fitWithin(bitmap.width, bitmap.height, THUMB_SIDE)
    const [full, thumb] = await Promise.all([
      encode(bitmap, width, height, opts.quality),
      encode(bitmap, thumbW, thumbH, THUMB_QUALITY),
    ])
    return {
      id: crypto.randomUUID(),
      file: new File([full], jpegName(file.name), { type: 'image/jpeg' }),
      thumbUrl: URL.createObjectURL(thumb),
      originalBytes: file.size,
      width,
      height,
    }
  } finally {
    bitmap.close()
  }
}

export async function preparePhotos(
  files: File[],
  opts: PrepareOptions,
  onProgress?: (done: number, total: number) => void,
): Promise<PrepareResult> {
  const results: (PreparedPhoto | null)[] = new Array(files.length).fill(null)
  const failed: string[] = []
  let next = 0
  let done = 0

  async function worker(): Promise<void> {
    while (next < files.length) {
      const index = next++
      try {
        results[index] = await preparePhoto(files[index], opts)
      } catch {
        failed.push(files[index].name)
      }
      done += 1
      onProgress?.(done, files.length)
    }
  }

  await Promise.all(Array.from({ length: Math.min(CONCURRENCY, files.length) }, () => worker()))
  return { photos: results.filter((p): p is PreparedPhoto => p !== null), failed }
}

export function releasePhoto(photo: PreparedPhoto): void {
  URL.revokeObjectURL(photo.thumbUrl)
}

export function formatBytes(bytes: number): string {
  return bytes < 1e6 ? `${Math.round(bytes / 1e3)} KB` : `${(bytes / 1e6).toFixed(1)} MB`
}
