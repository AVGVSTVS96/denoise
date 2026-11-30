// Raw files (DNG and other TIFF-based raws) start with a tiny thumbnail that browsers decode
// instead of the picture; the camera's full-size JPEG preview sits in a sub-image.
export async function rawPreview(file: Blob): Promise<Blob | undefined> {
  const head = new DataView(await file.slice(0, 8).arrayBuffer());
  const order = head.byteLength === 8 ? head.getUint16(0) : 0;

  if (order !== 0x4949 && order !== 0x4d4d) return;
  const little = order === 0x4949;

  if (head.getUint16(2, little) !== 42) return;
  const data = new DataView(await file.arrayBuffer());
  const u16 = (o: number) => data.getUint16(o, little);
  const u32 = (o: number) => data.getUint32(o, little);
  const value = (o: number) => (u16(o + 2) === 3 ? u16(o + 8) : u32(o + 8));
  let best: { offset: number; length: number } | undefined;
  const seen = new Set<number>();
  const queue = [u32(4)];

  while (queue.length) {
    const ifd = queue.pop()!;

    if (!ifd || seen.has(ifd) || ifd + 2 > data.byteLength) continue;
    seen.add(ifd);
    const count = u16(ifd);
    const tags = new Map<number, number>();

    for (let i = 0; i < count; i++) {
      const entry = ifd + 2 + i * 12;
      const tag = u16(entry);

      if (tag === 330) {
        const n = u32(entry + 4);
        const at = n === 1 ? entry + 8 : u32(entry + 8);

        for (let k = 0; k < n; k++) queue.push(u32(n === 1 ? at : at + 4 * k));
      } else tags.set(tag, value(entry));
    }

    queue.push(u32(ifd + 2 + count * 12));
    const offset = tags.get(513) ?? tags.get(273);
    const length = tags.get(514) ?? tags.get(279);
    const jpeg = tags.get(259) === 6 || tags.get(259) === 7;

    // NewSubfileType 1 marks a preview; type 0 is the raw sensor data, which browsers can't decode.
    if (offset && length && jpeg && tags.get(254) === 1 && length > (best?.length ?? 0)) best = { offset, length };
  }

  return best && file.slice(best.offset, best.offset + best.length, "image/jpeg");
}

type Field = { type: number; count: number; bytes: Uint8Array };

type Directory = Map<number, Field>;

export type LinearImage = {
  width: number;
  height: number;
  planes: Float32Array;
  top?: number;
  left?: number;
};

const SIZES = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];
const BYTE = 1;
const ASCII = 2;
const SHORT = 3;
const LONG = 4;
const RATIONAL = 5;
const CFA = 32803;
const LINEAR_RAW = 34892;
const WHITE = 65535;

const TAG = {
  subfile: 254,
  width: 256,
  height: 257,
  bits: 258,
  compression: 259,
  photometric: 262,
  make: 271,
  model: 272,
  stripOffsets: 273,
  samples: 277,
  rowsPerStrip: 278,
  stripBytes: 279,
  planar: 284,
  subDirectories: 330,
  exif: 34665,
  dngVersion: 50706,
  dngBackwardVersion: 50707,
  uniqueCameraModel: 50708,
  blackLevel: 50714,
  whiteLevel: 50717,
  cropOrigin: 50719,
  cropSize: 50720,
  colorMatrix1: 50721,
  activeArea: 50829,
};

const CAMERA = {
  make: 271,
  model: 272,
  orientation: 274,
  dateTime: 306,
  uniqueCameraModel: 50708,
  localizedCameraModel: 50709,
  defaultScale: 50718,
  colorMatrix1: 50721,
  colorMatrix2: 50722,
  cameraCalibration1: 50723,
  cameraCalibration2: 50724,
  analogBalance: 50727,
  asShotNeutral: 50728,
  asShotWhiteXY: 50729,
  baselineExposure: 50730,
  calibrationIlluminant1: 50778,
  calibrationIlluminant2: 50779,
  cameraCalibrationSignature: 50931,
  profileCalibrationSignature: 50932,
  asShotProfileName: 50934,
  profileName: 50936,
  profileHueSatMapDims: 50937,
  profileHueSatMapData1: 50938,
  profileHueSatMapData2: 50939,
  profileToneCurve: 50940,
  profileEmbedPolicy: 50941,
  profileCopyright: 50942,
  forwardMatrix1: 50964,
  forwardMatrix2: 50965,
  profileLookTableDims: 50981,
  profileLookTableData: 50982,
  profileHueSatMapEncoding: 51107,
  profileLookTableEncoding: 51108,
  baselineExposureOffset: 51109,
  defaultBlackRender: 51110,
};

const EXIF = {
  exposureTime: 33434,
  fNumber: 33437,
  iso: 34855,
  dateTimeOriginal: 36867,
  focalLength: 37386,
  lensModel: 42036,
};

const notDng = () => new Error("Only DNG files can be saved as DNG.");

const swapUnit = (type: number) => (type === RATIONAL || type === 10 ? 4 : SIZES[type]);

function directory(view: DataView, little: boolean, at: number): Directory {
  const fields: Directory = new Map();
  const count = view.getUint16(at, little);

  for (let i = 0; i < count; i++) {
    const entry = at + 2 + i * 12;
    const type = view.getUint16(entry + 2, little);
    const n = view.getUint32(entry + 4, little);
    const size = (SIZES[type] ?? 0) * n;
    const offset = size <= 4 ? entry + 8 : view.getUint32(entry + 8, little);

    if (!size || offset + size > view.byteLength) continue;
    const bytes = new Uint8Array(view.buffer, view.byteOffset + offset, size).slice();
    const unit = swapUnit(type);

    if (!little && unit > 1) for (let u = 0; u < size; u += unit) bytes.subarray(u, u + unit).reverse();
    fields.set(view.getUint16(entry, little), { type, count: n, bytes });
  }

  return fields;
}

function values(entry: Field | undefined): number[] {
  if (!entry) return [];
  const view = new DataView(entry.bytes.buffer, entry.bytes.byteOffset, entry.bytes.byteLength);

  return Array.from({ length: entry.count }, (_, i) => {
    const at = i * SIZES[entry.type];

    switch (entry.type) {
      case SHORT:
        return view.getUint16(at, true);
      case LONG:
      case 13:
        return view.getUint32(at, true);
      case RATIONAL:
        return view.getUint32(at, true) / view.getUint32(at + 4, true);
      case 6:
        return view.getInt8(at);
      case 8:
        return view.getInt16(at, true);
      case 9:
        return view.getInt32(at, true);
      case 10:
        return view.getInt32(at, true) / view.getInt32(at + 4, true);
      case 11:
        return view.getFloat32(at, true);
      case 12:
        return view.getFloat64(at, true);
      default:
        return view.getUint8(at);
    }
  });
}

function camera(source: ArrayBuffer) {
  const view = new DataView(source);
  const order = view.byteLength >= 8 ? view.getUint16(0) : 0;

  if (order !== 0x4949 && order !== 0x4d4d) throw notDng();
  const little = order === 0x4949;

  if (view.getUint16(2, little) !== 42) throw notDng();
  const seen = new Set<number>();
  const images: Directory[] = [];
  const queue = [view.getUint32(4, little)];

  while (queue.length) {
    const at = queue.shift()!;

    if (!at || seen.has(at) || at + 2 > view.byteLength) continue;
    seen.add(at);
    const found = directory(view, little, at);
    images.push(found);
    queue.push(
      ...values(found.get(TAG.subDirectories)),
      view.getUint32(at + 2 + view.getUint16(at, little) * 12, little),
    );
  }

  const main = images[0];
  const exifAt = values(main?.get(TAG.exif))[0];

  const raw = images.find(
    (d) => !values(d.get(TAG.subfile))[0] && [CFA, LINEAR_RAW].includes(values(d.get(TAG.photometric))[0]),
  );

  if (!main || !raw || !main.has(TAG.dngVersion)) throw notDng();

  return { main, raw, exif: exifAt && exifAt + 2 <= view.byteLength ? directory(view, little, exifAt) : undefined };
}

function field(type: number, numbers: number[]): Field {
  const size = SIZES[type];
  const bytes = new Uint8Array(size * numbers.length);
  const view = new DataView(bytes.buffer);

  numbers.forEach((v, i) => {
    if (type === SHORT) view.setUint16(i * size, v, true);
    else if (type === LONG) view.setUint32(i * size, v, true);
    else if (type === RATIONAL) {
      const denominator = Number.isInteger(v) ? 1 : 10_000;
      view.setUint32(i * size, Math.round(v * denominator), true);
      view.setUint32(i * size + 4, denominator, true);
    } else bytes[i] = v;
  });

  return { type, count: numbers.length, bytes };
}

const ascii = (text: string) => field(ASCII, [...new TextEncoder().encode(text), 0]);

const text = (f: Field | undefined) => (f ? new TextDecoder().decode(f.bytes).replace(/\0.*$/s, "").trim() : "");

const padded = (n: number) => n + (n & 1);

const extent = (d: Directory) =>
  2 + 12 * d.size + 4 + [...d.values()].reduce((sum, f) => sum + (f.bytes.length > 4 ? padded(f.bytes.length) : 0), 0);

function put(view: DataView, out: Uint8Array, at: number, d: Directory) {
  const sorted = [...d].toSorted(([a], [b]) => a - b);
  let spill = at + 2 + 12 * sorted.length + 4;
  view.setUint16(at, sorted.length, true);

  sorted.forEach(([tag, f], i) => {
    const entry = at + 2 + 12 * i;
    view.setUint16(entry, tag, true);
    view.setUint16(entry + 2, f.type, true);
    view.setUint32(entry + 4, f.count, true);

    if (f.bytes.length <= 4) out.set(f.bytes, entry + 8);
    else {
      view.setUint32(entry + 8, spill, true);
      out.set(f.bytes, spill);
      spill += padded(f.bytes.length);
    }
  });

  view.setUint32(at + 2 + 12 * sorted.length, 0, true);
}

function crop(raw: Directory, image: LinearImage) {
  const width = values(raw.get(TAG.width))[0];
  const height = values(raw.get(TAG.height))[0];
  const area = raw.has(TAG.activeArea) ? values(raw.get(TAG.activeArea)) : [0, 0, height, width];
  const origin = raw.has(TAG.cropOrigin) ? values(raw.get(TAG.cropOrigin)) : [0, 0];
  const size = raw.has(TAG.cropSize) ? values(raw.get(TAG.cropSize)) : [area[3] - area[1], area[2] - area[0]];
  const x = area[1] + origin[0] - (image.left ?? area[1]);
  const y = area[0] + origin[1] - (image.top ?? area[0]);
  const left = Math.max(0, x);
  const top = Math.max(0, y);
  const right = Math.min(image.width, x + size[0]);
  const bottom = Math.min(image.height, y + size[1]);

  if (right <= left || bottom <= top) throw new Error("The picture lies outside the camera's crop.");

  return { origin: [left, top], size: [right - left, bottom - top] };
}

const level = (v: number) => (v > 0 ? (v < 1 ? Math.round(v * WHITE) : WHITE) : 0);

export function linearDng(source: ArrayBuffer, image: LinearImage): Uint8Array<ArrayBuffer> {
  const { width, height, planes } = image;
  const pixels = width * height;

  if (!Number.isInteger(width) || !Number.isInteger(height) || pixels <= 0 || planes.length !== 3 * pixels)
    throw new Error(`Expected ${width} x ${height} x 3 samples, got ${planes.length}.`);

  if (6 * pixels > 0xffff_ffff) throw new Error("The picture is too large for one DNG strip.");
  const { main, raw, exif } = camera(source);

  if (!raw.has(TAG.colorMatrix1) && !main.has(TAG.colorMatrix1))
    throw new Error("This DNG has no colour matrix to describe its colours.");
  const tags: Directory = new Map();
  const exifTags: Directory = new Map();

  for (const tag of Object.values(CAMERA)) {
    const found = raw.get(tag) ?? main.get(tag);

    if (found) tags.set(tag, found);
  }

  for (const tag of Object.values(EXIF)) {
    const found = exif?.get(tag) ?? main.get(tag);

    if (found) exifTags.set(tag, found);
  }

  if (!tags.has(TAG.uniqueCameraModel))
    tags.set(
      TAG.uniqueCameraModel,
      ascii([text(main.get(TAG.make)), text(main.get(TAG.model))].filter(Boolean).join(" ") || "Unknown camera"),
    );
  const { origin, size } = crop(raw, image);
  tags.set(TAG.subfile, field(LONG, [0]));
  tags.set(TAG.width, field(LONG, [width]));
  tags.set(TAG.height, field(LONG, [height]));
  tags.set(TAG.bits, field(SHORT, [16, 16, 16]));
  tags.set(TAG.compression, field(SHORT, [1]));
  tags.set(TAG.photometric, field(SHORT, [LINEAR_RAW]));
  tags.set(TAG.stripOffsets, field(LONG, [0]));
  tags.set(TAG.samples, field(SHORT, [3]));
  tags.set(TAG.rowsPerStrip, field(LONG, [height]));
  tags.set(TAG.stripBytes, field(LONG, [6 * pixels]));
  tags.set(TAG.planar, field(SHORT, [1]));
  tags.set(TAG.dngVersion, field(BYTE, [1, 4, 0, 0]));
  tags.set(TAG.dngBackwardVersion, field(BYTE, [1, 2, 0, 0]));
  tags.set(TAG.blackLevel, field(LONG, [0, 0, 0]));
  tags.set(TAG.whiteLevel, field(LONG, [WHITE, WHITE, WHITE]));
  tags.set(TAG.cropOrigin, field(RATIONAL, origin));
  tags.set(TAG.cropSize, field(RATIONAL, size));

  if (exifTags.size) tags.set(TAG.exif, field(LONG, [0]));
  const exifAt = 8 + extent(tags);
  const pixelsAt = exifAt + (exifTags.size ? extent(exifTags) : 0);

  if (exifTags.size) tags.set(TAG.exif, field(LONG, [exifAt]));
  tags.set(TAG.stripOffsets, field(LONG, [pixelsAt]));
  const out = new Uint8Array(pixelsAt + 6 * pixels);
  const view = new DataView(out.buffer);
  view.setUint16(0, 0x4949);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);
  put(view, out, 8, tags);

  if (exifTags.size) put(view, out, exifAt, exifTags);

  for (let i = 0; i < pixels; i++) {
    const at = pixelsAt + 6 * i;
    view.setUint16(at, level(planes[i]), true);
    view.setUint16(at + 2, level(planes[pixels + i]), true);
    view.setUint16(at + 4, level(planes[2 * pixels + i]), true);
  }

  return out;
}
