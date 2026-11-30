import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { linearDng, type LinearImage } from "./dng.ts";

type Entry = { tag: number; type: number; values: number[]; offset: number };

type Ifd = { at: number; entries: Entry[]; tags: Map<number, number[]>; next: number };

type Spec = [tag: number, type: number, values: number[]];

const SIZES = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];
const ASCII = 2;

const ascii = (text: string) => [...new TextEncoder().encode(text), 0];

const byTag = (entries: Entry[]) => new Map(entries.map((e) => [e.tag, e.values]));

function readIfd(bytes: Uint8Array, at: number): Ifd {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const little = view.getUint16(0) === 0x4949;
  const count = view.getUint16(at, little);

  const entries = Array.from({ length: count }, (__, i) => {
    const entry = at + 2 + 12 * i;
    const type = view.getUint16(entry + 2, little);
    const n = view.getUint32(entry + 4, little);
    const offset = SIZES[type] * n <= 4 ? entry + 8 : view.getUint32(entry + 8, little);

    const values = Array.from({ length: n }, (_, k) => {
      const p = offset + k * SIZES[type];

      switch (type) {
        case 3:
          return view.getUint16(p, little);
        case 4:
          return view.getUint32(p, little);
        case 5:
          return view.getUint32(p, little) / view.getUint32(p + 4, little);
        case 10:
          return view.getInt32(p, little) / view.getInt32(p + 4, little);
        default:
          return view.getUint8(p);
      }
    });

    return { tag: view.getUint16(entry, little), type, values, offset };
  });

  return { at, entries, tags: byTag(entries), next: view.getUint32(at + 2 + 12 * count, little) };
}

function encoded(little: boolean, [, type, values]: Spec) {
  const out = new DataView(new ArrayBuffer(SIZES[type] * values.length));

  values.forEach((v, i) => {
    const p = i * SIZES[type];

    if (type === 3) out.setUint16(p, v, little);
    else if (type === 4) out.setUint32(p, v, little);
    else if (type === 5 || type === 10) {
      out.setInt32(p, Math.round(v * 1_000_000), little);
      out.setInt32(p + 4, 1_000_000, little);
    } else out.setUint8(p, v);
  });

  return new Uint8Array(out.buffer);
}

function encodeTiff(little: boolean, layout: (starts: number[]) => Spec[][]) {
  const sizes = layout([]).map((specs) =>
    specs.reduce((sum, spec) => {
      const n = encoded(little, spec).length;

      return sum + 12 + (n > 4 ? n + (n & 1) : 0);
    }, 6),
  );

  const starts = sizes.map((_, i) => 8 + sizes.slice(0, i).reduce((a, b) => a + b, 0));
  const out = new Uint8Array(starts.at(-1)! + sizes.at(-1)!);
  const view = new DataView(out.buffer);
  view.setUint16(0, little ? 0x4949 : 0x4d4d);
  view.setUint16(2, 42, little);
  view.setUint32(4, 8, little);

  layout(starts).forEach((specs, k) => {
    const at = starts[k];
    let spill = at + 2 + 12 * specs.length + 4;
    view.setUint16(at, specs.length, little);

    specs
      .toSorted(([a], [b]) => a - b)
      .forEach((spec, i) => {
        const entry = at + 2 + 12 * i;
        const bytes = encoded(little, spec);
        view.setUint16(entry, spec[0], little);
        view.setUint16(entry + 2, spec[1], little);
        view.setUint32(entry + 4, spec[2].length, little);

        if (bytes.length <= 4) out.set(bytes, entry + 8);
        else {
          view.setUint32(entry + 8, spill, little);
          out.set(bytes, spill);
          spill += bytes.length + (bytes.length & 1);
        }
      });
  });

  return out.buffer;
}

const COLOR_MATRIX = [0.6, -0.1, -0.05, -0.4, 1.2, 0.2, -0.08, 0.15, 0.55];
const FORWARD = [0.7, 0.2, 0.05, 0.25, 0.8, -0.05, 0.01, -0.2, 1.0];

const COPIED: Spec[] = [
  [271, ASCII, ascii("RICOH IMAGING COMPANY, LTD.")],
  [272, ASCII, ascii("RICOH GR IIIx")],
  [274, 3, [6]],
  [50708, ASCII, ascii("RICOH GR IIIx")],
  [50721, 10, COLOR_MATRIX],
  [50722, 10, COLOR_MATRIX.map((v) => v / 2)],
  [50723, 10, [1, 0, 0, 0, 1, 0, 0, 0, 1]],
  [50727, 5, [1, 1, 1]],
  [50728, 5, [0.5, 1, 0.625]],
  [50730, 10, [-0.5]],
  [50778, 3, [17]],
  [50779, 3, [21]],
  [50964, 10, FORWARD],
  [50965, 10, FORWARD],
];

const EXIF_COPIED: Spec[] = [
  [33434, 5, [1 / 50]],
  [33437, 5, [2.8]],
  [34855, 3, [12800]],
  [36867, ASCII, ascii("2026:11:20 21:04:05")],
];

function sourceDng(little = true, raw: Spec[] = []) {
  return encodeTiff(little, ([, sensor = 0, exif = 0]) => [
    [
      [254, 4, [1]],
      [256, 4, [160]],
      [257, 4, [120]],
      [262, 3, [2]],
      [330, 4, [sensor]],
      [34665, 4, [exif]],
      [50706, 1, [1, 4, 0, 0]],
      ...COPIED,
    ],
    [
      [254, 4, [0]],
      [256, 4, [6]],
      [257, 4, [6]],
      [258, 3, [14]],
      [262, 3, [32803]],
      [50714, 3, [1024]],
      [50717, 3, [16383]],
      ...raw,
    ],
    EXIF_COPIED,
  ]);
}

const flat = (width: number, height: number, value = 0.25): LinearImage => ({
  width,
  height,
  planes: new Float32Array(3 * width * height).fill(value),
});

function assertCarried(found: Map<number, number[]>, expected: Spec[]) {
  for (const [tag, , values] of expected) {
    const actual = found.get(tag);
    assert.ok(actual, `tag ${tag}`);
    assert.equal(actual.length, values.length, `tag ${tag}`);
    actual.forEach((v, i) => assert.ok(Math.abs(v - values[i]) < 1e-6, `tag ${tag}[${i}]: ${v} vs ${values[i]}`));
  }
}

test("writes a little-endian TIFF with one IFD whose tags rise strictly", () => {
  const out = linearDng(sourceDng(), flat(6, 6));
  const view = new DataView(out.buffer);
  assert.equal(String.fromCharCode(out[0], out[1]), "II");
  assert.equal(view.getUint16(2, true), 42);
  assert.equal(view.getUint32(4, true), 8);
  const ifd = readIfd(out, 8);
  assert.equal(ifd.next, 0);
  const ids = ifd.entries.map((e) => e.tag);
  assert.deepEqual(
    ids,
    ids.toSorted((a, b) => a - b),
  );
  assert.equal(new Set(ids).size, ids.length);

  for (const { type, values, offset } of ifd.entries) {
    if (SIZES[type] * values.length <= 4) continue;
    assert.equal(offset % 2, 0);
    assert.ok(offset > 8 && offset + SIZES[type] * values.length <= ifd.tags.get(273)![0]);
  }

  const exif = readIfd(out, ifd.tags.get(34665)![0]);
  assert.equal(exif.at % 2, 0);
  assert.equal(exif.next, 0);
  assert.deepEqual(
    exif.entries.map((e) => e.tag),
    [33434, 33437, 34855, 36867],
  );
});

test("describes 16-bit uncompressed LinearRaw with a 0 to 65535 range", () => {
  const out = linearDng(sourceDng(), flat(6, 4));
  const { tags } = readIfd(out, 8);

  const expected: [number, number[]][] = [
    [254, [0]],
    [256, [6]],
    [257, [4]],
    [258, [16, 16, 16]],
    [259, [1]],
    [262, [34892]],
    [277, [3]],
    [278, [4]],
    [279, [6 * 4 * 6]],
    [284, [1]],
    [50706, [1, 4, 0, 0]],
    [50707, [1, 2, 0, 0]],
    [50714, [0, 0, 0]],
    [50717, [65535, 65535, 65535]],
  ];

  for (const [tag, value] of expected) assert.deepEqual(tags.get(tag), value, `tag ${tag}`);

  for (const gone of [330, 33421, 33422, 50713, 50829, 50712]) assert.ok(!tags.has(gone), `tag ${gone}`);

  assert.equal(tags.get(273)![0] + tags.get(279)![0], out.length);
  assert.equal(tags.get(273)![0] % 2, 0);
});

test("interleaves the three planes and clamps them to 16 bits", () => {
  const inputs = [-0.5, 0, 0.5, 1, 2, Number.NaN, 1 / 65535, 0.49999 / 65535];
  const width = inputs.length;
  const planes = new Float32Array(3 * width);

  inputs.forEach((v, i) => {
    planes[i] = v;
    planes[width + i] = 1 - (i % 2);
    planes[2 * width + i] = i / 100;
  });

  const out = linearDng(sourceDng(), { width, height: 1, planes, top: 0, left: 0 });
  const offset = readIfd(out, 8).tags.get(273)![0];
  const view = new DataView(out.buffer);
  const channel = (c: number) => inputs.map((_, i) => view.getUint16(offset + 6 * i + 2 * c, true));
  assert.deepEqual(channel(0), [0, 0, 32768, 65535, 65535, 0, 1, 0]);
  assert.deepEqual(
    channel(1),
    inputs.map((_, i) => (i % 2 ? 0 : 65535)),
  );
  assert.deepEqual(
    channel(2),
    inputs.map((_, i) => Math.round(Math.fround(i / 100) * 65535)),
  );
});

for (const little of [true, false]) {
  test(`carries camera, colour, white balance and exif from a ${little ? "little" : "big"}-endian DNG`, () => {
    const out = linearDng(sourceDng(little), flat(6, 6));
    const ifd = readIfd(out, 8);
    assertCarried(ifd.tags, COPIED);
    assertCarried(readIfd(out, ifd.tags.get(34665)![0]).tags, EXIF_COPIED);
  });
}

test("names the camera when the source has no UniqueCameraModel", () => {
  const source = new Uint8Array(sourceDng());
  const index = readIfd(source, 8).entries.findIndex((e) => e.tag === 50708);
  new DataView(source.buffer).setUint16(8 + 2 + 12 * index, 50709, true);
  const out = readIfd(linearDng(source.buffer, flat(6, 6)), 8);
  assert.deepEqual(out.tags.get(50708), ascii("RICOH IMAGING COMPANY, LTD. RICOH GR IIIx"));
});

const geometry: Spec[] = [
  [256, 4, [120]],
  [257, 4, [80]],
  [50829, 4, [8, 4, 72, 104]],
  [50719, 5, [12, 10]],
  [50720, 5, [76, 44]],
];

const cropOf = (image: LinearImage) => {
  const { tags } = readIfd(linearDng(sourceDng(true, geometry), image), 8);

  return { origin: tags.get(50719), size: tags.get(50720), area: tags.get(50829) };
};

test("keeps the camera's crop for a picture of its active area", () => {
  assert.deepEqual(cropOf(flat(100, 64)), { origin: [12, 10], size: [76, 44], area: undefined });
});

test("moves the crop with where the picture sits on the sensor", () => {
  assert.deepEqual(cropOf({ ...flat(98, 62), top: 9, left: 5 }), { origin: [11, 9], size: [76, 44], area: undefined });
  assert.deepEqual(cropOf({ ...flat(120, 80), top: 0, left: 0 }), {
    origin: [16, 18],
    size: [76, 44],
    area: undefined,
  });
  assert.deepEqual(cropOf({ ...flat(40, 30), top: 28, left: 26 }), { origin: [0, 0], size: [40, 30], area: undefined });
});

test("refuses what it cannot describe", () => {
  assert.throws(() => linearDng(new ArrayBuffer(16), flat(6, 6)), /Only DNG/);
  assert.throws(() => linearDng(sourceDng(), { width: 6, height: 6, planes: new Float32Array(10) }), /Expected/);
  assert.throws(() => cropOf({ ...flat(8, 8), top: 0, left: 0 }), /outside/);

  const bare = encodeTiff(true, () => [
    [
      [256, 4, [6]],
      [257, 4, [6]],
      [262, 3, [32803]],
      [50706, 1, [1, 4, 0, 0]],
    ],
  ]);

  assert.throws(() => linearDng(bare, flat(6, 6)), /colour matrix/);
});

const SAMPLE = process.env.DNG_SAMPLE ?? new URL("../eval/data/his/R0000112.DNG", import.meta.url).pathname;

test("carries a real camera DNG's metadata", { skip: !existsSync(SAMPLE) && `no DNG at ${SAMPLE}` }, () => {
  const bytes = new Uint8Array(readFileSync(SAMPLE));
  const view = new DataView(bytes.buffer);
  const main = readIfd(bytes, view.getUint32(4, view.getUint16(0) === 0x4949));
  const out = readIfd(linearDng(bytes.buffer, { ...flat(64, 48), top: 1_000, left: 1_000 }), 8);
  const carried = [271, 272, 274, 50708, 50721, 50728, 50730, 50778];
  assertCarried(
    out.tags,
    main.entries.filter((e) => carried.includes(e.tag)).map((e) => [e.tag, e.type, e.values]),
  );
  assert.ok(out.tags.has(50721) && out.tags.has(50728));
  assert.deepEqual(out.tags.get(50720), [64, 48]);
});
