# SASR Mod Tool

Windows tool for **Sonic & SEGA All-Stars Racing (Wii)** `.stz` and `.was` files.

## Run it
* Install Python 3.9+ from python.org (tick "Add python.exe to PATH").
* Double-click `run.bat` (installs numpy + Pillow, opens the tool), **or**
* Double-click `build_exe.bat` to get a standalone `dist\SASR_ModTool.exe`.

## .was audio
* Open a `.was`, press **Play** (Windows) or **Export WAV**.
* **New .was from WAV…** converts any 8/16/24/32-bit or float WAV to the game's Nintendo DSP-ADPCM format as a new file
  (keeps the WAV's channel count and sample rate), then **Save**.
* A `.bak` copy of the original is made the first time you save over a file.

## .stz archives
* **Textures** - preview, export PNG, replace from PNG (or a whole folder). Format 2 = CMPR colour + 4-bit alpha,
  format 3 = RGBA8. Keep the original size for HUD graphics.
* **Text strings** - edit the localisation table (hash -> string), or export/import `strings.txt`.
* **Raw blocks** - export/replace any block (PTEX, KFRM, OBJS, SCNE, FONT, TEXT) and its relocation table.
* **Extract All** writes `textures/*.png`, `strings.txt` and `blocks/*`.

## PS3 .stz files
The same commands (and the GUI's Open / Extract All / Import folder / Save) auto-detect PS3 `.stz` files


**.stz tab, textures (1.28.0):** the GUI's .stz tab now lists and previews the atlases of every platform: Wii (as before), PS3, Wii U, Xbox 360 and PC/Arcade/Android/iOS files (the PC ones used to be refused with a pointer to the Tools menu). Pick an entry to see it (colour / alpha / zoom), **Export PNG** saves it, **Replace from PNG** re-encodes it into the file (same size only; DXT is slightly lossy), and **Save** writes the .stz. **Extract All / Import folder** work for PC files too. For PC/Arcade/Android/iOS files the **Text strings** tab (edit / import / export strings) and the **Raw blocks** tab (export / replace a block or its relocation table; block size fields are fixed on replace) work too (since 1.28.1), and Save rebuilds the container.
(e.g. `commonhud_ps3.stz`, `raceresults*.stz`). `stz-extract` writes:
* `textures/texNNN.png` - the atlases (RSX ARGB8 and DXT1/3/5 are supported). Edit and re-import; the **size must stay the same**.
* `sprites/` + `sprites.txt` - each sprite cropped from its atlas, and its hash/atlas/rectangle (reference only; edit the atlases).
* `strings.txt` (editable, re-imported with `--strings`) and `blocks/` (raw blocks).
An unmodified file repacks byte-identically.

## Xbox 360 .stz -> PC .stz
    python sasr_modtool.py stz360-to-pc CommonHud_X360.stz CommonHud_PC.stz
(GUI: Tools > Convert Xbox 360 .stz -> PC .stz). Both platforms share the block layouts, so KFRM/OBJS/FONT/SCNE/TEXT and
the RELO tables are converted field by field (32-bit words swapped, 16-bit pairs swapped per half, tags/strings/colour bytes
untouched) and PTEX is rebuilt with the Xenos atlases untiled into DDS files stored inline (lossless: ARGB8 and DXT1/3/5).
The result carries the Xbox 360 file's content; the PC's own version of the file may have a different sprite/atlas layout.

## .abc sound banks (Wii and PS3)
    python sasr_modtool.py abc-unpack AIAI_RED_WII.abc  folder
    python sasr_modtool.py abc-pack   folder  NEW.abc
A `.abc` is several audio streams back to back: Wii = mono DSP-ADPCM (`stream_NN.dsp`, 0x100-aligned), PS3 = Sony MSF/ATRAC3
(`stream_NN.msf`, 0x40-aligned). `abc-unpack` writes each raw stream, a WAV preview (PS3 needs ffmpeg) and `abc.json`.
Edit a `stream_NN.wav` and `abc-pack` re-encodes just that stream (Wii: built-in DSP encoder; PS3: ATRAC3 via atracdenc,
same as `wav2msa`); untouched streams are copied byte for byte, so an unmodified bank repacks identically.
You can also replace a raw `.dsp`/`.msf` directly (leave its WAV unchanged).

## Command line
    python sasr_modtool.py stz-info   CommonHud_EN.stz
    python sasr_modtool.py stz-extract CommonHud_EN.stz out_folder
    python sasr_modtool.py stz-import CommonHud_EN.stz new.stz --textures out_folder/textures --strings out_folder/strings.txt
    python sasr_modtool.py was2wav    MUSIC_MAIN_MENU.was
    python sasr_modtool.py wav2was    my.wav NEW.was --template MUSIC_MAIN_MENU.was

## File formats (as reverse-engineered)
**.stz** - 0x48-byte big-endian header: six `(offset, uncompressed size, compressed size)` slots, 64-byte aligned.
Slot 3 = zlib data blocks, slot 4 = matching `RELO` pointer tables. Every block: `tag, size, size2, 0x44332211`.
**.was** - `iSWS`, header size (0x18), channels, 0x48, interleave (0x8000), bytes per channel; then one 0x60-byte DSP header
per channel (sample count, nibbles, rate, loop, coefficients...), then audio interleaved in 0x8000-byte blocks.

## Known limits
* Only texture formats 2 and 3 are decoded (the only ones in the supplied file); others show as "unknown".
* Loop points are not written (the supplied `.was` has none).
* Mono `.was` output uses the stereo header constants (two unexplained fields) unless you give a mono template.
* Tested against the two supplied files only; not tested in-game.

## PS3 audio (.msa)

`.msa` files are Sony MSF containers holding ATRAC3 audio (the sample file is 105 kbps, 48 kHz, stereo).

    python sasr_modtool.py msa-info  music_bh_ending.msa
    python sasr_modtool.py msa2wav   music_bh_ending.msa out.wav
    python sasr_modtool.py wav2msa   my.wav music_bh_ending.msa --template original.msa

The GUI has an "MSA" tab that does the same thing.

Two external programs are needed (the ATRAC3 codec is too big to rewrite):
* `ffmpeg.exe` - decoding (https://ffmpeg.org)
* `atracdenc.exe` - encoding (https://github.com/dcherednik/atracdenc, build it from source)

Put both next to `sasr_modtool.py`, in a `bin` folder beside it, or on PATH.
Options: `--codec 4|5|6` = 66 / 105 / 132 kbps (default: the template's, else 105), `--rate` = output rate.
The encoder's delay and polarity are compensated, so the audio lines up with the input.
Note: this is lossy -> lossy, so expect some quality loss. Keep your source WAV.

## PC -> PS3 textures

    python sasr_modtool.py pc2ps3-tex Char_PC.zif Char_PC.zig base_ps3.zif base_ps3.zig outdir [--compress]

Takes the textures of a PC .zif/.zig pair (decompressed) and writes them into a copy of an existing PS3
.zif/.zig pair (the base; compressed or decompressed). Texture slot counts must match. Tested on Amy:
PC Amy + PS3 Amy as base reproduces the original PS3 files byte for byte. Models/meshes are NOT converted.

## PS3 / Wii models (.zif/.sif + .zig/.sig) -> OBJ

    python sasr_modtool.py sif-info   char.zif char.zig
    python sasr_modtool.py sif-export char.zif char.zig outdir [--tree N] [--all-lods]

(.sif/.sig is just another name for the decompressed .zif/.zig; compressed PS3 files are accepted too. The platform is
detected automatically; force it with `--platform ps3|wii`. Wii files are always uncompressed.)
Writes one `<name>_treeNN.obj` + `.mtl` per tree that has geometry, and `textures/*.png`
(DXT1/3/5; the colour map is used as `map_Kd`, the normal map as `map_Bump`). The OBJ has positions, normals,
UVs (V flipped for OBJ), one object per mesh named like in the game, and one material per game material.
Only the first LOD of each LOD group is written unless you pass `--all-lods`; `--tree N` limits the export.
Format as solved in the notes you supplied (EDGE triangle indices, segmented meshes, X11Y11Z10 normals, half2 UVs).
Checked on Amy and the Ryo forklift: every primitive decodes, every vertex is used by a triangle, and the
triangle winding agrees with the stored normals for 99.9% of the triangles.
Wii: the geometry is a GX display list (strips/fans/triangles) indexing S16/S8 fixed-point arrays in the .sig; textures
CMPR/I4/RGBA8. Decoded from the Wii debug-info class layouts and checked on Amy (some meshes match PS3 exactly - same
bounding boxes and vertex counts; winding agrees with the normals for 99.6% of triangles). Wii models are lower poly,
have their own LODs, and the blend-shape meshes (eyelids etc.) are skipped.
Meshes that differ only by a LOD number (SKIN_LOD4 / SKIN_LOD5 ...) are alternatives: only the lowest number is written.
Limits: exporting only - nothing is written back to .zif/.zig; skin weights/bones and animations are not exported;
vertices are in model space as stored (branch transforms are not applied); the second UV set of wide
(stride 64) vertices is dropped; textures that are not DXT (swizzled A8R8G8B8) and cube maps are skipped.

## Sonic & All-Stars Racing Transformed (PS3) .cpu.sp3 / .gpu.sp3

    python sasr_modtool.py sp3-info    avatar_fe.cpu.sp3
    python sasr_modtool.py sp3-extract avatar_fe.cpu.sp3 avatar_fe.gpu.sp3 outdir

Writes `textures/*.png` (DXT1/3/5 and swizzled A8R8G8B8, cubemaps as 6 face PNGs) and `assets.txt` (every
record: type, size, name - models, skeletons, materials, shaders, animations). Model geometry and animation
data are not decoded yet.

`sp3-extract` also writes `model_points/*.ply`: preliminary vertex positions (point clouds) of the models.
The triangle indices are in a compressed bit stream that is not decoded yet.

## Batch buttons on the .was and .msa tabs (1.33.0)

The **.was** tab has **Batch .was → .wav…** and **Batch .wav → .was…**; the **.msa** tab has **Batch .msa → .wav…** and **Batch .wav → .msa…**. They use the same code as the Tools menu (which also gained **Batch: .msa → .wav…**). The .wav → .was/.msa buttons ask for the WAVs, an output folder and optionally a folder of the original files to use as templates (matched by file name). .msa needs ffmpeg (decode) and atracdenc (encode).

## Batch export: .wav → .was / .msa

GUI: **Tools → Batch: .wav → .was / .msa…** — pick the WAVs, an output folder, the format
(.was, .msa or both) and optionally a folder of original `.was`/`.msa` files to use as templates.
Templates are matched by file name (`MUSIC_BH_ENDING.wav` ↔ `MUSIC_BH_ENDING.was`); files without a
match are encoded from the WAV's own settings and listed in the summary.

CLI:

    python sasr_modtool.py batch-wav wavs_folder other.wav -o out --format both --template-dir originals --lowercase

Options: `--format was|msa|both`, `--template-dir`, `--template` (one file for all), `--rate`,
`--keep-rate`, `--codec 4|5|6` (.msa), `--lowercase` (PS3-style names). A failure on one file does not
stop the rest. `.msa` output needs atracdenc and ffmpeg as before.

## PS3 .xpac (dlc0.xpac / patch1.xpac)

    python sasr_modtool.py xpac-info patch1.xpac
    python sasr_modtool.py xpac-extract patch1.xpac out_folder
    python sasr_modtool.py xpac-pack out_folder patch1_new.xpac

(also under Tools in the GUI). The archive stores only a hash per file, not the name, so files are
written as `<HASH>.<ext>` with the extension guessed from content (.stz, .dat, .sbn, .msa, .xml).
`xpac.json` records the original order; an unmodified folder repacks byte-identical. Extracted `.stz`
files can be opened with the normal PS3 .stz tools.

## PC / Arcade .stz → PS3 .stz

    python sasr_modtool.py stzpc-to-ps3 RaceResults_Arcade.stz [out.stz]

(also Tools → "Convert PC/Arcade .stz → PS3 .stz…", which takes several files). The inverse of the
Xbox 360 → PC converter: blocks are byte-swapped to big-endian, the DDS atlases go into the PS3 texture
slot as linear DXT1/3/5 or ARGB8 with GCM descriptors, and sprite UVs become PS3 pixel rectangles.
Verified by decoding the PS3 atlases back and comparing them with the PC pixels (identical).
Element hashes are kept as they are: if the PS3 build looks an element up by a different hash than the
PC build, it will not be found (same caveat as the other converters).

## PC / Arcade .stz unpack / repack

The normal `stz-info`, `stz-extract` and `stz-import` commands detect PC (little-endian) `.stz` files:

    python sasr_modtool.py stz-extract RaceResults_Arcade.stz out_folder
    python sasr_modtool.py stz-import  RaceResults_Arcade.stz new.stz --textures out_folder --strings out_folder/strings.txt

`textures/texNNN.png` are the DDS atlases (A8R8G8B8, DXT1/3/5; edited PNGs must keep their size; unchanged
ones are skipped; DXT atlases are re-compressed). `sprites.txt` and `sprites/` show where each sprite sits
(reference only). `strings.txt` is the TEXT block (edit the text, keep the hash). Blocks you did not touch
stay byte-identical. GUI: Tools → "PC .stz: unpack…" / "PC .stz: repack…".

## Shop / character visibility (Shopping.dat, RacerParams.dat, .xpac)

Avatar (Xbox 360), Mii (Wii) and Banjo-Kazooie (Xbox 360 DLC) are tagged with a platform in `Shopping.dat`
(hash `0x874FA16E`: ALL `47D91339`, X360 `165DC739`, WII `6868CC18`) and in `RacerParams.dat`
(Settings sheet, platform string `ALL`/`X360`/`WII`); other platforms hide them.

    python sasr_modtool.py shop-unhide   Shopping.dat   out.dat [--price 12500]
    python sasr_modtool.py racers-unhide RacerParams.dat out.dat

Both also accept a patch `.xpac` (the DLC patch carries its own, newer copies) and write a new `.xpac`.

## Transformed (PS3) .cpu.sp3 / .gpu.sp3: re-import textures

    python sasr_modtool.py sp3-extract  avatar_fe.cpu.sp3 avatar_fe.gpu.sp3 out_folder
    python sasr_modtool.py sp3-import   avatar_fe.cpu.sp3 avatar_fe.gpu.sp3 out_folder/textures new.gpu.sp3

Edit the PNGs in `textures/` (names like `08_avatarwheel_diff.tga.png`; cube maps are `..._faceN.png`) and keep
their size. Only changed images are touched; DXT1/3/5 and ARGB8 are re-encoded, mip chains are rebuilt (box
filter). The new `.gpu.sp3` is exactly the same size and every texture keeps its offset, so the `.cpu.sp3` stays as
it is. DXT re-compression is slightly lossy. GUI: Tools → "Transformed .sp3: extract/import textures…".

## Wii U .stz (Sonic & All-Stars Racing Transformed, Wii U)
Opened with the normal `.stz` tools (File → Open, Extract all / Import folder, `stz-info`, `stz-extract`,
`stz-import`); the Wii U format is detected automatically. Atlases are written to `textures/texNNN.png`
(edit them at the same size), single sprites to `sprites/` (reference only), strings to `strings.txt`.
Wii U textures are GX2 tiled surfaces (RGBA8 / BC1-BC3); only atlases whose PNG you changed are re-encoded.
`sasr/addrlib_gx2.py` is from aboood40091/GTX-Extractor (GPL-3.0).

## Wwise .pck packs (PS3 soundbanks.pck, streams*.pck)
`akpk-info`, `akpk-unpack`, `akpk-pack` (also Tools → "Wwise .pck …"). The packs are Wwise `AKPK` archives
(big-endian on PS3). Unpacking writes `banks/` (`.bnk`, named `<id>_<name>.bnk` when the bank carries its name) and
`sounds/` (`.wem` streams, by id, in a sub-folder per language), plus `akpk.json`; files are streamed so 1 GB+ packs are fine.
`akpk-pack` rebuilds the pack from that folder (same order/ids), so edited banks/streams can be put back.
The `.wem` / `.bnk` files themselves are Wwise formats (use a Wwise tool such as ww2ogg/vgmstream for audio).

## Wwise .wem audio (PS3 streams)
`wem-info`, `wem2wav`, `wem2ogg` (also Tools → "Wwise .wem → .wav (batch)…").
`wem2wav` / `wem2ogg` rebuild a normal Ogg Vorbis from the Wwise Vorbis stream (a Python port of ww2ogg, BSD licence,
codebooks in `sasr/data/`; sample-exact with the original ww2ogg) and `wem2wav` decodes it with ffmpeg. A folder
argument converts every `.wem` in it.
To make new `.wem` files use Wwise itself (see below); the tool has no WAV → .wem converter.

### Encoding real Wwise Vorbis for the PS3 (needs Wwise on the PC)
1. Convert your WAV/MP3 with a Wwise-based script such as zSound2wem.cmd (Wwise's own encoder, "Vorbis Quality High").
2. Check it with `wem-info` / `wem2wav`: if it parses and decodes here, it uses the same Vorbis layout/codebooks as the PS3 files.
3. `wem-seektable file.wem` adds the **seek table** that the game's own `.wem` files carry (Wwise on PC leaves it out
   unless its seek table setting is on; a `.wem` without it was silent in the PS3 game). `wem-info` says whether a file
   has one. A table rebuilt for an original game file is byte-identical to the original.
4. `wem-endian file.wem out.wem --to be` (or a folder) turns the PC little-endian RIFF into the PS3's big-endian RIFX
   (container fields, seek table and packet sizes are swapped; the audio packets are untouched). `--to le` goes back.
5. If the new song is longer or shorter than the old one, run `bnk-retime <bank or unpacked folder> <sound id> <new.wem> <out>`:
   the music track in the soundbank stores the old audio length plus begin/end trim and the music segment's length, so
   without this the game loops the song at the old length (e.g. cuts a 284 s song after ~150 s). It rewrites those
   values in place (bank size unchanged); trims are reset to 0 unless `--keep-trims`.
6. Put the `.wem` into the pack with `akpk-unpack` / `akpk-pack` (streamed sounds); sounds stored inside a `.bnk`
   need a bank tool such as wwiseutil.
The byte-order step is verified on the original PS3 file (BE -> LE -> BE is byte-identical and decodes the same).
Whether the game accepts Wwise-new output is untested.

## Model textures: export / re-import (.zif/.zig and .sif/.sig)
Works for PC (Arcade), Xbox 360 and PS3 `.zif`/`.zig` pairs and Wii `.sif`/`.sig` pairs (platform is auto-detected).

    model-tex-info    <.zif|.sif> <.zig|.sig>
    model-tex-export  <.zif|.sif> <.zig|.sig> <outdir>        -> outdir/textures/NN_WxH_FORMAT.png + manifest.txt
    model-tex-import  <.zif|.sif> <.zig|.sig> <folder> <new .zig|.sig>   [--force]
    pc2wii-new <pc.zif> <pc.zig> <donor.sif> <donor.sig> <out.sif> <out.sig>   [--ratio 0.5] [--max-tex 256] [--max-recipes 200] [--keep-alpha]
    pc2wii  <pc.zif> <pc.zig> <wii.sif> <wii.sig> <out.sif> <out.sig>   [--lod-shift N] [--tolerance 0.12] [--no-new-blends]

GUI: Tools → "Model textures (…): export PNGs…" / "import PNGs…".

## Xbox 360 model -> PC model (`x360-to-pc-model`, experimental)
    python sasr_modtool.py x360-to-pc-model Banjo_X360.zif Banjo_X360.zig Banjo_PC.zif Banjo_PC.zig
(GUI: Tools > Convert Xbox 360 .zif/.zig model -> PC). Converts the whole forest: big-endian -> little-endian pointers,
Xbox vertex formats (10:10:10:2 normals etc.) -> PC half4/half2/ubyte4 declarations, untiled DXT textures to DDS (cube maps
included; verified byte-identical to the real PC Banjo textures), animation clips, and shader hashes.
Limitations: the shader-hash table comes from the Banjo model (unknown materials keep the Xbox hash and are reported as
warnings); A8R8G8B8 textures get regenerated mip tails; the PC game merges prims of one material while this keeps the
Xbox prims. Not yet tested in game.

## Skeleton + animations (`anim-export`)
    python sasr_modtool.py anim-export Amy.sif out_folder
(GUI: Tools > Export skeleton + animations). Works on `.zif` (PC, Xbox 360, PS3) and `.sif` (Wii); only the CPU file is
needed. Writes one `.gltf` per animated skeleton (bone hierarchy with rest pose, every clip as a glTF animation sampled at
30 fps; opens in Blender as empties with actions) plus a `.json` with the raw keys (points and Hermite tangents).
Wii clips store 8-bit keys (PC/Xbox 360/PS3 use 16-bit), so Wii animations are slightly coarser (about 1 degree average
difference against the PC Amy). Extra scalar channels (clip nodes beyond the bones) and event lists are only in the JSON.
The key interpolation (cubic Hermite, tangents per segment) was worked out from the data and cross-checked between PC
and Wii; the Ready/idle poses come out as a sitting kart pose. The skeleton alone has no mesh: use the model OBJ export
for geometry.

### Re-import (`anim-import`)
    python sasr_modtool.py anim-import Amy.sif Amy_tree0.json Amy_new.sif
    python sasr_modtool.py anim-import Amy.sif edited.gltf Amy_new.sif --tree 0
(GUI: Tools > Import edited animations). Writes the edited keys back into a copy of the model file. Keys, key times and
channels stay as exported (no adding/removing keys), so file size and every pointer are unchanged and untouched channels
stay byte-identical (an unedited export re-imports to an identical file). `.json`: edit the `points` / tangent values.
`.gltf`: edit the sampled curves (e.g. in Blender, re-export keeping node names); only channels that really changed are
re-fitted, with the existing key times (tangents come from the edited curve's slope, so very fast edits between keys
are smoothed). Values are re-quantised to the file's 8-bit (Wii) or 16-bit range, which grows if an edit leaves it.
Not tested in game.

## Android / iOS `.stz`

`stz-info`, `stz-extract` and `stz-import` (and the GUI's "PC .stz: unpack… / repack…") also open the Android/iOS files. They use the PC container, but
the pixels are ETC1 in slot 5. ETC1 has no alpha, so each atlas is a pair of textures (colour + alpha in the green channel); the PNGs
(`texNNN.png`) are normal RGBA. Edited PNGs are re-encoded to ETC1 (colour and alpha separately, only the parts you changed); strings work as on
the other platforms. Untested in the game so far.

## Wii U `.cpu.swu` / `.gpu.swu` (read-only)

    swu-info    <X.cpu.swu> <X.gpu.swu>
    swu-extract <X.cpu.swu> <X.gpu.swu> <outdir>      -> outdir/textures/*.png, outdir/models/*.obj

    swu-tex-export <X.cpu.swu> <X.gpu.swu> <outdir>                 -> NN_name.png + manifest.txt
    swu-tex-import <X.cpu.swu> <X.gpu.swu> <folder> <new X.gpu.swu>   (mip levels regenerated; the .cpu.swu is not changed)

Texture import works for plain 2D BC1/BC2/BC3/RGBA8 textures (keep the size); cube maps and BC4/BC5 can only be exported. Untested in the game.

Textures (GX2, BC1/BC3/RGBA8, BC4/5 too) and models (positions, normals, vertex colours, UVs) are exported. Skeletons, skin weights, materials
and animations are not read yet, every LOD of a model is in the same OBJ (one group per primitive), and nothing can be written back.

* Edit the PNGs, keep their size and the `NN_` number in the file name. Only PNGs that differ from the exported original are re-encoded (`--force` re-encodes all).
* The mip chain is regenerated (box filter). Only the `.zig` / `.sig` changes, its size stays identical, the `.zif`/`.sif` is untouched. A compressed PS3 `.zig` is written back compressed.
* Formats: DXT1/3/5 (PC, X360, PS3), A8R8G8B8 (X360, PS3), CMPR / I4 / RGBA8 (Wii). Other formats and PS3/PC cube maps are listed as read-only and skipped.
* Xbox 360: mip levels down to 32x32 are regenerated; the 16x16-and-smaller tail levels and a few small textures with an unusual mip layout keep their old data (only visible at extreme distance).
* DXT/CMPR are lossy: re-importing an unedited texture is skipped, but force-encoding gives about 0-2 levels of average error.
* Not tested in-game yet: please report back if a platform's textures look wrong.

## PC (Arcade) models -> OBJ
`sif-info` / `sif-export` now also read PC `.zif`/`.zig` pairs (auto-detected, or `--platform pc`): meshes, normals, UVs, materials, textures (DDS), skin weights/indices. Skinned positions come from the `.zif`; morph-target deltas are ignored. All LOD meshes are exported with `--all-lods`.


## PC model -> Wii model (`pc2wii`, experimental)

Template based: give it the PC `.zif/.zig` and the Wii `.sif/.sig` of the *same* character or kart. Every Wii primitive that has a PC
primitive with the same tree/branch/mesh name and the same material name gets its vertices, normals, UVs, display lists (stripified),
bounds and skin weights rebuilt from the PC data; everything else (skeleton, materials, textures, unmatched primitives) is kept.
PC skin weights are mapped by bone name onto the Wii bone-blend table; the closest existing blend is reused and new blends are
appended to the table when none is close enough (`--tolerance`, `--no-new-blends`). Low poly comes from the PC LOD meshes:
the Wii LOD names match the PC ones (`LOD2_…`, `LOD3_…`), `--lod-shift N` maps Wii LOD slot i to PC slot i+N instead.
Not tested in the game yet; keep backups. Primitives with vertex colours are skipped.


## New Wii model from a PC model (`pc2wii-new`, experimental)

For characters that have no Wii files (e.g. Banjo). A Wii model of another character (the donor, e.g. Amy's `.sif/.sig`) supplies the
record templates, render state, the car and the effect trees; the PC model's first tree (the character) is converted and added:
skeleton (bones, bind poses, skin matrices), meshes (decimated with `--ratio`, UV seams and borders preserved), skin weights
(clustered into at most `--max-recipes` blends), diffuse textures (CMPR, `--max-tex` pixels, mip-mapped) and plain lit materials.
The forest's tree / tag tables are rewritten with the PC model's hashes; the donor's car and effect trees are re-labelled with them
(the kart is still the donor's). Left out for now: fur shells / alpha textures (`--keep-alpha` draws them opaque), normal and
reflection maps, Kazooie, the PC kart. Not tested in the game: keep backups.

## sif-import (Wii model geometry)
`sif-export` a Wii .sif/.sig to OBJ, edit the vertices (move/reshape, same vertex count and order), then
`python sasr_modtool.py sif-import Model.sif Model.sig <folder with the edited *_treeNN.obj> New.sif New.sig`
(add `--all-lods` if you exported with it). Only changed positions/normals/UVs are rewritten. Adding/removing vertices or faces is not supported.
Also fixed in 1.13.0: models with several forests (e.g. RyoBike) no longer overwrite `tree00` - the extra forests export as `*_forest1_tree00.obj`.

`sif-import` can also swap in a differently shaped mesh for one exported object (e.g. a different character): faces are matched to the original primitives by material name (keep the exported materials in Blender), skin weights are copied from the nearest original vertices, and any extra primitive of the same material is emptied. The original face-morph primitive of a head is hidden. Textures are not touched - paint the new look into the existing atlas (`model-tex-import`).

New textures with `sif-import`: if the OBJ's .mtl (next to the OBJ, as Blender writes it) gives a material a `map_Kd` PNG whose name is not one of the model's textures, a new Wii texture is built from it (CMPR; keeps 1-bit transparency only where the replaced material is an alpha one such as hair; at most 512 px, mips generated) and a copy of the material uses it as its diffuse texture. A material name the model doesn't have takes the next unused primitive of that mesh (a mesh has only as many materials as primitives). The material's other texture slot (e.g. the normal/spec map) is kept as it was. Textures with the same name as an existing one are left alone: edit those with `model-tex-import`.

## xpac on big files (Xbox 360 packfile.xpac) and the sample cutter
`xpac-info`, `xpac-extract` and `xpac-pack` now read and write the archive file by file instead of loading it into memory, so the ~2 GB Xbox 360 `packfile.xpac` is fine, and they detect big- or little-endian tables (the Xbox 360 is expected to be big-endian like the PS3). `xpac-extract` also works on a *cut sample* of an archive: entries that lie outside the sample are skipped.

**Layout:** a PS3 / Xbox 360 `.xpac` is extracted into the game's own folders: `Resource/` (`Racers/`, `Racers/FX/`, `Tracks/`, `SumoToolResources/{Characters,Ingame,TrackIntro}/`, `Audio/{cars,chvo,com,sfx,tracks,AAELists,...}/`, `AI/`, the `.dat` files...) and `Scripts/` (the `.sbn` scripts). Files whose name is not known keep their hash name and go into an `Unknown/` folder.

**Names:** the archive stores only a hash per file. The hash was found in the Xbox 360 `default.xex` (`xpac.name_hash`: the game path upper-cased, `/` turned into `\\`, then `h = h*131 + char` over the characters from last to first), e.g. `game:\\Resource\\Racers\\Amy.zif` = `424C59E6`. The language texture files (`CommonHUD_*`, `RaceResults_*`, `Race_Results_<racer>_*`, `Track_Intro_*`, ... in EN/FR/GE/IT/SP/JP) are named too and go to `SumoToolResources/` (`Ingame/` for the HUD / menu / tutorial ones, `Characters/` for `Race_Results_<racer>`, `TrackIntro/` for `Track_Intro_*`). Every file whose real name is known (all `Racers/`, `Resource/Racers/FX/` (`game:\\Resource\\Racers\\FX\\`) and `Tracks/` models, `Podium`) is named exactly from the hash. For the rest the tool still names the character / vehicle models by their content: a model `.zif` (plain `u32 length + FORE`) is saved as `Racers/<Name>.zif` using the name of its forest (`Amy.forest` becomes `Racers/Amy.zif`; the spelling of the known racers such as `BigTheCat`, `RyoBike`, `HouseOfTheDead` is taken from the game's file list), and the entry that follows it in the archive is saved as `Racers/<Name>.zig` (the archive packs a model's two files next to each other). Effect models go to `Racers/FX/` (`Amy_FX`, `Common_Trail`, `TrackMarks`, `Zobio_VFX`... named after the game's file list; a model whose forest name contains fx / trail / trackmark goes there too), any other model to `Models/`, and everything else keeps its hash name in the main folder. `xpac-pack` puts everything back where it was (an unchanged folder repacks byte-identical).

`file-cut Big.xpac Sample.xpac --mb 32` (GUI: Tools > Cut a small sample out of a huge file) copies the first 32 MB (or `--mb N`, `--start-mb M`) of any big file, so it can be sent / tested without the whole 2 GB. The first 32 MB hold the header, the whole entry table and the first files.

## .abc tab (GUI)
The GUI has a **.abc (sound banks)** tab for Wii, PS3 and Xbox 360 banks: open a bank, see every stream (offset, size, slot, sample rate), play it, export it as WAV or raw stream, replace a stream (WAV is re-encoded for Wii / PS3; Xbox 360 takes an XMA2 file) and save. Streams keep their original offsets unless **Compact** is ticked. **Unpack all** / **Pack from folder** do the same as `abc-unpack` / `abc-pack`.

## Xbox 360 .abc sound banks and .stz extraction
`abc-unpack` / `abc-pack` now also handle Xbox 360 `.abc` banks (a row of XMA2 RIFF files, each on a 0x800 boundary): the streams are written as `stream_NN.xma` (+ `stream_NN.wav` previews decoded with ffmpeg), `abc-pack` puts them back at their original offsets (an unchanged bank repacks byte-identical). XMA cannot be encoded by this tool: to replace a sound, encode it with Microsoft's `xmaencode.exe` (XMA2 RIFF) and overwrite `stream_NN.xma` (it must fit its original slot, or use `--compact`). Editing a `.wav` of an Xbox 360 bank gives an error explaining this.

`stz-extract` and the GUI's **Extract All** (single file and batch) now work on Xbox 360 `.stz` files (before they silently extracted 0 textures): atlases go to `atlases/`, cropped sprites to `sprites/`, plus `strings.txt` and the raw `blocks/`. Edited atlases can be put back with `stz-import` / the GUI's **Import folder** (edit `atlases/NN.png`, same size; unchanged atlases are skipped; ARGB8 atlases are lossless, DXT atlases are re-compressed). Tested by re-importing edited atlases and extracting the rebuilt file again; not yet tested in the game.

*GUI: PS3 `.zif/.zig` compression / decompression (`ps3-decompress` / `ps3-compress`) is on the same tab, for several files at once.*

*GUI: all model tools (export, import, textures, animations, conversions) are on the **.zif/.zig (models)** tab; they are no longer in the Tools menu.*

## zif-ps3-import (PS3 model geometry)
`python sasr_modtool.py zif-ps3-import Model.zif Model.zig <folder with the edited *_treeNN.obj> New.zif New.zig`

Export a decompressed PS3 `.zif/.zig` with `sif-export`, edit the OBJ in Blender, import. The result is decompressed; run `ps3-compress` afterwards.
- **Same vertex count and order** (moved / reshaped vertices, edited UVs and normals): only changed values are rewritten (positions as floats, normals packed 11:11:10, UVs half floats), so an untouched export gives a byte-identical file and skinning is untouched.
- **Different vertex count or new materials** (Blender split vertices at seams, added / removed geometry, new materials) - **experimental, 1.27.0**: the object's primitives are rebuilt. Faces go to the primitive whose material they use (keep the exported material names to keep the model's own materials; a leftover primitive is emptied to one degenerate triangle). **A material name the model does not have** takes the next unused primitive of the mesh, and when none is left a new primitive is added (any number of materials). A `map_Kd` PNG (next to the OBJ, as Blender writes it) that is not one of the model's textures becomes a new texture: resized to power-of-two sizes (at most 1024 px, `--max-tex`), DXT1, or DXT5 with transparency, full mip chain, used as the diffuse texture of a copy of that material. Replaced meshes get flat normal maps because the old ones no longer fit the new UVs (`--keep-normal-maps` keeps them). A material change on an object whose vertex count did not change is detected too (a new material name); re-assigning faces between the model's own existing materials without any other change is not.
  Inside, each new segment is a copy of an original segment's job table with new position, skin, normal, UV and index data appended (indices as an EDGE stream with every triangle spelled out, so they are larger than the originals; big meshes are split into several segments). Skin weights are blended from the nearest vertices of the original segment (a new primitive copies the vertex layout and bone palette of a skinned primitive of the same mesh, so the OBJ should be in the skeleton's pose). The per-vertex "side stream" in the `.zig` (format not understood) is copied from the nearest original vertex, and the tangent-like words of 12-byte normal records likewise. Bounding volumes are not updated.
  **Checked only by re-exporting** (Amy and Ryo's bike: every mesh replaced, also with forced small segments, new materials with PNG textures and added primitives: identical triangles / positions / UVs, textures decode back to the PNGs). **Not tested in RPCS3 or on a console** - if a rebuilt model crashes or looks wrong, please report which model and what you saw.

Also in the GUI (Tools menu).

## zif360-import (Xbox 360 model geometry)
`python sasr_modtool.py zif360-import Model.zif Model.zig <folder with the edited *_treeNN.obj> New.zif New.zig`

Export with `sif-export` (decompressed X360 `.zif/.zig`), edit in Blender (move / reshape vertices, edit UVs and normals), import. Only values that changed are rewritten, so an untouched export gives a byte-identical file and skinning / LODs / animations keep working. Rigid primitives keep float positions in the `.zig`; skinned primitives keep half-float positions in the `.zif`, so those are only accurate to about 0.001. Normals are repacked 10:10:10, UVs are half floats; tangents are left as they were. **Objects with a different vertex count** (Blender splits vertices at UV / normal seams, or you added / removed geometry) replace the mesh: faces go to the primitive whose material they use (see Materials below), vertex and index buffers are rebuilt (tangents recomputed, skin weights copied from the nearest original vertices), and the files grow as needed. Only the exported primitives are replaced (other LODs stay) and the bounding volumes are not updated, so keep the new mesh in roughly the same place and size. **Materials:** keep the exported material names to keep the model's own materials; leave a material out and its primitive is emptied; a material name the model does not have takes the next unused primitive of the mesh, and when none is left a new primitive is added (any number of materials). A `map_Kd` PNG (next to the OBJ, as Blender writes it) that is not one of the model's textures becomes a new tiled DXT texture (DXT1, or DXT5 with transparency; mip maps down to 32 px, at most 1024 px - `--max-tex`) used as the diffuse texture of a copy of that material. Replaced meshes get flat normal maps because the old ones no longer fit the new UVs (`--keep-normal-maps` keeps them). **PS3 note (1.23.3):** stride-64 PS3 primitives keep either 8 (UV0+UV1) or 4 (UV0 only) bytes of UVs per vertex; the reader now picks the right one (fixes smeared body textures on e.g. Ryo's bike). **UV note:** Xbox 360, PC and PS3 models store V the other way round from Wii, so since 1.22.4 / 1.22.5 / 1.23.2 `sif-export` writes Xbox 360, PC and PS3 UVs unflipped and `zif360-import` / `zif-import` read them that way (OBJs exported from an Xbox 360, PC or PS3 model by an older version have upside-down UVs: export again). `wii2pc`, `pc2wii` and `pc2wii-new` flip V between the Wii and PC conventions. Tested on Amy and Ryo's bike (round trip and edits re-exported correctly); a replaced mesh and its new textures load in the game. Also in the GUI (Tools menu).

## zif-import (PC model geometry)
`python sasr_modtool.py zif-import Model.zif Model.zig <folder with the edited *_treeNN.obj> New.zif New.zig`

The PC counterpart of `sif-import` (export with `sif-export`, edit in Blender, import). Objects with the same vertex count and order only get their changed positions / normals / UVs rewritten (an untouched export gives a byte-identical file). An object with a different shape replaces the mesh: faces go to the primitive whose material they use, skin weights come from the nearest original vertices, tangents are recomputed, and a material name the model does not have takes the next unused primitive of the mesh, and when the OBJ has more materials than the mesh has primitives, new primitives are added to the mesh (any number of materials; materials you leave out simply empty their primitive). The Wii `sif-import` is still limited to the number of primitives. A `map_Kd` PNG that is not one of the model's textures becomes a new DDS texture (DXT1, or DXT5 if the replaced material's texture has alpha; mips generated, at most 1024 px - `--max-tex` changes that). **Placeholder meshes** (the PC Avatar's pink quad: no skin weights, a material without textures, on a real skeleton): replacing one with a body mesh turns it into a proper skinned mesh. The vertex layout and a normal-mapped skin material are copied from a skinned primitive of the same model, skin weights are generated from the distances to the skeleton's bones (the OBJ should be in the skeleton's T-pose, same size and position), the bone palette is built from the bones that receive weight, and the new texture from `map_Kd` is applied with a flat normal map. Weights are automatic, so fingers / shoulders may need touching up; a replaced mesh and its new textures load in the game. Also in the GUI (Tools menu). Models are exported with `sif-export` (PC, Xbox 360, PS3 and Wii; GUI: Tools > Export models) and skeletons / animations with `anim-export` (GUI: Tools > Export skeleton + animations); both already work for PC .zif/.zig. A replacement mesh has its own UV layout, so the old normal maps of the materials it uses no longer fit: they are swapped for a flat normal map (this removes the dark / red / white blotches; `--keep-normal-maps` keeps the old ones). Same-shape edits and replacement meshes were tested on Amy's PC files; not yet tested in the game.

## wii2pc (Wii model -> PC model)
`python sasr_modtool.py wii2pc Model.sif Model.sig Donor.zif Donor.zig Out.zif Out.zig`

Converts a Wii character/vehicle model to the PC format. The donor is the PC model of the same character (same trees, branches, materials and textures; its textures, shaders, skeleton and animations stay as they are). The Wii geometry (positions, normals, UVs, skin weights) is written into the donor's primitives, grouped by material name; face-morph primitives of the donor are untouched. Wii skin recipes are mapped to PC bone-palette indices (Wii blends use at most two bones, so a few seams are blended more coarsely than in the original PC file). Output is the decompressed PC form (u32 length prefix), like the files the game reads. Tested on Mii (geometry matches the original PC Mii on all 81 material groups); not yet tested in the game.

**`wii2pc --full [--anims wii|missing]` (1.44.0):** also converts the skeleton and the animations. The rest pose and hierarchy of the Wii trees are copied into the PC trees (same branch count), and every Wii clip (version 9, 8-bit keys) is decoded and re-encoded as a PC clip (version 6, 16-bit keys, same key times; the Wii's extra scalar nodes are dropped unless the PC clip had them). Clips are written over the old ones when they fit, else appended; clips that exist only on the Wii side are added to the clip table; empty placeholder clips on the Wii side keep the PC clip. `--anims missing` keeps all real PC clips and only fills the ones the PC file lacks. Tested on Mii: skeleton identical to the PC file, 218 clips re-encoded and read back with a worst key difference of 0.0003; this also fills the 3 `RevengeReady/On/Off` clips (tree 15) that are empty in the PC Mii. Not yet tested in the game.

## ps3-track-to-wii (experimental)
`python sasr_modtool.py ps3-track-to-wii Track.sif Track.sig Donor_Wii.sif Donor_Wii.sig Out.sif Out.sig [--ratio 0.4] [--max-tex 256]`

Converts a PS3 track (e.g. `doomeggzone_dlc_4p`) to the Wii format, using any Wii track (e.g. `BillyHatcher_Easy`) as the donor. The TRAK / PVD4 / COLI / LOGC chunks (waypoints, visibility, collision, object placement) are copied from the PS3 file. The donor supplies the cameras, item, locator and vehicle-light forests and all record templates. The PS3 track forest is rebuilt with the same trees, branches, hashes and transforms: geometry is decimated and re-encoded as Wii display lists, only the diffuse texture of each material is kept (CMPR, mips, 1-bit alpha for cut-out textures) and a simple light is baked into the vertex colours. Not converted: normal/specular/light maps, animations of the PS3 trees' own channels, lens flares, replay cameras (the donor's are kept). **Does not work yet:** every output tried so far crashed the Wii game while loading (the cause was not found; E/F-style tests with only one converted mesh did load). Kept for reference only.

## swu-skeleton (Wii U)
`python sasr_modtool.py swu-skeleton X.cpu.swu X.gpu.swu <outdir>` writes every skeleton of a Transformed Wii U (.swu) or PS3 (.sp3) package as a glTF (bone names, hierarchy, bind pose). The animation records ('ANIM' chunks, 30 fps) are a bit-packed compressed format that is not decoded yet.


### sbn-mii (Xbox 360 FrontEndScripts.sbn, experimental)

`python sasr_modtool.py sbn-mii FrontEndScripts_X360.sbn FrontEndScripts_Wii.sbn out.sbn` copies the Wii's Mii character (the `\MiiSelect.zif` block of `fe_charselscreen` and the `CHARACTER_MII` / Mii records of the leaderboards, license records, network game and track select scripts) into the Xbox 360 scripts. Mii takes the slot of the Avatar (the character count stays the same; adding a 24th character would shift the stack slots used by the compiled scripts). The script sizes, offsets and the package table are recomputed. The Xbox 360 game also needs a `MiiSelect.zif` in `Resource\Select` and the Mii in its racer data; untested in game.

## stz-add-atlas (1.29.0)

`python sasr_modtool.py stz-add-atlas in.stz atlas.png out.stz [--format DXT1|DXT3|DXT5] [--donor real_pc.stz --donor-atlas N] [--keep-existing]`

Appends a PNG as a new atlas texture to a PC/Arcade .stz (not mobile). With `--donor`, sprite entries (hash and UV) are copied from the donor's atlas N wherever the PNG has visible pixels in that rectangle, and point at the new atlas. Existing hashes are re-pointed unless `--keep-existing` is given. The sprite match depends on the PNG using the donor atlas layout, which is only partly true for some languages. Not tested in game.

## PS3 EDGE index streams (1.30.0)

`zif-ps3-import` now writes the index stream the way the game's own files do: triangles that share an edge with the previous one use the 2-bit codes 0-2 (one index instead of three), and the delta bits are packed to the smallest width. Triangle order may change (the set of triangles and their winding do not). `sif.decode_edge_indices` is the matching decoder and `sifps3import.encode_edge_indices` the encoder; every stream is checked by decoding. Set `sifps3import.COMPACT_INDICES = False` for the old plain stream. Only the index data is EDGE-compressed in these models: vertex data is stored raw. Untested in game.

## Transformed PS3 .sp3 meshes (1.31.0, preliminary)

`python sasr_modtool.py sp3-export-obj file.cpu.sp3 outdir` writes one OBJ per model record with triangles and positions (one `o segNN` object per mesh segment). Each segment has a 0x100-byte table of (size, pointer) pairs inside the model record; the index pair points 0x20 bytes before a Sony EDGE index stream (same format as the original PS3 models, vertices numbered in order of first use), and the position pair points 0x20 bytes before big-endian float3 positions (blocks over 0x4000 bytes are split in two pairs). UVs (1.32.0, heuristic): half2 values in the segments' vertex records in the .gpu.sp3 (pass `--gpu`, default is the matching `.gpu.sp3` next to the `.cpu.sp3`). The records follow each other in the model's GPU allocation, padded to 16 bytes per segment, but the record size (12 or 20 bytes) is not read from the file yet: it is picked by how smooth the UVs are over the mesh edges, so some segments (6 of the 22 car segments) get no UVs, and the avatar body has none (its GPU data is colour only). V is written flipped (1-v) like the other exporters. Not decoded yet: normals, skin weights; importing edited geometry back is not implemented. Checked on avatar_fe.cpu.sp3 only (the Avatar body and car look right in a wire plot; the small skeleton-model segments are probably not real meshes).

## Mobile (iOS/Android) .sif/.sig models (1.34.0)

`sif-export` (and the Model tab's export) now reads mobile `.sif`/`.sig` pairs directly: the files are `COMP` + u32 size + zlib, and unpack to the little-endian PC layout. Differences found: the vertex stream record is `[0, 0, stride, count, .zig offset]` with no declaration; vertices are float3 position, float3 normal, RGBA8 colour and (stride 36) float2 UV (stride 28 has no UV); materials keep `[slot count, slot array, name]` at +0x20 and the texture records are `[name, 0, 0, 0, .zig offset]` pointing at plain 32-bit RGBA DDS images. Export only: importing edited geometry back into mobile files is not implemented. Checked on Samba_SunshineTour (and its _low version).

`sif-export --scale 0.061` multiplies all exported positions (the mobile tracks come out very large). Textures with transparent parts now get a `map_d` line in the .mtl so Blender can link their alpha (1.34.1).

1.34.2: mobile models now export with V flipped (their UVs are OpenGL-style, bottom origin, like the Wii files); in 1.34.0/1.34.1 some textures (bunting, signs) came out upside-down.

## Mobile track to PC (1.35.0)

`sasr mobile-to-pc in.sif in.sig donor.zif donor.zig out.zif out.zig [--max-tex 1024]` converts an iOS/Android model (e.g. a track)
into the PC `.zif`/`.zig` layout. Geometry, normals, UVs and textures are rebuilt as PC vertex streams; materials are copies of one
static donor material (taken from any PC model, e.g. a character) with the mobile diffuse texture and a flat normal map.
**Untested in game**: PC tracks need more than geometry (track logic, collision, extra chunks) which mobile files do not contain,
so treat the output as a model to import/inspect rather than a playable track.

## PC track collision, COLI (1.36.0)

A PC track `.zif` holds these chunks: `TRAK` (waypoints / racing line tables), `FORE` (render geometry), `PVD4` (visibility),
`COLI` (collision), `LOGC` (game logic). `COLI` is fully decoded (see `sasr/colibuild.py` for the layout): welded vertices,
triangles with a floor/wall flag and a surface hash, triangle normals and an octree (max 50 triangles per cell, depth 6).
Rebuilding the reference track's octree from its own triangles reproduces the original node, leaf and reference counts and lists exactly.

- `sasr coli-export-obj track.zif out.obj` - view the collision mesh in Blender.
- `sasr coli-replace track.zif mesh.obj out.zif [--scale S]` - build a new collision chunk from an OBJ and put it into the track
  (triangles facing up become road, the rest wall; every surface gets the reference track's road/wall hash).

`TRAK` and `LOGC` are not generated yet, so a mobile track still cannot become a complete PC track.

## Mobile track to a complete PC track (1.37.0, experimental)

`sasr mobile-to-pc-track in.sif in.sig donor.zif donor.zig out.zif out.zig [--scale S] [--reverse] [--checkpoints N]` (needs `pip install scipy`)
builds a PC track file with the chunks a PC track has: `TRAK`, `FORE`, `COLI`, `LOGC`.

- Render geometry: as in `mobile-to-pc`, scaled so the road is about 35 units wide (the PC tracks' width); `--scale` overrides.
- Road: found through the asphalt materials; a centre line is walked along it, smoothed, resampled every 19.4 units and the road edges
  are measured across it. Node 0 is the node closest to the mobile start-line material.
- `COLI`: octree collision built from the solid-looking triangles near the road (road and verges become floor, the rest wall).
- `TRAK`: waypoint nodes, cross-sections, racing line, start line and evenly spaced checkpoints (layout in `sasr/trakbuild.py`).
  Several floats (AI speed hints, a few racing line fields) are only approximated; branches/shortcuts and item boxes are not generated
  (`LOGC` is empty). `PVD4` (visibility) is left out.

This has never been run in the game. If it does not load, the loading-screen crash tells which chunk the game dislikes; please report it.

## ssrt-to-pc (X360/PS3/Wii SSRT -> PC)
`ssrt-to-pc MissionParams.dat out.dat --ref MissionParams_PC.dat` byte-swaps a big-endian SSRT sheet file to the PC layout and adds the fields only PC rows have
(TournamentParams 0x244EC398 = "none"). Values from the source file are kept. Untested in game.

## 1.38.0
- `ssrt-to-pc`: big-endian SSRT sheet file (X360/PS3/Wii MissionParams.dat etc.) -> PC.
- X360 -> PC `.stz` conversion: fixed the byte order of the TEXT-object flag word (garbled mission descriptions in fe_missions / Loading).

## 1.38.1
- Wii `.stz` textures: format 0 (plain CMPR, no alpha plane, e.g. 640x480 backgrounds) can now be previewed, extracted and replaced.

## 1.38.2
- Wii `.stz` textures: format 1 (CMPR colour plane + a second CMPR plane carrying the alpha in its green channel, e.g. the SEGA splash logo) can now be previewed, extracted and replaced.

## 1.39.0 - Xbox 360 button prompt on PC (exe-xinput-buttons, experimental)
`exe-xinput-buttons game.unpacked.exe out.exe` patches the *unpacked* Steam executable (remove the Steam DRM first, e.g. with Steamless) so that the in-race
item prompt shows the Xbox 360 green A (idle / burst / A + HOLD!) while an XInput pad is connected, and the generic ACTION BUTTON sprites otherwise.
The prompt's sprite hashes live in a table at 0x6F0B10; a small routine in the unused end of .text rewrites it once a second (XInputGetState for pads 0-3).
Needs the retail CommonHud atlas (it holds both sprite sets). Other prompts (pause/controls screens, tutorials) are chosen by the scripts and are not changed.

## 1.40.0
- Transformed PS3 `.sp3` models: the vertex record size and attribute layout are now read from the file (`sp3mesh.vertex_format`) instead of being guessed from the UV smoothness. Each segment's config block points to a vertex format description (record size 4/8/12/20 bytes, one 8-byte entry per attribute) and holds the offset of its vertex block in the model's `.gpu.sp3` allocation. UVs are the half2 attribute with semantic 8.

## 1.41.0
- New GUI tab **Sonic & All-Stars Racing Transformed**. PS3 (.cpu/.gpu.sp3): asset list, extract textures, import edited textures, export models to OBJ with UVs. Wii U (.cpu/.gpu.swu): contents list, extract textures + models, skeletons to glTF, texture export/import. Choose either file of a pair; the partner is found automatically. Output is shown in a log box on the tab. The old Tools-menu entries still work.

## 1.42.0
- `.abc` sound banks of the **PC** version (e.g. `Com_Eng.abc`) can now be unpacked and repacked (GUI `.abc` tab, `abc-unpack` / `abc-pack`). A PC bank is a chain of mono Microsoft-ADPCM WAVE streams, each starting on a 0x40 boundary. Streams are written as `stream_NN.adpcm` (the raw stream) plus `stream_NN.wav` (preview). Edit a WAV and `abc-pack` re-encodes it as MS ADPCM at the original sample rate (a longer one must fit its slot, or use compact mode); an unedited bank repacks byte-identical. The decoder matches ffmpeg sample for sample. Note: these files' RIFF size field leaves out the `pada` chunk, so stream ends are found from the `data` chunk, and re-encoded streams keep that convention.

## 1.42.1
- `.abc` repacker: longer audio is allowed. GUI checkbox "Allow longer streams (later streams move back)" (on by default) and `abc-pack --grow`: a stream that no longer fits its slot keeps its offset, only the streams after it move back as far as needed (alignment kept) and the file gets longer. Without it a too-long stream is still refused, because the game may refer to sounds by offset (Wii banks do). Whether the PC game finds moved streams was not tested.

## 1.42.2
- `.abc`: PC banks whose streams are not on a 0x40 grid are now split by skipping the zero padding. Every rebuilt bank is checked: it must split back into exactly the same streams, otherwise the tool refuses to write it and says so, instead of saving a bank that shows fewer streams.

## 1.42.3
- `.abc`: the game finds streams by their offset (a test bank with a moved last stream played every stream except that one). New default **Keep offsets** (GUI checkbox, `abc-pack --fit`): every stream stays at its original offset. A PC stream that is too long for its slot gets a few milliseconds cut off its end (8 ms fade-out, reported in the log); only the LAST stream of a bank may be longer, the file simply grows. "Allow longer streams (later streams move)" is still available but is now off by default. Non-PC banks are still refused when a stream does not fit.

## 1.42.4
- X360 prototype -> PC `.stz`: the second layer of the mission name on the front card in `fe_missions` was drawn a second time at the wrong size over the first (the prototype has description-style words 10/11 on those four text objects). The converter now gives a text object that disagrees with a clear majority of the objects showing the same string the majority's style (`x360pc._unify_text_styles`, also `pcstz.unify_text_styles` for already converted files). The four objects now equal the retail PC file's.

## 1.46.0
- Wii U model replacing from an edited **OBJ** (`swu-import-obj cpu gpu model.obj out_prefix [--model name] [--fit]`, GUI: Wii U > "Replace model from edited OBJ…"). Workflow: `swu-extract` (or the GUI's Extract button) -> edit the `models/*.obj` in Blender -> import -> `<out>_new.cpu.swu` / `<out>_new.gpu.swu`. Objects/groups named `prim0`, `prim1`... go to that primitive of the model (other names are numbered in order, extra groups merge into the last primitive); triangles, quads and n-gons are accepted. The model is taken from the OBJ's file name (as written by swu-extract) or `--model`. Vertex colours come from `v x y z r g b` lines, else from the material's `map_Kd` texture sampled with the OBJ's UVs, else from the nearest vertex of the old model (so an unedited export keeps its colours). UVs that swu-extract generates for models without UVs (one per triangle corner) are ignored and the vertices are welded again; an unedited export gives back the same vertex and triangle counts.
- Works for models with one vertex buffer set (avatar mesh, avatar skeleton, rc_avatar*, missile); the car/boat/plane/transformer models use two sets and are refused with a message. The vertex writer now follows the model's own vertex declaration (float or half normals, tangent only when present). Experimental: checked by re-reading the result, never in the game.

## 1.46.9
- New `sif-copy-forest sif donor_sif out_sif [--forest NAME]`: copies a whole forest from a donor Wii .sif into another one (default `vehiclelights.Forest`, the vehicle light rig: an ambient light and a "sun" light; e.g. RouletteTest has it, programmer_track does not). The forest library gets a new entry and the relocation chunk is extended; the other chunks stay byte-identical. Whether the game uses it for lighting is untested.

## 1.46.8
- Wii OBJ import (`sif-import`, Wii menu) now works with **track** `.sif/.sig` files (TRAK / FORE / COLI / LOGC chunk layout, e.g. RouletteTest): moved vertices, rebuilt meshes (different vertex or face count) and several forests. The other chunks (TRAK, COLI collision, LOGC) are copied byte for byte, so the collision does NOT follow edited geometry. Also: a mesh whose face count changed but whose vertex count did not is now rebuilt instead of being ignored. Never tried in game.

## 1.46.7
- .stz tab: new **Open .star (Mobile)…** button (also File > Open and drag-and-drop for `.star`). Lists every texture of the file (shared pages and both sets x six languages): preview, Export PNG and same-size Replace. The Text strings tab gets a "Language table" box (A_EN ... B_US) so edits and strings import/export only touch the chosen language; the Raw blocks tab lists the 30 entries (export / replace). Save writes a new .star (blocks are re-compressed, so the file size differs from the original). Never tried in game; keep a backup.

## 1.46.6
- `.star` textures: the large (1024) pages now decode too; the row-width search covers 40-100 % of the nominal width and the height is capped at the nominal height.

## 1.46.5
- Mobile `.star` files (global, carousel, carousel_ingame, challenges, char_sel): new `star-extract` (PNG textures + one strings_<set>_<lang>.txt per language table) and `star-import-text` (write a copy with one language table replaced from the edited text file). The container is a table of gzip blocks around the usual INFO / PTEX / FONT / TEXT objects; pixels are plain RGBA8 in GPUC blocks. Two sets (A, B) x six languages (EN, FR, DE, IT, ES, US). Textures after the first of a page are stored with their own cropped width (not in the file): it is found by looking for the row width that makes the picture smooth, which decoded every page of the five sample files correctly. Never tried in game.

## 1.46.4
- .stz "Text strings" tab: new Search box above the list. It filters the strings as you type (text, hash or # number, case-insensitive); Clear / Esc shows everything again. Edits made while filtered still apply to the right string.

## 1.46.3
- Wii U OBJ import: fixed two record fields that made the avatar mesh draw as huge stray triangles. Every primitive's indices now start on a multiple of 16 (zero padded, as in the game's own file), and the vertex count is written only where the primitive really stores it (it was also written over a different field in parts 1-4).

## 1.46.2
- `swu-import-obj` with no `--map` and no `prim0`..`prim4` object names now uses the same default as the FBX import: names containing body / shoes / trousers / shirt go to parts 0 / 1 / 2 / 3 and everything else (head, hair, glasses, hats...) to part 4. `--map` accepts `*=4` for "everything else". A model with one material per clothing item (like the 360sona) can be imported as it is: every material's texture is sampled with the OBJ's UVs into vertex colours (needs the `.mtl` with `map_Kd` and the PNGs next to the OBJ). The "one UV per corner" workaround now applies only to OBJ files written by `swu-extract`, so UVs of your own OBJ are always used. Because the result is vertex colours, fine texture detail (faces, prints) is only as sharp as the vertex density.

## 1.46.1
- `swu-import-obj --map "body=0, shoes=1, shirt=2"` (GUI: asked after choosing the output name): sends OBJ objects/groups, or their `usemtl` material names, to the primitives you name, so an OBJ with any number of objects or materials can be fitted to the model's parts. Several names can go to the same primitive (they are merged); primitives that get nothing stay as one invisible triangle. The tool lists the objects and materials it finds in the OBJ. This does not add real new parts, materials or textures: the avatar mesh keeps its 5 parts and its material, colours are baked into vertex colours as before.

## 1.45.4
- The PS3 OBJ import (`zif-ps3-import`, GUI button "Edited OBJ → PS3 .zif/.zig…") is switched off until further notice: every rebuilt mesh, even an exact copy of Shadow's own, still freezes the game after the loading screen. The cause is not found yet. The module `sasr/sifps3import.py` stays in the package for research (its index encoder now reproduces all 162 original Shadow streams byte for byte).

## 1.45.3
- PS3 importer: fixed the EDGE index stream encoder (game froze with SPU "Invalid code"). Streams now use the minimal delta bit width (max 12, like the game's own) and a non-negative delta offset; before they wrote 16-bit/0xFFFF values the SPU decoder cannot handle.

## 1.45.2
- (corrected) the side stream (segment table +0x14) is an ABSOLUTE .zig offset even in a forest with a GPU base; only the UV records (+0xEC) and textures are relative to the base. The first 1.45.2 wrote it relative, which sent the game to the wrong data.
- PS3 model import (`zif-ps3-import`, GUI "Import OBJ into PS3 .zif"): offsets in the .zig are stored relative to the forest's GPU base (word 3 of the forest entry; 0x17000 for `shadow.Forest` in the Shadow prototype, 0 in forests of other files). New vertex records, side streams and textures were written with absolute offsets, so in a forest with a base the game read the wrong data (freeze after loading Roulette Road with Shadow replaced by Rayman). They are now stored relative to the forest's base, and the side stream is read with the base added. Round trip on the Shadow prototype (all 102 big primitives rebuilt) gives the same positions and UVs. Untested in game.
- The new .zig is padded to a 4 KB multiple like the originals.
- `pc2ps3-tex` (PC textures into a PS3 .zif/.zig): when the .zig has other data between the textures (prototype layout) the textures are written in place, or appended if they do not fit, instead of rebuilding everything after the first texture.

## 1.45.1
- PS3 prototype `.zif/.zig` textures (`model-tex-export`, texture import, GUI): the textures came out as noise because the data offsets in the descriptors do not count some data in the `.zig` (0x17000 bytes in the Shadow prototype), so every texture after it sits that much later. The tool now finds those shifts from the pixel data (smoothness of the biggest textures plus a check that mip 1 matches a down-scale of mip 0), applies the shift to each texture (shifts never decrease along the table) and uses the corrected offset for export and import. All 37 Shadow textures now decode (DXT1/DXT5, and the A8R8G8B8 ones: fur, smoke, normal map). Files whose descriptors already fit are untouched. The scan takes about 15 s per file. Import writes to the corrected location (untested in game). The same correction is applied in the model OBJ export (`sif.export_obj`, GUI "Export models"), which names the textures; that path now also decodes the A8R8G8B8 ones (fur, smoke).

## 1.45.0
- Wii U model re-import (experimental): `swu-import-fbx cpu gpu model.fbx out_prefix` (GUI: Tools > Wii U > Replace avatar model from FBX) replaces the avatar mesh (`se_entity_avatarmesh`) of a Transformed Wii U `.cpu.swu/.gpu.swu` with a binary FBX (bind pose; scaled to the old model's height). The original mesh is vertex coloured and has no UVs, so the FBX textures are baked into vertex colours. Writes `<out>_new.cpu.swu` / `<out>_new.gpu.swu`. Only re-read by the tool, never run in the game. New `sasr/fbxread.py` (binary FBX reader) and `sasr/swuimport.py`.

## 1.44.15
- Wii U `swu-extract`: each OBJ now has a `.mtl` next to it with the materials the model lists, and their textures (diffuse / albedo / gradient -> map_Kd, specular -> map_Ks, normal -> map_Bump, paths to the exported `textures` folder). A model with a single material gets `usemtl` on every part. For models with several materials the per-part assignment is not found yet, so the parts are left unassigned and the materials are listed in a comment. PS3 `sp3-export-obj` does not write materials yet.

## 1.44.14
- Transformed OBJ export (PS3 `sp3-export-obj`, Wii U `swu-extract`): every face now carries texture coordinates. Meshes whose file stores no UVs (all zero, e.g. the avatar body) get a generated box projection instead of none. Fixed texture-coordinate numbering when only some segments of a model had UVs (later segments pointed at the wrong `vt` lines).

## 1.44.13
- X360 .stz: small textures (64x64 / 128x64 DXT, e.g. the Metal Sonic / Mecha Sonic icons in the DLC) no longer raise "index out of bounds"; tiled surfaces are padded to 32x32 blocks and the decoder now reads the padded span.

## 1.44.12
- .xpac extraction: entries of unknown name are now recognised as `.stz` (the check needed 0x48 bytes but only 16 were read, so they came out as `.bin`).

## 1.44.11
- .xpac extraction now honours the entry's compression flag: entries stored as one zlib stream (flag 1; the patch1 `.sbn`, `.dat` and two `.bin` entries) are unpacked to their real content instead of being written as raw zlib data. Their stored size is also what decides whether an entry lies inside a cut sample, so the complete `patch1.xpac` sample now extracts all 39 entries with no "cut" note. Repacking writes entries uncompressed (untested in game).

## 1.44.10
- X360 `.stz` files in the DLC / loading-screen layout (`DoomEggZone_Dlc_<lang>.stz`, `fe_character_select_metalsonic_<lang>.stz`: PTEX in slot 0, GPU textures in slot 2) now show their images in the .stz tab and can be extracted and replaced. Converting these to PC .stz is not supported yet.

## 1.44.9
- `xpac`: names `SumoToolResources/TrackIntro/Track_Intro_DeathEgg_<EN|FR|GE|IT|SP>.stz` (Doom Egg Zone track intro).

## 1.44.8
- `xpac`: names `SumoToolResources/fe_character_select_metalsonic_<EN|FR|GE|IT|SP>.stz` (the Mecha Sonic character-select texture files in the DLC pack).

## 1.44.7
- GUI: removed "Convert Xbox 360 .stz → PC .stz…" from Tools (the button on the .stz tab remains).

## 1.44.6
- GUI: "Convert X360 .stz → PC .stz…" button on the .stz tab; removed the PC .stz unpack/repack and batch .stz extract entries from Tools; removed the "No template found for" note after audio conversion; Wii .stz texture formats 0/1/2 are all shown as "CMPR".

## 1.44.5
- GUI: removed the three "Batch" audio entries from the Tools menu and the "Use original .was/.msa files as templates?" question (the batch buttons on the .was and .msa tabs remain).

## 1.44.4
- `zif-import` / PC mesh replacement: the old primitive bounding volume is kept unless the new mesh's sphere is bigger (a tight new box made replaced models, e.g. Fry over Ryo, vanish for about half a second at the start of the victory scene).

## 1.44.3
- `wii2pc`: the original PC bounding volumes of the primitives are kept (they were replaced by tight boxes before; the PC Mii and its car then vanished for about half a second at the start of the victory scene).

## 1.44.2
- `mii-colour Mii.zif Mii.zig out.zif --rgb R G B`: sets the PC Mii's body colour (diffuse colour, floats 2-4 of the `WiiMii` materials; the default green is 0.2 0.7 0.3).

## 1.44.1
- `lod-lock Model.zif out.zif [--trees 1,3,4,5,6]`: LOD branches always show their first LOD (switch distance set to infinity). Used for the Mii so the victory scene does not show the capsule LOD.

## 1.44.0
- `wii2pc --full`: skeleton + animation clips as well as the model (see wii2pc).
- Fix: `sbn-add-character` / `splice` now also relocate script header word 7 (the cause of the 1.43.4 crash).

## 1.43.4
- `sbn-add-character in.sbn out.sbn [--name ryoforklift]`: adds `character_ryoforklift` (racer hash of "ryoforklift", 04f8af71) to the racer -> "character_x" table in the `fe_game_bridge` script of a big-endian FrontEndScripts.sbn (Wii / Xbox 360 / PS3); the table is closed by a call whose argument count (2 per item) is raised by 2, and the script header / function offsets are shifted. Only that table gets the new item; the CHARACTER_ table of fe_leaderboards already has a hash-only placeholder for it. Untested in game.

## 1.43.3
- `abc-to-pc --layout retail.abc --only 0,2,9`: only those stream numbers come from the source, every other stream stays the retail PC stream byte for byte.
- `.abc` convert to PC: optional **retail PC layout** (GUI question / CLI `--layout retail.abc`): stream i is written to the offset and slot of retail stream i and the file keeps the retail size, a longer stream gets a lower sample rate. Without it the streams are packed back to back, which does NOT match the offsets the game looks sounds up by (some sounds then do not play).
- `.abc`: new **Convert to PC .abc** (GUI button on the .abc tab, CLI `abc-to-pc in.abc out.abc`): every stream of a PS3 (ATRAC3), Wii (DSP) or Xbox 360 (XMA2) bank is decoded and re-encoded as a PC mono MS-ADPCM stream with the retail PC header (same stream order, same sample rate, whole-stream loop entry like the retail PC banks), on a 0x40 grid. Checked on the PS3 `fe.abc` (25 streams) and `sfx\\fe.abc` (15 streams): all decode back to the originals (about 21-23 dB worst case, normal for 4-bit ADPCM). NOTE: the game finds streams by OFFSET, and the converted bank has its own offsets and size, so it only matches whatever table points into the bank if that table was made for this layout; untested in game.
- Prototype CommonHud (Wii, 16:9): same item-box fix as the PC files (the `MISION_HUD\\PIP_PARENT` timeline of the 16:9 files has 19 keyframes instead of the 6 of the 4:3/retail files; replaced in place, records keep their offsets). Done with a script, not part of the tool; untested on Wii.

## 1.42.5
- `.abc` (PC): a bank is read by the game at its ORIGINAL size: a replaced last stream that was longer than its slot (so the file had grown) played fine up to the old end of the file and then made loud corrupt noise. "Keep offsets and size" now also applies to the last stream and keeps the file size exactly. A WAV that is too long for its slot is encoded at a LOWER SAMPLE RATE (the whole sound is kept, only the top frequencies go; the rate is written to the stream's header and loop info), down to 16 kHz, and only then is the end cut (8 ms fade-out). The GUI status line / `abc-pack` log say what was done. Needs the game to honour each stream's own sample rate (the original streams already differ slightly: 48000-48022 Hz); untested.

## 1.47.0
- New `wii-track-data` command: reads a Wii track .sif/.sig (tested on CasinoPark_Hard) and writes the camera, lap and collision data as OBJ / CSV / text into `<name>_trackdata`:
  `collision.obj` (+ `collision_surfaces.csv`) from COLI, `waypoints.csv` / `racing_line.obj` / `lap_objects.csv` / `lap_objects.obj` from TRAK, `cameras.csv` / `cameras.obj` (ReplayCam, ReplayCamRadius, ScenicCam branches of cameras.Forest), `logic.txt` (LOGC dump).
- Read only; the Wii OBJ import still copies TRAK/COLI/LOGC unchanged.

## 1.47.1
- New `mobile-to-wii-track` command (`sasr/wiitrackbuild.py`): mobile track .sif/.sig -> Wii track .sif/.sig, using a Wii track (e.g. CasinoPark_Hard) as the donor for record templates and the other forests.
  The mobile meshes (with their branch transforms) and textures become a new `track.Forest` (textures max 256 px, CMPR); TRAK (waypoints, racing line, start line, 7 checkpoints) and COLI (collision) are generated from the road geometry with the PC generators written big endian (trakbuild/colibuild got an `EN` byte-order switch; the TRAK colour bytes are now written as bytes); LOGC is empty.
  The mobile Sunshine Tour road is an open "C", so a link road along a Hermite curve closes the lap. `--scale` (default: road width 38), `--ratio`, `--max-tex`, `--mountains`, `--reverse`, `--no-camera-anim`.
  The donor's ReplayCam / ReplayCamRadius / ScenicCam transforms are re-placed along the new racing line; the donor's 300-frame camera animation is kept (variant A) or switched off (`--no-camera-anim`, variant B). The animation key format is not decoded, so no new camera animation is authored.
- `walk_centreline` got an `open_end` mode; `ps3track.Conv` accepts a template tree index and no untextured template.

## 1.48.58
- `xpac-info` / `xpac-extract`: the Xbox 360 demo's `Audio.xpac` (15,691 entries) is now fully named - the tool carries the list of game file names (`data/x360_filenames.txt.xz`) and matches it by path hash.
- `zif-import`: an OBJ can now come with a `<name>.skin.npz` next to it (arrays `ids` / `w`, one row of 4 branch ids + weights per OBJ `v` line). The weights are used as they are and the mesh's bone palette is rebuilt from them, instead of taking weights from the nearest original vertices (used for the Big the Cat -> Peter Griffin conversion, whose own skin weights were mapped onto Big's bones).
- `stz-strings-into base.stz source.stz out.stz` (PC): copies the strings (matched by hash) of one .stz into another .stz of the same screen and leaves everything else (fonts, sprite sheets, object hashes) as in the base. Used to put the X360 prototype tutorial text into the retail PC tutorial files, because a straight `stz360-to-pc` conversion of the prototype tutorial crashed the retail exe (access violation in the object-table relocation, exe+0x22e580). Untested in game.
- `sif-cutout` (Wii): gives pictures that are already in a model (a swapped-in character's eyes, strings) a 1-bit transparent background rebuilt from the picture itself (`--mode black` for pictures on a black background, `--mode outline` for outline-shaped masks) and switches the materials that draw them to alpha blending (SRCALPHA/INVSRCALPHA, flag bits 0x880 cleared, like the game's own shadow materials). Fixes eyes drawn on a black rectangle on the Wii Strong Bad swap. Untested in game.
- Panzer Dragon conversion: instanced scenery is now kept up to `INST_RADIUS` (250 units) from any drivable route instead of 60, and only the copies within 60 units of a route contribute collision.
- `spc-to-pc-track`: instanced prefabs modelled away from the origin (bounding box centre >= 30 units out) are placed around their bounding box centre; measured on this track the instance translations then land on the road, applying the matrix to the stored positions does not.
- `spc-to-pc-track`: reads the per-segment instance matrices from the model's render command stream (`spc.model_instances`), so the scenery prefabs (cliff trees, citadels, rocks, pillars, statues) are placed where the game draws them instead of piled at the origin; only copies within 60 units of a drivable route are kept (untested in game).
- `spc-to-pc-track`: collision is kept along every car-drivable route of the .navpc (shortcuts), not just the main racing line; prefab pieces stored at the origin (trees, citadels, flags, destruction pieces; their placement isn't decoded) are left out instead of being drawn in the wrong place.
- `spc-to-pc-track`: collision now keeps big road / bridge triangles (windowed by their nearest sample, not their centre); props (`se_entity_*`) only contribute their non-vertical faces to collision; the scaffold-bridge file keeps its world-space deck and drops the destruction pieces piled at the origin (these replace the earlier blanket skip of effect models; only the Shelcoof ship is skipped).
- `spc-to-pc-track`: effect / destruction entities (`*fx_entity`, `levelfx`, `destructionpiece`: scaffold-bridge pieces, the Shelcoof ship) are left out: the game only shows them animated when triggered, so at rest they floated around the start.
- `spc-to-pc-track`: collision triangles that hang inside the drivable corridor above the road (creatures, gates, props) are removed so they can't block the road.
- `spc-to-pc-track`: the invisible road-edge walls are skipped wherever drivable floor continues just outside the edge (shortcuts, side paths).
- `spc-to-pc-track`: fixed the garbled geometry. Per-segment index/vertex counts now come from the sector record, and segments with several sectors (most of the road) are read too. Big materials are split into several primitives for the PC format's 16-bit limit (untested in game).
- New `zif-remove-bone`: remove a leaf bone from a PC model tree (rig, bone palettes, its keys in all clips) plus the primitives of chosen materials (e.g. Amigo's hat). Untested in game.
- New `spc-to-pc-track`: Sonic & All-Stars Racing Transformed track (`.cpu.spc` + `.gpu.spc` + `.navpc`) -> PC (original game) `.zif/.zig`. Uses the level models and diffuse textures, the car-only racing line of the navigation file, and generates collision, lap data, cameras and item boxes like `mobile-to-pc-scratch`. Only the car lap is built (Transformed tracks branch for boat/plane); animated props are not placed. Untested in game.
- Collision builder: octree is coarsened automatically when a mesh would need more than 65535 nodes.
- X360 packfile.xpac: names for the `Tracks/<track>_<easy|medium|hard>_PCRT_SH_Data.zif/.zig` files and `Tracks/JSR_Traffic.zif/.zig` (50 more entries named).

- `.xpac` unpacking now gives the Xbox 360 per-track shader caches their real names: `ShaderCache/<track>~46_0.VScache` and `ShaderCache/<track>~65_0.PScache` (every difficulty and `_4p` variant, the three arenas, `podium`). The names were recovered from the name hash against the track list of the PC `ShaderCache/*.sc` files.
- `.xpac` unpacking now names compiled Xbox 360 shader libraries `.fxo` (entries that contain `ps_3_0` / `vs_3_0` and the shader compiler version) instead of `.bin`.
- New command `guess-names`: guesses the file names behind `.xpac` name hashes. `python sasr_modtool.py guess-names 0090AE05 7EFC3B8B` or `guess-names --xpac packfile.xpac` (every entry the tool cannot name yet, with the extension taken from the content). The game hashes the path back to front, so the tool tests folder / word / word / extension combinations by meet-in-the-middle (millions of paths per second) and ranks the hits. Add `--from default.xex` (or any exe / `.dat` / `.sbn` / `.xml`) to pull words and folders out of its strings, `--words my.txt` for your own guesses, `--folder` for extra folders, `--wide` for the big built-in name tables. A hit is only a candidate (32-bit hashes collide and the hash ignores case), so trust high scores that fit the content.

- `.xpac` unpacking now names unnamed entries `.tso` when they start with the TSO header (u16 203, then group/object counts), in either byte order, so Xbox 360 `TSOData` entries no longer land in `Unknown` as `.bin`. `tso-dump` reads the big-endian (X360) variant too, assuming the same field layout as PC (untested on real X360 files).- New `exe-cmdline <exe|main.dol> [-o list.txt]`: lists the debug command-line options built into the game executable (works on the PC .exe, also the steamless one, and on the Wii prototype `main.dol`): option, value type, internal variable, help text. 29 on PC, 27 on the Wii prototype. Includes `-mode <time_trial|race|split_screen|mission_mode|model_viewer|ai_test|network_test|traffic_test|car_viewer|tso_viewer>`, `-track`, `-car`, `-num_laps`, `-unlock <1|2|3|4|5 - all|racers|tracks|missions|extras>`, `-miss_unlock <to mission index>`, `-debug_hud`, `-autotest`... Read only. Whether the retail builds still act on them is untested.
- `x360-to-pc-model`: version 4 animation clips (the ones with extra key entries / extra nodes) now convert. Fixes "animation clip at 0x1D53C does not tile its data" on the AllGadgets Xbox 360 prototype: the bit-3 channel of an extra node owns 3n+1 float keys, version 4 tables may start with 2-6 extra u16 and may be followed by extra key entries (7 floats per key); a clip whose layout still does not tile is swapped word by word as a whole. Untested in game.
- New `spc-skeleton <x.cpu.spc> <outdir>`: extracts every skeleton of a Sonic & All-Stars Racing Transformed PC `.cpu.spc` (record 0x00B85A11, "SKEL") as a `.glb` (bone names, hierarchy and bind pose as nodes + a skin with inverse bind matrices computed from the pose) and a `.txt` list (index, parent, name). Tested on `gum_fe.cpu.spc` (Gum: 55 bones, camera: 1, vehicle locators: 25). Same axes / scale as the `spc-extract` OBJs (the bones fit the extracted Gum mesh). With the `.gpu.spc` next to the `.cpu.spc` it also writes `<name>_skinned_<offset>.glb`: the mesh (all segments, UVs, diffuse textures embedded) with JOINTS_0/WEIGHTS_0 bound to the skeleton. Every mesh segment stores its own bone palette (inverse bind matrices + u16 skeleton bone indices) after the descriptors at the end of the model record; the matrices equal the inverse bind poses of the skeleton, which is how the mapping was verified (Gum: 12 segments, all palettes match). Untested in game / in a DCC beyond a glTF validator.
- GUI (Tools, Convert): new "Wii .sif/.sig (model or track) → PC .zif/.zig…" button. It runs `wii2pc` (Wii geometry and textures into a copy of the PC .zif/.zig of the same model or track, which acts as the donor); for a model it asks whether to also convert the skeleton and animations (`--full`). A Wii track needs the PC version of the same track as donor, which keeps its collision, lap data and cameras. Not tested in the game.
- `mobile-to-wii-track`: the new track.Forest is bigger than the donor's and grew over the forest behind it in the file (vehiclelights.Forest, the light rig), leaving a garbage forest header: the game then relocated random data as pointers right after loading (found with the next Dolphin log: invalid reads in the forest-library loader). The donor's light rig is now appended behind everything and the library entry re-pointed.
- **Wii tracks/models: no material is shared between primitives any more** (`sasr/wiiunshare.py`, applied at the end of `mobile-to-wii-track` and `sif-import`). A Dolphin log of the converted Sunshine Tour showed the game crashing right after loading the .sig: it relocates a material's slot-table pointer once per primitive that uses it, so a material shared by two primitives (20 of 24 were) was relocated twice and pointed at garbage. Retail files never share a material, slot table or slot record (texture records may be shared). Extra primitives made for extra OBJ materials also get their own copy.
- `mobile-to-wii-track` rebuilt for Samba_SunshineTour with the current collision/TRAK writers; new `forests-remove`-style helper `sifcopyforest.remove_forests` (used for the "no camera data" variant: the game then uses its default camera, like RouletteTest which has no cameras.Forest).
- **`mobile-to-wii-track`: the track forest now gets its tree-group list** (`sasr/wiigroups.py`). Every Wii track forest (Seaside, Casino, Roulette test, Particle test) lists "tree groups" in the third count/pointer pair of the forest header (+16/+20); the converted Sunshine Tour had none, loaded fine and drew nothing (the Dolphin screen showed only the item boxes and particles). The group list is `7db85a90` (empty) and `c62ea9f3` (all trees, hashes sorted), like Seaside Hill.
- `mobile-to-wii-track`: the LOGC now re-places the three lap gates on the converted road by default (`logc_mode="gates"`, was "boxes"). The first gate (the start line) was still at the Casino Park coordinates (-549, -84, -108) and the karts were placed from it: they spawned far away from the track and fell (Dolphin screenshot of the converted Sunshine Tour: track drawn, karts falling).
- `mobile-to-wii-track`: the TRAK now has the Wii lap objects (start line, 3 checkpoints of kind 3 and the 8 starting-grid slots of kind 4, via `trakbuild.wii_objects`) instead of the PC-style kind 0x11 checkpoints. Without grid slots the game has no starting grid and the karts spawned at the wrong place (Dolphin test with a huge collision plane: karts landed and drove, but far from the track).
- `mobile-to-wii-track`: invisible barrier walls along both road edges of the generated collision (400 triangles for Sunshine Tour; surface hash `30d13d2d`, the huge near-vertical boundary walls Casino Park and Seaside Hill have; 70 units high, 40 below the road, facing the road). `--no-barriers` switches them off. Respawn: no respawn data is written yet - the game's respawn rule (kill volume / surface type) is not decoded.
- `mobile-to-wii-track`: travel direction fixed in the TRAK. The retail v8 files (Particle_TestTrack measured on all 661 waypoints) hold the TRAVEL direction in the waypoint, its cross-section plane and the lap objects, and the LOGC start heading equals the start waypoint (Seaside Hill). The converter wrote the opposite direction into the cross-section planes, the start waypoint, the start line and the 8 grid slots (build_nodes returns the reverse of the driving direction), so the AI karts steered by inverted planes and the karts were placed facing backwards. `trakbuild.build_trak(..., travel_fwd=True)` writes the travel direction everywhere (the older v6/v7 based pipelines are unchanged).
- `mobile-to-wii-track --flip-direction`: drives the converted lap the other way round with the SAME start line (waypoints in reverse order, start line, checkpoints, grid slots and item boxes follow). Needed for the converted Sunshine Tour: with the travel direction as built (grid slots = travel direction) the karts stood facing, and the AI drove, against the mobile course direction.
- **Track Studio** (`python sasr_track_studio.py [track]`, `run_track_studio.bat`, or `track-studio`): a viewer / editor for Wii (.sif/.sig) and PC (.zif/.zig, also zlib-compressed ones) tracks. 3D orbit and top view of the visual model, collision, racing line with road edges, start line / checkpoints and cameras. Edit mode: click and drag racing-line points and cameras, edit values, insert / delete waypoints, make a waypoint the start line, reverse, smooth, snap to the collision floor, scale, change the road width; draw a new racing line by clicking in the top view; generate collision (road ribbon + walls) from the racing line; import / export the collision OBJ and the visual model OBJ; "New from template" gives a blank Wii track. Save as rebuilds the lap data (start line, checkpoints, 8 grid slots, item boxes for a blank track), cameras and collision through the same importers as the command-line tools. Untested in the game.
- **Track Studio camera simulators** (new "Camera sim" tab + a separate preview window that shows the view through the camera): *Replay* drives a car along the racing line (lap time adjustable) and uses the nearest ReplayCamRadius zone centre as the active camera, either turning to follow the car or using the stored rotation; *Intro / scenic* plays the track's animated camera clips (the "Auto" clip, StartCam on PC; version-4 clips are now decoded) one camera or all in order, with the camera path drawn in the main view. Play / pause, speed, FOV and a time slider. The game's real camera switching rules are not decoded, so cut points are an approximation.
- new `tso-dump FILE...` command (and `sasr/tso.py`): reads the unnamed `.tso` mission-object files from `TSOData.xpac` (groups, objects with group / item / script names, positions, rotations). Names are Jenkins lookup2 hashes (init 0x04C11DB7) resolved from the exe strings and Groups.txt / ItemDefaults.txt; `--names` adds more. The 384/512-byte tail table is not decoded.
- mobile→PC collision fixes: racing-line waypoints are snapped onto the collision floor under them (the walker could follow a tunnel roof, which put the line 20 units above the real floor); stretches of road with no collision at all get an invisible flat ribbon (karts fell through); steep ramps count as road floor and no walls are hung across a ramp end or a step in the road.
- mobile→PC: `--start-back N` puts the starting grid N road widths behind the start line (the lap trigger stays on the line); the start line is now found from the exact Startline_ground mesh (the old match averaged every lantern mesh on the track); grey-scale textures the mobile game colours at run time (ALAVA, the Highway Zero acid pool) are tinted (green).
- mobile→PC: new `--road-width` option (a wide plaza, like the Shibuya Downtown scramble crossing, makes the automatic estimate far too large); a road that closes on itself no longer gets mis-trimmed; the wall pass no longer needs gigabytes of memory on tracks with huge collision.
- mobile→PC: the distant scenery trees (sky dome, mountains, ground, far houses) are now drawn (they were dropped, so the sky was black); jump-gap / ramp-end edges and cracks in the middle of the road no longer get invisible walls; textures are scaled by `--brightness` (default 0.8) because the PC game lights tracks brighter and pale textures turned pure white. Untested in game.
- Camera timeline: new "Intro cameras" / "Replay cameras" switch. Replay mode shows one row per ReplayCam with bars for when that camera is in use during the lap (estimated, same as the simulator); click the ruler or drag to scrub, click a row name to select that camera. Untested in game.
- Track Studio: **camera timeline** (dope sheet under the view, View menu to hide): scrub the playhead, click a camera clip key to select it, drag it sideways to retime, edit its X/Y/Z or yaw/pitch/roll and Apply, or drag the key dot in the view (Ctrl = up/down); "Aim key at selected waypoint", "Re-smooth curve". Edits are written in place into the clip data on Save (the number of keys cannot change). Static cameras (Cameras tab) now also have Ctrl+drag for height and yaw/pitch/roll fields.
- Track Studio: retail tracks list their waypoints in another order than the lap (descending index, inserted nodes first), so the racing line, road edges, start arrow and the Camera sim car jumped around and drove backwards. They now follow the lap order (distance from the start line); saving is unchanged.
- Mobile -> PC tracks now work on other mobile tracks (Jump Parade, Rocky Coaster tested): the road width is estimated from the road mesh instead of assumed, the road walker only follows road at its own height (overpasses), and it jumps over gaps in the asphalt (plazas, bridge decks). The track forest is found by name (some files list cameras.Forest first).
- Mobile -> PC tracks: invisible edge walls are only built on the real road floor (not on roofs / stage tops, whose 110-unit walls cut across the road below) and long floor edges are tested piece by piece; soft blob-shadow strips (SHDES) are left out because they drew as solid black bars.
- Mobile -> PC tracks: every converted material now copies a plain track shader (opaque, or cut-out for transparent textures) that matches the vertex layout; the game compiled shaders on the fly and failed with "invalid subscript uv127" when the donor materials were odd mixes.
- **Mobile track -> custom PC track on the bundled template** (`mobile-to-pc-scratch SIF SIG OUT.zif OUT.zig [--scale-factor 0.972]`): the mobile meshes and textures become the PC visual model, with generated collision, racing line, checkpoints, item boxes and cameras. No donor needed. Untested in game.
- **Bundled PC track template** (`data/pc_track_template.xz`, 5 MB): made from a PC track by blanking every track / shadow mesh, zeroing its unused .zig data (vertex buffers, track textures; item / envmap / camera textures kept), dropping PVD4. "New track from scratch (PC)" now uses it, so no donor track is needed (picking your own donor still works). New option to save the track zlib-compressed like the retail files (about 5.7 MB instead of 64 MB). `trackscratch.make_pc_template` rebuilds the template from any PC track. Untested in game.
- **Track Studio: New track from scratch (PC)** (File menu): same workflow as the Wii one, but a PC track is needed as the donor for the game records (shaders, vertex formats, sky, items), e.g. BillyHatcher_Easy.zif/.zig. The donor's three biggest track meshes become road / kerbs / ground (generated textures or your PNG), trees with animation clips are never used (the grass spun when it sat in an animated tree; kerbs and ground now share one still tree), every other mesh of its track and shadow forests collapses to a degenerate triangle far below, its visibility data (PVD4) is dropped, cameras are placed along your line, the LOGC keeps only the donor's item boxes (re-placed on your line) and collision / start line / checkpoints / grid slots are generated. The output keeps the donor's big .zig (unused textures stay in it). Untested in the game.
- **Track Studio: New track from scratch (Wii)** (File menu): pick kerbs / ground / your own road PNG, click the racing line in the Top view, drag points to reshape (the generated road follows in the 3D view), then Save as. The save generates the whole track from the line: a textured road ribbon, red/white kerb walls and a grass ground plane as the visible model (new `trackscratch.py`, written through the mobile-to-Wii track writer), collision (road + invisible walls), start line / checkpoints / 8 grid slots, item boxes and cameras. Wii only for now. Untested in the game.
- **Adding cameras to a track whose forest library is full** (e.g. programmer_track: "no room for 1 more entry in the forest library") now works: the library is widened by 32 bytes and the forest pointers shifted.
- **Track Studio viewer now shows the real model**: every tree is placed with its bone transforms (trees, buildings and props used to pile up at the origin), triangles are coloured from their decoded textures (one colour per triangle, sampled at the UV centre; transparent texels are dropped), and instead of an even sample the viewer draws the triangles covering the most screen (slider up to 80,000; sub-pixel ones are skipped). While a camera simulation plays, fewer triangles are drawn so it keeps moving.
- `x360-to-pc-model`: handles half4 (16_16_16_16_FLOAT) vertex elements and animated meshes (flags / bunting) whose element table lists a position that is not in the stored buffer (retail PC declares none either); converts the X360 prototype Podium.zif/.zig.
- `xpac-extract`: PC Shaders folder names (CompositeFrameBuffer, copy, gaussian_blur_1_pass, highlight, Plant1, radial_blur_depthtested, screenOverlay, snow, write_alpha .hlsl) added to the name guesses (tried under Resource\\Shaders\\, Shaders\\, with and without game:\\); text starting with // or a UTF-8 BOM is labelled .hlsl.
- **Bank .xml for PC .abc**: `abc-xml EDITED.abc ORIG.xml OUT.xml` (and `abc-pack ... --xml ORIG.xml [--xml-out]`) rewrites the bank size and every sound's offset/length in the companion .xml from the edited .abc; the GUI ABC tab does it on every save when an .xml with the same name sits beside the .abc. A stale .xml (e.g. after a sound got longer) makes later sounds silent or end in noise.
- `mobile-to-wii-track --uv-fract`: TEST build that forces every UV into 0..1, to tell wrap/tiling problems from texture problems on big flat-coloured walls.
- `mobile-to-wii-track --smooth-line`: pulls racing-line nodes that junctions threw sideways back onto the road and smooths the ring (Shibuya: `--scale 0.15 --road-width 800 --road-regex ^ASPHALT --smooth-line`).
- `mobile-to-wii-track --road-regex REGEX`: case-sensitive material-name regex for the RACING road (default `asphalt|brickrd`, any case). Shibuya: `^ASPHALT` keeps the lower-case `asphalt` plaza as collision floor but stops the racing line from wandering across it.
- `mobile-to-wii-track`: new `--road-width` (true road width in mobile units, for roads where the automatic measurement is fooled by plazas; Shibuya ~800 with `--scale 0.15`) and `--road-only` (test build with just the asphalt).
- Mobile (iOS/Android) racer files: `model-tex-export` / `model-tex-import` now handle their textures (DXT or RGBA8 DDS in the .sig; same size, in place), and `sif-import` (also the Wii-import GUI button) writes edited OBJs back: same vertex count = positions / normals / UVs rewritten in place (skinned meshes too, weights kept); a static mesh may change its vertex count (rebuilt from the OBJ faces, faces are matched to primitives by material name; bounding data is not updated). Untested in the game.
- .xpac tab: new "Repack to .png (Android)..." button (also `packres-pack folder out.png [--original packres.png]`): rebuilds a packres.png from an extracted folder; with the original it keeps the file order and header, copies files missing from the folder and appends new ones. Round trip of an unmodified extract is byte-identical.
- `ssrt-add-row dat out.dat --sheet Easy --sheet Medium --sheet Hard --donor JetSetRadio --name MyTrack --set Name={name}_easy`: clones a TrackParams row under a new name (row hash = lookup2(name)); the sheet block is rewritten at the file end. Untested in game.
- New `wii-riivolution` (memory-only mod loader for Dolphin): builds a Riivolution patch from a mod folder that mirrors the disc, plus optional RAM patches (`--memory file`: `80001234 = 38600001 [original 4E800020]`). The ISO is never changed; copy the output into `<Dolphin User>/Load/Riivolution/` and start the game with "Start with Riivolution Patches".
- .star textures: sprites were cut off because the textures were read from the padded offsets of the PTEX table. The pixel data really holds the images back to back, each cropped to the sprites' area (+2 px), with 24 bytes in front of every image after the first; sizes now come from the GPUC header (first image) and the sprite rectangles (checked against the data size).
- GUI: new tab ".xpac (Console/PC)/.png (Android)": opens an .xpac or an Android packres.png, lists the entries (with a filter), extracts all / selected, packs an .xpac from a folder, cuts head + tail samples of a huge file.
- New `packres-info` / `packres-extract` (`--only TEXT`): the Android `packres.png` is a resource pack (table of name + size, files stored back to back, no compression), not an image. `file-cut` got `--tail` (cut the last N MB).
- x360-to-pc-model: version-1 animation clips that carry keys (Avatar, 4 clip tables) were copied unconverted (16-bit key tables swapped as 32-bit) and crashed the game at exe+0x19C46B when the clip lookup hit float data; they are converted properly now and match a real PC Avatar byte for byte.
- x360-to-pc-model --pc-ref PC.zif PC.zig: take the material shader hashes from a real PC .zif of the same model (Avatar X360 -> PC: 14 materials had no known hash, several others had a wrong table entry).
- ps3-track-to-wii-nodonor: PS3 stride-34 primitives whose tiled UV set is invalid (NaN / half-float overflow) now use their 0..1 UV set instead (e.g. SSR_Egg_floor01_c_shd, blinn39).
- ps3-track-to-wii-nodonor: --uv-lim (default 480): triangles whose texture repeats up to 480 times keep their tiling (UVs stored with fewer fraction bits) instead of being flattened at 30; this was flattening long road strips.
- ps3-track-to-wii-nodonor: triangle splitting for out-of-range UVs is now off by default (--uv-bisect turns it on); it made the files too big and Dolphin went black after a second.
- `ps3-track-to-wii-nodonor`: triangles whose tiled UV span exceeds the Wii s16 range are bisected, then each triangle is moved by whole tiles so every primitive stays within +-64 UV (unusable spans sample one point).
- `ps3-track-to-wii-nodonor`: PS3 track primitives with a 20-byte .sig record carry two UV sets (tiled diffuse UV at rc-8, 0..1 lightmap UV in the last 4 bytes); the reader used the lightmap set, so tiled surfaces were drawn with one stretched texture region (flat colour). The track converter now takes the tiled set. New diagnostic options: --test-checker, --uv-scale, --retail-tex, --split, --uv-set.
- Wii texture records: offset 0x1C is the GX minification filter (retail: 5 = trilinear, 1 = no mips), not the mip count. The converters wrote the level count (6 for 256 px textures = invalid filter, 4 = nearest), which gave blocky flat-colour surfaces on converted tracks (Egg Hangar, Sunshine Tour).
- `ps3-track-to-wii-nodonor`: tiled UVs are now shifted by whole tiles per triangle (the Wii overflows past ~±128 UV on 256 px textures, which made big tiled surfaces flat); new `--no-shade` option (plain white vertex colours, brighter track).
- `ps3-track-to-wii-nodonor`: PS3 track (.sif/.sig) to Wii on the bundled template (no donor track); keeps the PS3 TRAK/PVD4/COLI/LOGC, applies the material unsharing and tree-group list the mobile route needs, untextured primitives get a white texture; `--ps3-cameras` copies the PS3 camera forest (untested in game).
- GUI: opening another .stz after typing in the Text strings search box no longer fails with "Item 0 already exists" (rows hidden by the search are now deleted by id when the list is refilled).
- `pc2wii-new` with the Mii donor maps the 16 trees by role (car, 5 characters, effects) so every PC hash finds a donor tree of the right kind; `--mode container` gives the Mii with Avatar hashes only (a crash bisect).
- `pc2wii-new` accepts the Wii Mii (`Mii.sif/.sig`) as donor (its character tree is found automatically) and converts the first PC tree that has skinned meshes, so the PC Avatar (whose first tree is an empty camera tree) yields its car; untested in game.
- `mobile-to-wii-track`: the widened racing line is now capped by the local turn radius (iterated until no TRAK segment folds over itself), which fixes respawns when entering/leaving tight plaza sections.
- `mobile-to-wii-track`: baked vertex shading is now OFF by default (it made everything but the backdrop dark; `--vertex-shading` brings it back). New `--split-models` makes every mobile primitive its own model/tree (232) instead of 170 primitives sharing one mesh (test for textures that stay flat).
- `mobile-to-wii-track`: the racing-line width was capped at 1.25 x the median road width, but plazas/verges are up to twice as wide, and the game treats a kart outside the TRAK node edges as having fallen off (the kart tumbled / respawned while still on the road, e.g. in the piano-roll plaza). The nodes are now widened and re-centred to the real drivable floor (`fit_nodes_to_floor`, max 2.2 x median).
- `mobile-to-wii-track`: the race now starts at the mobile start banner (SDA_START, over the checkered strip) instead of the middle of the "grid" decal in the plaza; the log prints the start position and driving direction. Collision: houses with large faces next to the road were dropped because only each triangle's centre was tested against the road distance (now any corner counts), and towers/hash/topdr/speaker/adish/awind/amnky/mat materials are solid too.
- `mobile-to-wii-track` collision: the PC wall surface hash 3ABD652C is the DEATH floor on Wii (Seaside has it far below the track), so touching walls "killed" the kart; walls now use the plain Wii wall hash D4E6F0F8. The invisible barrier is no longer placed from the waypoints (it left gaps where the road is wider than the waypoint width) but along the real outer edge of the drivable floor mesh (edges used by one floor triangle, seams between meshes skipped).
- `mobile-to-wii-track`: default road width 38 -> 41.8 Wii units (the whole track 10% bigger).
- `mobile-to-wii-track`: the mobile Sunshine Tour keeps most of its road (ASPHALT2..5 materials) in the SECOND scene tree, which used to be skipped as "distant scenery", so only the plaza section was converted and closed with a synthetic arc. A tree that holds road materials is now kept automatically (the road then closes by itself: 123 waypoints, full course). The start position is taken from the "grid" decal only (stage props named "start" no longer shift it).
- `mobile-to-wii-track --grid-ahead`: puts the starting grid 20-65 units AFTER the start line instead of behind it, so the first crossing of the line is a normal lap end (test for laps that only count after a second pass).
- `sif-copy-forest --replace`: overwrite a forest the target already has (e.g. give Casino Park Medium Seaside Hill's `vehiclelights.Forest` light rig); the new data is appended and the library entry re-pointed.
- New `track-lighting file.sif|.zif out.json [--gpu file.sig|.zig]`: extracts a Wii track's light rig (vehiclelights.Forest: ambient + sun intensity, colour, sun rotation quaternion) to JSON and, with the .sig/.zig, every material's shading flags / parameters / textures to `<out>.materials.csv`. Retail PC tracks have no vehiclelights.Forest (materials CSV only).
- Wii `sif-import`: the new "extra material" trigger no longer fires on a vehicle/track OBJ exported from the model itself (material numbers like `EggShiney_42` are numbered over all LODs; the import only looked at the main meshes, treated them as new materials and re-textured the vehicle). Both numberings are accepted now.
- Wii `sif-import`: a new PNG whose size is not a multiple of 8 (205x205, 410x205) no longer fails with "cannot reshape array" - mip levels are padded to whole 8x8 blocks.
- **Wii racer model import (`sif-import`) takes any number of materials.** An OBJ with more `usemtl` materials than the mesh has primitives now gets an extra primitive per extra material (copied from the mesh's best template primitive, with its own texture if the MTL names a PNG); fewer materials still empties the unused primitives. A changed material set alone now triggers the mesh rebuild.
- `x360-to-pc-model`: a raw byte field after a tree's meshes whose value (Xbox 360 `00 00 0A 00`) happened to look like an offset was converted as a pointer (retail PC keeps the bytes: 0xA0000); it is now copied as is, which also keeps the following records at the retail layout.
- `x360-to-pc-model`: the texture slot that a tree's effect/light record refers to (+0xE0) now gets its sampler word converted (Xbox 360 0x50020000 -> PC 0x85) like a material's slots. The unconverted word made the game relocate two extra words of Banjo's animation table, which crashed the second time he was loaded.
- `x360-to-pc-model`: a tree's pointer cell that sits directly after a 0x14-byte texture slot was converted as a sampler word instead of a pointer, so it kept its Xbox 360 offset (Banjo forest 1: the cell pointed into unrelated data; the game crashed while loading him a second time, in the next Grand Prix race).
- `x360-to-pc-model`: a primitive whose Xbox 360 index count runs past its real indices (Banjo's lambert2 stores 41040 for 2052 indices) is cut at the first out-of-range index, so no stray giant triangles are drawn.
- `x360-to-pc-model`: Xbox 360 vertex colours are now written as the PC `D3DCOLOR` element (type 4, BGRA) like retail PC models, instead of UBYTE4N. The game picks its skinned vertex shader from the vertex layout, and the UBYTE4N layout made it generate a shader that fails to compile (`X4500 overlapping register semantics`), which crashed Banjo.
- `x360-to-pc-model`: Banjo's skinned+vertex-colour material (lambert2) now matches the retail PC material: the Xbox 360 sampler-map word becomes the PC `00 01 00 00` value and two 360-only extra words are zeroed.
- `x360-to-pc-model`: material flag word now gets the PC-only 0x2000000 bit when the Xbox 360 one lacks it, and the two Banjo materials without a known PC shader hash (SHADOWlambert4, JiggyMaterial2) were added to x360_pc_shader_hashes.json from the retail PC Banjo (fifth Banjo crash: the game's runtime-compiled skinned vertex shader failed with `overlapping register semantics c3` and aborted). Also: bone property tables ([count, count x (hash, hash, pointer)] behind bone +0x10) now have their entry pointers retargeted (fourth Banjo crash: the game binary-searched a table through an unconverted pointer and read a hash as the count). Also: tree record word 0 (pointer to a [count, count x (hash, hash, pointer)] table, e.g. Banjo's second forest) is now retargeted along with the table's entry pointers (third Banjo crash: the loader's relocation loop read a hash as an entry count). Also: records after a tree's meshes (locator / light / effect data between the tree and its +0x44 cell) had their pointers copied with the Xbox 360 offsets; the walk now retargets every still unclassified forward pointer there (second Banjo crash, write access violation at exe+0x21BB8A while the loader relocated a mis-pointed object). Also: per-tree pointer cells (tree +0x24/+0x2C/+0x34/+0x3C/+0x44 -> cell -> record) now get their inner pointer retargeted. Before, a cell whose record the scene walk did not reach (the Banjo locator tree 15 and tree 1) kept the Xbox 360 offset, so the game treated the middle of unrelated data as an object and crashed (access violation at exe+0x233222 reading a hash-like pointer).

## 1.48.57
- `x360-to-pc-model` (tracks): the COLI octree nodes were converted as two u16 fields instead of a u32 leaf count, so every leaf's triangle count became count<<16 (and read as 0 triangles / garbage). The PC game then handled collision hits from a half-built octree and crashed in the race (crash dumps at exe+0x18C4F3, NULL surface owner). Nodes are now u32 count + u32 first + 8 u16 children, like the PC Samba_Easy_4p collision.

## 1.48.56
- `x360-to-pc-model`: the bind-pose translation/rotation/scale arrays of every tree (and any other 16-byte aligned structure that lost its alignment in the conversion) are padded back onto a 16-byte boundary. The PC game builds the skeleton matrices with aligned SSE loads (`movaps`); the first tree's rotation array of the converted Programmer_Track sat 4 bytes off and crashed the game on load (alignment fault, crash dump `SSR_MiniDump`, exe+0x2295EB).

## 1.48.55
- `zif-import` (PC): a replacement mesh's textured materials now only go on primitives whose first texture slot is a diffuse map (and the material gets a normal-map slot only where the host primitive had one in slot 1). The game ties each primitive's UV sets to the slots of its original material; a diffuse + normal-map material on e.g. Ulala's CHROME primitive (normal map in slot 0) made the game compile a pixel shader with a missing UV set ("uv127") and abort with a minidump (Ulala -> Miku).
- Material names written into the model are ASCII-only now.

## 1.48.54
- `zif-import` (PC): the material made for a replaced mesh now matches the target primitive's vertex layout: layouts without tangents (e.g. Ulala's face/LOD1 head) get a one-map material, layouts with tangents get the diffuse + flat normal map one. A normal-mapped technique on a tangent-less layout crashed the game after the loading screen (Ulala -> Miku).

## 1.48.53
- `sif-import` / `zif-import` arm fitting: only vertices that lie along the arm axis are moved onto the original arm; a wide head (Strong Bad's egg) used to be dragged toward the arm line at its lower sides.

## 1.48.52
- `zif-import` (PC): the blended material's second map (flag 0x105, the opacity map; in the game's own pupils it is the diffuse texture again) now points to the new transparent texture too. It was a plain white texture, which made the whole quad opaque (black box around eyes/strings, covering the face decoration).

## 1.48.51
- `zif-import` (PC): materials with transparent textures are now assigned first, and to the primitives that were blended in the original model (the pupils'), because the game draws only those in its blended pass; before, a transparent eye/string texture on an opaque-pass primitive still showed its black background.

## 1.48.50
- `zif-import` (PC): textures with transparency now get a copy of the model's alpha-BLENDED material (the pupils kind) with its round mask map replaced by a plain white one, so eyes/strings no longer show a black box (the fur technique only did alpha cut-outs without blending).

## 1.48.49
- `zif-import` (PC): materials made for imported textures are now built from a plain two-map material of the model (opaque skin/glove, or fur for transparent pictures) instead of copying whatever the free primitive had. Before, hands could land on the blended pupil material (vanishing/odd hands), the face on the chrome one and the mouth on the pupil material with its round mask map (the "O" mouth); all LODs now get the same kind of material.
- Remember `--all-lods` when the OBJs were exported with it (the GUI "all LODs" option); otherwise only the first LOD is replaced and the others keep the old model.

## 1.48.48
- `zif-import` (PC): PNGs with transparency are now stored as DXT5 (they became opaque DXT1, giving black backgrounds on eyes/strings), and their new material uses the fur technique (alpha-capable) instead of the opaque skin/glove one.
- A texture named in the .mtl that is not on disk (e.g. an absolute path from the modeller's PC) is searched by file name inside the OBJ folder; if still missing, a warning is printed and a plain grey texture is used (before, the mesh silently kept the old texture, e.g. the round pupil on a mouth).

## 1.48.47
- Fix (sif-import, Wii): a replacement mesh whose material texture is already in the model (AiAi swapped for MeeMee, whose GONGON_D lives in AiAi's file) kept the AiAi material (AIAI_DF), so MeeMee's UVs were drawn over AiAi's brown texture. It now gets a new material that uses the model's own texture (same fix as zif-import in 1.48.7). The PNG does not have to be on disk for a texture the model already has.
- New `sif-retexture SIF SIG OUT_SIF OUT_SIG --tree N [--tree M] --texture NAME [--only-from NAME]`: repairs an already imported Wii file without redoing the import (all LODs of the given trees draw NAME).
- Fix: `import os` inside `main()` (added in 1.48.43) made model-tex-info / model-tex-export / model-tex-import crash with "cannot access local variable 'os'".

## 1.48.46
- `stz-retailize`: fixed boxes (missing glyphs) in the navigator bar / pause title: the game puts Russian strings on text objects whose Arcade font only holds the letters the Arcade strings use.
  Every font that has Latin letters now gets the full Cyrillic alphabet (borrowed from the closest Arcade font by size and colour, scaled), `--donor` adds more files to borrow from.
  Menu strings the Arcade file left out are translated (`--no-translate` to keep English).

## 1.48.45
- New `stz-retailize BASE ARCADE OUT`: builds an Arcade localisation (Russian CommonHud / navigator_info / Splash_screens) on the retail-style English file: its object tree, timelines and PC button sprites
  stay, the Arcade file's fonts (with Cyrillic), glyph atlases and strings (by string hash) are put in. Menu strings the Arcade file left as 'Empty' get a Russian translation when the arcade font has the letters,
  otherwise stay English. Module `sasr/retailize.py`.

## 1.48.44
- `characterbio-template`: the placeholder for the LIKES row said NICKNAME (confirmed working in game on Wii).

## 1.48.43
- New `characterbio-template DONORS OUTDIR`: builds a character-bio .stz template for PC and Wii from the donor `characterbio_*_EN.stz` files. The three fonts (label, value, name) get a complete
  glyph set taken from the characters you listed (capitals from Sonic / Tails / Amy / Shadow / Ai-Ai / Beat / Zobio, symbols from the others; Q is made from O), re-packed with 4-pixel aligned
  cells, kerning merged from all donors. Portrait is a placeholder, the strings are placeholders. Module `sasr/biotemplate.py`.

## 1.48.42
- Making a .was from a WAV (GUI "New .was from WAV", "Batch .wav -> .was", `wav2was`, `batch-wav`) now always resamples to 24000 Hz, whatever the WAV's own rate (an explicit `--rate` or a template's rate still wins; `--keep-rate` keeps the WAV's rate).

## 1.48.41
- `spc-replace-model`: fixed a crash cause. Segments that the new mesh does not use were "emptied" by writing at the wrong offsets of their info block, leaving the old vertex / index counts and a `first` index behind the end of the new index buffer (the game then draws past the buffer). Unused segments now get one valid degenerate triangle.

## 1.48.40
- `spc-import` / `spc-replace-model` (and the GUI buttons) no longer need the OBJ to be split into body parts: a single object / single mesh works. Triangles are sorted into the model's segments by material (OBJ material name `mat_<hash>`, texture name, `--map`, else the body material; without any `usemtl` the object / group name is used as the material name, and a plain single mesh goes to the body material). With `spc-import` they are filled into that material's segments up to each segment's room and the unused segments are emptied; `spc-replace-model` rebuilds everything anyway.
- A renamed OBJ (e.g. `fry.obj` straight from Blender) is accepted by `spc-replace-model` when the pack has exactly one skinned character; otherwise keep the `_<hex>.obj` name.

## 1.48.39
- GUI: the Transformed tab has a new "PC (.cpu.spc + .gpu.spc)" group: extract textures + models, import edited OBJ (fits the original room), replace the character mesh from an OBJ (any size / materials / UVs, optional texture folder and material mapping) and replace textures from a folder of PNGs.

## 1.48.38
- Fixed: `sasr/__init__.py` was empty in 1.48.33-1.48.37 (the version bump emptied it), so the GUI failed with an error about `__version__`. 1.48.38 has it again.

## 1.48.37
- New `spc-replace-model <cpu> <gpu> <edited.obj> <out_cpu> <out_gpu> [--map OBJMAT=MODELMAT] [--tex NAME=IMAGE]` for the skinned Transformed PC character (`se_entity_dragon_meshes`, Ryo): the whole mesh is replaced by an OBJ with ANY number of vertices, triangles, UVs and materials (the record and the .gpu allocation grow; the old data stays as dead weight). Skin: the per-vertex bone weights / bone indices (found at last: float4 weights + uint4 bone indices per segment) are copied from the nearest vertex of the original mesh, so the new model must be fitted to Ryo's T-pose (same scale / position as the extracted OBJ). Normals come from the OBJ (or are computed), tangents are computed from the UVs.
  Materials: every OBJ material is mapped to one of the model's existing materials (matched by `mat_<hash>` name, by texture file name, or `--map`; the default is the body material). The model has 5 (body, hair, LOD ...), so atlas the rest in Blender. 
- New `spc-texture <cpu> <gpu> <out_cpu> <out_gpu> NAME=IMAGE ...` (also `--tex` above): replace a texture by any image of any size (DXT1 / DXT5 is kept, mip maps are regenerated, later .gpu allocations just move).
- Not done: vehicle meshes can only be replaced inside their original vertex / triangle room (`spc-import`); a rigged character replacement has not been tried in the game.

## 1.48.36
- New `spc-import <x.cpu.spc> <x.gpu.spc> <edited.obj> <out.cpu.spc> <out.gpu.spc>`: writes an edited OBJ from `spc-extract` back into the model record it came from (the record is found from the `_<hex>.obj` part of the file name, so keep the name). Per segment (`segNN_...` object; keep the object names) it rewrites positions, UVs, normals (vehicles) and the triangle list. Faces may be quads / n-gons (triangulated); vertices are the unique v/vt/vn combinations.
  Limits: a segment can't have more vertices or triangles than the original had room for (smaller meshes are padded with degenerate triangles) - the tool says which segment and by how much. Materials/textures are not changed here (edit the .png/.dds separately). Characters: the skin weights / morph streams stay with their vertex slot, so only edit positions/UVs of a character and keep the vertex count and order; bounding volumes are not recalculated.
- `spc-extract` OBJs now always carry vt/vn lines for every vertex (segments without UVs got a misaligned vt numbering before).

## 1.48.35
- `spc-extract`: character vertex streams stored in the .cpu record start with a 32 byte header (2 vertices of the position stream, 8 of the UV stream); it is now skipped by byte count, which removes the stray UVs / spikes on the first vertices of the head and hair segments.

## 1.48.34
- `spc-extract`: character mesh UVs are half-floats (they were read as 16-bit integers), so the character now gets its proper texture, materials and UVs.

## 1.48.33
- New `spc-extract <x.cpu.spc> <x.gpu.spc> <outdir>`: extracts Sonic & All-Stars Racing Transformed PC resources. Textures -> `textures/*.dds` + `.png`; models -> `models/*.obj` + `.mtl` (materials point at the extracted colour maps, UVs included). Vehicles (car / boat / plane, RC versions, shadows) and the character meshes (T-pose, no skeleton / skin weights yet) are supported.

## 1.48.32
- New: **track-camera-forest** (GUI: Track data menu "Import cameras + intro/outro animation from an Xbox 360 track into a PC track"). Replaces (or adds) the PC track's whole `cameras.Forest` with the converted one of the Xbox 360 version, so the intro / outro camera animation (the `CameraAnim` clip: 300 frames, 15 bones) comes along. The earlier camera import only copies positions and rotations of the cameras, so a track whose animation had been switched off kept a standing intro camera.
- x360pcmodel: animation clips of version 4 (plain float32 keys, used by the camera clips) are now converted too.
- Tested on Egg Hangar (DoomEggZone_Dlc): all 71 cameras and the clip match the Xbox 360 files; untested in game.

## 1.48.31
- `track-lap-import` / racing_line.obj import: the Wii-style lap triggers (start 0x1, checkpoints 0x3, 8 grid slots 0x4) are now written for **PC** tracks too. The PC retail Samba_Easy_4p and the PC RouletteTest have exactly these; the 0x11 objects written before are a different trigger type and do not count laps.

## 1.48.30
- New: **Convert TRAK v6/7 Track to TRAK V8 Track…** (GUI: Track data menu; CLI `track-trak-v8 TRACK OUT`). Converts a prototype style TRAK (version 6, Wii; version 7, PC) to the version 8 layout of the retail tracks. Waypoints (position, up vector, real road edges), the lap length and every lap trigger (start line, checkpoints, grid slots ...) are kept; the waypoints are written in driving order from the start line and the racing line / neighbour tables are regenerated. Tested on the Wii (v6) and PC (v7) RouletteTest.

## 1.48.29
- `track-lap-import` (waypoints.csv folder or racing_line.obj) on a **Wii** track now writes the lap triggers the way the game's own Wii tracks have them: start line (type 0x1), checkpoints (type 0x3, sub 1.. in driving order, at the original track's lap fractions) and the 8 starting grid slots (type 0x4, measured on RouletteTest). Before, the PC-style type 0x11 checkpoints were written, which do not count laps on the Wii and left the track without a starting grid. Up to 3 objects share a waypoint, as in the original files. PC tracks are unchanged.

## 1.48.28
- `track-lap-import TRACK racing_line.obj OUT` (and the GUI "Import edited lap data" entry): an edited `racing_line.obj` from wii-track-data can now be imported. The `route_0` line is the racing line (vertex order = lap order, first vertex = start line; Blender's one-edge-per-`l` export is handled too). Road width and up vector come from the original waypoints, the travel direction from the line, the start line and checkpoints are regenerated along the new line. Vertices may be added or removed. Road-edge lines are not read; shortcut routes are dropped.

## 1.48.27
- `stz-pc-to-wii` / GUI: PC .stz files without a TEXT block (image-only files such as ShoppingImageTest and ShoppingImageTestCD) now convert instead of failing. Textures that already exist in the Wii template keep their size, format and padding (the PC image is resampled to it).

## 1.48.26
- **PC .stz -> X360 .stz `--rename OLD=NEW`** (hex object hashes, repeatable; applied to OBJS / KFRM and the directories re-sorted, like the X360 -> PC option); the GUI asks for the same list (empty = none).

## 1.48.25
- **GUI**: "PC .stz → X360 .stz…" and "PC .stz → Wii .stz…" buttons on the .stz tab (and in the Tools menu next to the PS3 one). Wii needs a folder of Wii .stz files of the same screens (matched by file name) as templates; X360 needs nothing. Both convert several files at once into an output folder.

## 1.48.24
- **PC / Arcade .stz -> Xbox 360 .stz** (`stzpc-to-x360 file.stz [out.stz]`, the inverse of the X360 -> PC converter). Blocks are byte-swapped as for the PS3; PTEX keeps its sprite table, every DDS atlas (DXT1 / DXT3 / DXT5 / A8R8G8B8) is tiled and endian-swapped into the GPU data slot (5) with a Xenos texture descriptor. Check: the prototype `Navigator_info_EN.stz` (X360) -> PC -> X360 comes back byte-identical in every block, descriptors and GPU data included (only the prototype-text-style fix of the forward direction is not undone); the 7 PC retail `navigator_info_*.stz` convert and read back as X360 files with identical atlas pixels.

## 1.48.23
- **sbn-unpack / sbn-pack** (FrontEndScripts.sbn, "smospkg2" package of 59 compiled "smosbinB" scripts): `sbn-unpack file.sbn out_dir` writes every script as `<name>.smosbin` plus a `<name>.txt` summary (original source path such as `Z:\SSRCode\Source\Scripts\FEScripts\fe_shopping.smos`, function table with name hashes, string constants, known hashes); `sbn-pack file.sbn dir out.sbn` rebuilds the package from the original and the edited `.smosbin` files (unchanged = byte identical to the original). The bytecode itself is not decompiled to source yet.

## 1.48.22
- **SSRT names**: ~190 more recovered from TrackParams / AIProfiles / EffectsParams / GadgetWeighting / ItemProfiles / MiscParams / SegaMiles / TrackEvents / RumbleParams / RadialBlurParams (e.g. AggressionPos1-8, BehaviourPos1-8, ADSR_Attack, FXDATA_*Wheel, Fog_*, Effect1-24, Range*, Gadget_Shield, Shadow_Race / Podium / Results / Grid, BonusEasy / Medium / Hard, MilesRequired, ...). A 32-bit hash gives false matches, so only names that fit their pattern / context were kept; most of the long names in TrackParams and AIProfiles are still unknown.

## 1.48.21
- **SSRT names**: Shopping.dat decoded further - ItemType (Character / Track / Music), Platform (All, Wii, Xbox360), UnlockID (character, track and music ids), CardText (`ITEM_001` ...) and more (about 180 new names in `data/ssrt_names.json`). Still unknown: the ItemImage hashes, the ItemIP (franchise) hashes and the name of the 0x8D0E5F60 column ("Item1" ...).
- **ssrt-to-json / ssrt-from-json**: hash-type values are now shown by name when known (`"ItemType": "Track"`), and a name typed into such a field is hashed by the tool (lookup2), so new ids can be written without knowing the hash.

## 1.48.20
- **Wii Mii .glb: body no longer garbled.** Two causes: (1) on Wii the skin index of a vertex is a slot of the game's own blended-matrix array (the Mii uses 42 slots for a palette of 19 bones; that table is not in the .sif / .sig), so palette lookups fell back to wrong bones -> the glb now binds such Wii meshes by distance to the nearest bones (smooth weights; other platforms / Wii meshes whose indices fit the palette are unchanged); (2) the LOD pick did not recognise the Wii names `WiiMii_LOD_4` (underscore), so the low LODs were exported on top of the main one -> only the best LOD is written (also affects the OBJ export of the Mii).

## 1.48.19
- **anim-import accepts edited rigs from Blender (or anywhere)**: `.glb` files are read as well as `.gltf`; glTF nodes are matched to the model's bones **by name** (exact, then ignoring case / punctuation / Blender's `.001` suffixes / `Armature:` prefixes; duplicate names such as BRAKES_ON are told apart by their parent), so node order, extra nodes (Armature, meshes, new bones) no longer matter. If the bones were renamed, `--bone-map map.json` (`{"new name": "original bone name"}`) maps them; when nothing matches, a `<file>.bonemap.json` template is written to fill in. If a bone has another parent in the edited file than in the model, its keys are converted to the original parent (the pose in the game stays the same). The tree is taken from the only tree with clips when the file name has no `_treeN`. Bones missing from the file are left unchanged; extra bones are ignored (the game cannot get new bones). Tested with a shuffled / renamed / wrapped rig (0 changes when unedited, the edit is picked up) and a re-parented bone.

## 1.48.18
- **OBJ import (PC) crash on `unpack_from requires a buffer of at least ...`** (MainMenu): an OBJ material with a texture could be given a spare primitive whose material had no texture slot (or whose vertices had no UVs). Textured materials now only take primitives that have UVs and a texture slot, otherwise a textured primitive is cloned.

## 1.48.17
- **.glb with the model**: `anim-export` now also writes skinned `.glb` files when the `.zig` / `.sig` is beside the `.zif` / `.sif`: the mesh (all textures embedded, skin weights wired to the skeleton) + the skeleton. With `--split`: `<name>_tree<N>_rig.glb` (model + rig, no animation; replaces the rig .gltf) and `<name>_tree<N>_model_with_animations.glb` (model + rig + every clip in ONE file, to just load and play); without `--split` a `<name>_tree<N>.glb` is written next to the .gltf. Rigid parts are bound 100% to their own bone; the first LOD of each part is used. Checked: skinning the glb's mesh at the bind pose reproduces the exported vertices exactly. Without the .zig the .glb holds the skeleton only.

## 1.48.16
- **Rig and animations as separate files**: `anim-export MODEL OUTDIR --split` (GUI: the animation export now asks) writes `<name>_tree<N>_rig.gltf` (skeleton / bind pose only) and one `<name>_tree<N>_anim_<clip>.gltf` per clip (same skeleton nodes + that one animation, so every clip imports onto the rig; `anim-import` takes them back). The .json still holds everything. Without `--split` nothing changes.

## 1.48.15
- SSRT JSON: 110+ more field names (found as strings in the Wii / PS3 / PC executables and matched by hash): MissionParams now has only 7 of 70 fields unnamed (RacerParams: about 280 of its physics fields are still `0xHASH`).

## 1.48.14
- `sasr_modtool.py` launcher: commands added after a fixed list was written (ssrt-to-json, ssrt-from-json, track-camera-import ...) opened the GUI instead; any command word now runs the command line.

## 1.48.13
- **SSRT .dat -> JSON** (`ssrt-to-json DAT OUT.json`, `ssrt-from-json JSON ORIGINAL.dat OUT.dat`): MissionParams / RacerParams / Shopping etc. as readable JSON (sheets > rows > fields; strings, ints, floats, hash values), PC and console byte order. The JSON is written back into the ORIGINAL .dat (values only: no rows / fields added or removed; changed strings are appended to the string pool). Field names come from their hashes where known (22 of MissionParams' 82; the rest show as `0xHASH`); add names in `sasr/data/ssrt_names.json` as `{"0xHASH": "Name"}`.

## 1.48.12
- Model import: object names Blender de-duplicates (`Lod_1Shape_2.001`) are matched again; the `.001` suffix made every object look unnamed.

## 1.48.11
- Model import (PC, Wii, PS3, X360): an OBJ whose object names don't end in the exported branch number (a model made from scratch, e.g. a new object replacing the Mission_Collect rings) used to fail with "none of its objects match this model". If the OBJ holds **one** object it now replaces the **main mesh** of that tree (the branch with the most vertices) in **all its LODs**; the log says which branch. (PC handles it per file; the others when it is the only OBJ in the folder.) With several unnamed objects the error now says how to name them.

## 1.48.10
- **Collision (COLI) rebuild fixed - probable cause of the custom-track crashes.** Compared with the game's own COLI chunks (PC Samba_Easy_4p, Wii CasinoPark_Hard) the rebuilt chunk differed in three ways:
  - Octree nodes were written with a 16-bit count + 16-bit pad; on **big endian (Wii) the count must be the full 32-bit word**, so the game read every leaf as having 65536 x more triangles. PC bytes are unchanged.
  - The sections (vertices, triangles, planes, nodes, reference lists) are now each padded to 16 bytes, like the original files. The triangle planes are float4 and an unaligned start (any triangle count that isn't a multiple of 4) can crash an aligned load. The original files only happened to be aligned.
  - New triangles without a `surface_xxxxxxxx` group used Samba_Easy_4p's road hash (`B6496F4C`), which most other tracks don't contain (CasinoPark_Hard doesn't). They now use the road / wall surface the track's own collision uses most (`track-collision-import`, `coli-replace`); the Wii mobile converter uses CasinoPark's.
  - Octree depth limit 6 -> 8 (CasinoPark's octree needs 8; Samba's never reaches 6, so PC output is identical).
- A rebuilt original collision now matches the original octree node-for-node on PC, and on Wii except 2 boundary triangle references.

## 1.48.9
- Importing camera data now also works for tracks **without any cameras**: the camera forest is added (Wii `.sif`: bundled template; PC `.zif`: bundled small donor, and the `.zig` is rewritten next to the output), cameras are placed along the track's racing line, the fly-through animation is switched off (it would be in the donor's coordinates), and a `cameras.csv` (optional) is applied on top. Xbox 360 `.zif` without cameras is reported as unsupported.
- `cameras.csv` has new `look_x/y/z` columns (the direction the camera really looks in; `forward_*` is the rotation of +Z, i.e. the opposite). Edit either; `look` wins over `forward`. CLI: `track-camera-import TRACK - OUT` (`-` = no CSV), `--zig`.

## 1.48.8
- New: import edited camera data into a track (`track-camera-import TRACK cameras.csv OUT`, GUI: Track data > "Import edited camera data (cameras.csv) into a track"). Round trip of `wii-track-data`: edit `x / y / z`, the rotation quaternion, or `forward_x/y/z` in cameras.csv (or move the points of cameras.obj, positions only) and the values are written into the track's `cameras.Forest` branches (ReplayCam*, ReplayCamRadius* zone centres, ScenicCam*, CameraAnim*). Cameras are matched by name (several with one name: in file order); a camera whose forward vector was edited but whose quaternion was not gets a new yaw/pitch rotation (no roll). The file keeps its size, everything else is byte-identical (an unedited CSV gives an identical file). Works on Wii .sif and PC .zif; checked on CasinoPark_Hard (42 cameras) and PC Samba_Easy_4p (57 cameras) by exporting, editing, importing and exporting again. Not changed: the intro / outro fly-through animation keyframes (CameraAnim data) and any camera zone data in LOGC. Untested in game.

## 1.48.7
- Fix (zif-import): a replacement mesh whose material texture is already in the model (e.g. AiAi swapped for MeeMee, whose GONGON_D texture lives in the same AiAi.zig) kept the texture of whatever material slot it was put in (AIAI_DF) instead of its own, so MeeMee's UV layout was drawn over AiAi's texture and looked flipped / wrong. Such a mesh now gets a new material that uses the model's existing texture (no duplicate texture). Checked by swapping AiAi's head/body/LOD3 meshes for MeeMee's LOD1-3: the three LODs now use GONGON_D.
- `--flip-v` (GUI question) now flips only the meshes that are replaced, not every UV of the OBJ: before, answering Yes also rewrote the UVs of the unchanged meshes (the car) and garbled them. It is only for OBJs from outside the game (V-up); a model exported by this tool, also from another tool-exported file like MeeMee in AiAi.zif, needs No.

## 1.48.6
- Fix (zif-import, zif360-import, sif-import, zif-ps3-import): with all LODs, a LOD mesh that was replaced by a differently shaped one could leave one or more LODs unchanged. LOD meshes of one branch can have the same (truncated) name; the importer looked the mesh up by name, so every LOD after the first resolved to LOD1: LOD1 was rebuilt again from the next LOD's (empty) object and the other LODs kept the original character. Meshes are now matched by their position in the branch. Checked on the PC Eggman pod (3 LODs sharing one name): before [1, 74, 14] triangles (LOD1 wiped), now all three LODs are rebuilt.
- New: `--flip-v` for zif-import / zif360-import (GUI: a question on import): flips V for an OBJ that comes from outside the game (Blender, other tools, a model of another game, e.g. a swapped-in character such as MeeMee) with the usual V-up UVs. OBJs exported by this tool need no flip. Use it when the new textures come out upside down.
- little-endian (PC) FrontEndScripts.sbn reader/rebuilder (`sasr/sbnle.py`, rebuilds the PC .sbn byte for byte; 59 records share 57 scripts).

## 1.48.5
- abc-to-pc `--xml SOURCE.xml RETAIL.xml` (with `--layout`): sounds are matched by their CD_... names instead of by stream number, so a source bank with fewer / differently ordered sounds (the X360 prototype Hud.abc: 18 sounds, retail PC: 31) goes into the retail PC bank slots; sounds the source lacks stay the retail ones. Each converted sound is fitted to its retail slot (long ones get a lower sample rate).

## 1.48.4
- stz-pc-to-wii: the converted textures now start on 32 byte boundaries like the retail Wii files (the first test in Dolphin showed correct layout but garbled large textures: Wii hardware / Dolphin read texture data from 32 byte aligned addresses). The template's own textures that the PC file has no sprite for (the Wii font glyph sheets) are kept, so the text draws.

## 1.48.3
- New: `stz-pc-to-wii pc.stz wii_template.stz out.stz` converts a PC / Arcade HUD .stz (tested on the Arcade RaceResults, 5 languages) into a Wii .stz (experimental, untested in game). The animation blocks (KFRM, OBJS, SCNE, TEXT) are converted word by word; the sprites are cut from the PC atlases and re-encoded as half size Wii textures (CMPR + I4 alpha, like the retail files); the Wii FONT block of the template is kept and the text objects' font hashes are mapped to it; the screen size becomes 853.33 x 480. TEXT word 10: only its first 16 bits swap (this is also how the Wii files store it).

## 1.48.2
- .stz animation viewer / editor now also opens Xbox 360, PS3, Wii and Wii U HUD .stz files (same animation blocks, big endian; textures through each platform's own decoder). Saving writes the file back in its own format: only the KFRM block changes, an unmodified file's data slots are identical to the original. Also reads the 56 byte keyframe records (kind 2) used by some objects. Checked on X360 / PS3 / Wii CommonHud, PS3 RaceResults, Wii Splash_screens and Billy Hatcher; edited X360 keyframes reload correctly (not tested in game).
  Limits: Wii textures are separate lower resolution images, so sprites look smaller than on the other platforms; files without an animation block (e.g. DoomEggZone_Dlc, loading screens with only textures) are refused with a message.

## 1.48.1
- .stz animation viewer: opens any PC/Arcade HUD-type .stz, including ones with other keyframe record layouts (credits_EN.stz: scissor / generic-list entries are kept unchanged, the last directory entry no longer breaks loading), shows groups that no scene lists (code-instantiated templates such as the credit lines) as an extra scene, and describes GORD / SCIS / GNRC objects. credits_EN.stz and all RaceResults / CommonHud files reload and rebuild byte-identical.

## 1.48.0
- New program: **.stz animation viewer / editor** (`stz_anim_viewer.py`, `build_stz_anim_viewer.bat` builds `SASR_StzAnimViewer.exe`; also `python -m sasr.stzanim_gui`). Opens a PC / Arcade HUD .stz (RaceResults, CommonHud ...), lists its scenes and object tree, draws the HUD from the atlases and plays the keyframe animation (30 frames/s, timeline slider, 16:9 or 4:3 area). Edit keyframes (frame, x, y, scale, colour, flags), add / delete keys, or move an object with all its keys (dx / dy as screen fractions); Save writes the .stz (an unmodified file is rebuilt byte for byte, only KFRM changes).
  Decoded: KFRM = directory (object hash, offset, key count, 1.0, 1.0) + 40 byte keys (easing hash, frame, colour ARGB, x, y, scale x, scale y, flags 0x10000 = visible, 2 unknown); SCNE = scenes (name hash, root count, flags, offset, 1280, 720) + root lists; OBJS GROP / TXTR (sprite hash) / TEXT (string hash, text height) objects.
  Limits: the preview is approximate (easing is drawn linear, text uses a stand-in font, some variant objects that the game hides show up), the GUI was not run on Windows by me, edited files are untested in game.

## 1.47.16
- Xbox 360 dlc0.xpac: 10 of the 45 Metal Sonic / Egg Hangar DLC .stz files are now named: `SumoToolResources\fe_track_select_deathegg_<LANG>.stz` and `SumoToolResources\TrackIntro\Track_Intro_Music_DeathEgg_<LANG>.stz` (EN/FR/GE/IT/SP; the path hash matches exactly). The other 35 are 7 more groups of 5 languages whose path prefix length is known but not their names.

## 1.47.15
- pc-add-forests: copy forests (item.Forest, vehiclelights.Forest or any other) from one PC track .zif/.zig into another, including their GPU data. Added to test whether the converted X360 Programmer_Track crashes the PC game because it lacks the item and light-rig forests the PC RouletteTest has (the converted track only has track.Forest).

## 1.47.14
- x360-to-pc-model (and the GUI "Xbox 360 .zif/.zig (model or track) -> PC") now converts Xbox 360 TRACKS: the scene and .zig as before, plus TRAK (racing line, every route, checkpoints), COLI (collision incl. the octree) and LOGC (item boxes etc.), converted field by field (nothing is rebuilt) into the PC layout. Checked on Programmer_Track: waypoints, lap objects, collision and logic read back identical through the PC reader, vertices / UVs / faces and the 3 textures identical to the Xbox 360 export. Untested in the PC game. Models convert exactly as before.
- wii-track-data / track-collision-import / track-lap-import also read Xbox 360 track .zif files.

## 1.47.13
- Xbox 360 packfile names: Tracks\Particle_TestTrack, Tracks\Programmer_Track and the three _4p arenas (HOTD_Arena_4p, SeasideHill_Arena_4p, MonkeyBall_Arena_4p) are now recognised (.zif + .zig, 12 more entries; the hash matches exactly). The retail X360 packfile therefore contains Particle_TestTrack and Programmer_Track. 935 of 1105 entries are named by path hash alone. The remaining 170 are per-track side files (two or three next to each track's .zig, plus tiny 12-byte placeholders and SH01 data) whose names are still unknown; not named by any extension up to 4 letters.

## 1.47.12
- Xbox 360 packfile: the 53 unnamed .stz files are the US English set (suffix _US): Ingame\<name>_US.stz (CommonHUD, RaceResults, SpeechBubble ... incl. _4_3), Characters\Race_Results_<name>_US.stz and TrackIntro\Track_Intro_<name>[_4_3]_US.stz. "US" added to the known languages, so xpac-info / xpac-extract name them. All 53 hashes matched. The packfile now has 925 of 1105 entries named by path hash alone; 180 .bin remain.

## 1.47.11
- xpac-info now prints the file name of every entry it knows (the exact game path, or the model name read from the file content, marked "guessed"), the named ones first, and the number of named entries in the header. Before it listed only hashes. On the Xbox 360 packfile.xpac 872 of the 1105 entries are named by path hash alone.

## 1.47.10
- Xbox 360 packfile listing / unpack: Resource/Track/GenericTrack.zif and .zig are now recognised by name (their path hash is checked against the archive, so they only get the name when the entry is really there). Note the folder is Track, not Tracks.

## 1.47.9
- Model GUI: the OBJ export asks whether to export every LOD level, and the Wii / PC / Xbox 360 OBJ imports ask whether the OBJs were exported with every LOD level (the command line already had --all-lods). Without this the GUI could not re-import edited LODs.
- Checked on the PC RyoBike: an edited LOD2 main body (same vertex count) rewrites only that LOD (1421 vertex values), and a LOD3 main body with fewer vertices / triangles is rebuilt (591 -> 394 triangles over its 5 materials); the other LODs and parts stay identical.

## 1.47.8
- Track data extract: the PC RouletteTest has a TRAK version 7 chunk with 0xB0 byte nodes (only version 6, the Wii prototype, has 0xA0); v1.47.7 used 0xA0 for everything below version 8 and failed with
  "unpack_from requires a buffer of at least 1118236 bytes". Fixed. PC RouletteTest gives the same data as the Wii one (159 waypoints, 12 lap objects, 3155 / 5040 collision).

## 1.47.7
- Track data extract: prototype tracks with a TRAK version 6 chunk (RouletteTest: 0xA0 byte nodes instead of 0xB0) no longer fail with "unpack_from requires a buffer of at least ... bytes".
  RouletteTest does contain lap data: 159 waypoints, 12 lap objects (start line + 11 of type 0x3), collision 3155 vertices / 5040 triangles, a 2672 byte LOGC. Importing lap data writes TRAK version 8 (noted in the log).

## 1.47.6
- Mobile .sif/.sig contain only FORE + PVD4 (visibility data): no COLI / TRAK / LOGC / cameras, so there is no stored collision to extract. New `mobile-track-data` (and GUI button in the Track data group)
  DERIVES it from the geometry exactly like mobile-to-wii-track does and writes the files wii-track-data writes (collision.obj, waypoints.csv, racing_line.obj, lap_objects.csv/.obj) plus materials.csv
  (which materials count as solid, which were skipped and why). The files can be edited and imported with track-collision-import / track-lap-import.

## 1.47.5
- .zif/.zig tab: new group "Track data (PC .zif / Wii .sif tracks)": **Extract track data** (collision.obj with surface groups, waypoints.csv, racing_line.obj, lap_objects.csv/.obj, cameras, logic.txt),
  **Import edited collision** (collision.obj -> new COLI with rebuilt octree; `g surface_xxxxxxxx` groups keep their surface hash / flag) and **Import edited lap data** (waypoints.csv / lap_objects.csv ->
  new TRAK). Works on PC (little endian) and Wii (big endian) tracks; other chunks are copied unchanged. CLI: `wii-track-data` (now also .zif), `track-collision-import`, `track-lap-import`.
  The TRAK import regenerates the waypoint graph, cross-sections and racing line from the CSV (road edges become symmetric about the waypoint, one route only, checkpoint count = lap_objects rows - 1).
  Round trip tested on a generated Wii track and a synthetic PC track; untested in game.

## 1.47.4
- `mobile-to-wii-track`: bisect of the crash showed that an EMPTY LOGC chunk crashes the game (B2, B4), while the donor's own LOGC with our TRAK/COLI/FORE loads (B3). The LOGC is now
  built from the bundled Casino Park LOGC (`sasr/data/wii_logc_template.xz`) and re-placed on our track: start position, the 14 item boxes (hash 5f13a00f) spread along the racing line,
  and the three lap gates. `logc_mode` in the library: "start", "boxes" (default), "gates", "empty" (old behaviour). Untested in game.

## 1.47.3
- `mobile-to-wii-track`: Casino Park Hard content is removed from the output. The Casino-only items (CP_Chips, CP_Bumper, flippers, CPH_Gate) are cut from item.Forest, the
  environment map (CP_REFLECTION_HARD) becomes a neutral sky gradient, and leftover donor names (CP_/CPH_/Casino) are renamed in place. Generic items (Zipper, JumpPad,
  item boxes, Robo03) stay. Library: `strip_items=False` / `neutral_env=False` switch this off.

## 1.47.2
- `mobile-to-wii-track` no longer needs a donor track: the record templates, the other forests and the chunk wrappers are bundled (`sasr/data/wii_track_template.xz`, made from CasinoPark_Hard with its track geometry, collision and lap data removed). `--donor-sif/--donor-sig` can still point at another Wii track.
  Usage: `mobile-to-wii-track Samba_SunshineTour.sif Samba_SunshineTour.sig out.sif out.sig [--no-camera-anim]`. The output is identical to the one made with CasinoPark_Hard as donor.
