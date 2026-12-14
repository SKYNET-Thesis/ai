import csv, io, json, os, random, shutil, time
from collections import defaultdict
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

SOURCE = os.environ.get("SOURCE_REPO", "")
NAME = os.environ.get("TARGET_NAME", "Skynet_Halogen")
PRIVATE = os.environ.get("PRIVATE", "1") == "1"
SEED = int(os.environ.get("SEED", "42"))
RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}
WORK = Path(os.environ.get("WORK_DIR", "/tmp/split_work"))
SRC, OUT = WORK / "source", WORK / "out"
DRY_RUN = os.environ.get("DRY_RUN") == "1"
SIZE = int(os.environ.get("SIZE", "256"))
MAP_FILE = Path(os.environ.get("MAP_FILE", "/kaggle/working/split_episodes.json"))
CSV_FILE = Path(os.environ.get("CSV_FILE", "/kaggle/working/split_episodes.csv"))

try:
    from av.video.frame import PictureType
    NO_PICT = PictureType.NONE
except Exception:  # older PyAV
    NO_PICT = 0


def idx(name):
    """'chunk-001' -> 1, 'file-002.parquet' -> 2"""
    return int(name.split("-")[1].split(".")[0])


def episode_files(root):
    return sorted((root / "meta" / "episodes").rglob("*.parquet"))


def write_parquet_safe(table, path):
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


# ----------------------------------------------------------------- resizing
def resize_video(path, fps):
    tmp = path.with_name(path.stem + ".tmp.mp4")
    n_in = 0
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        cc = getattr(stream, "cctx", None) or stream.codec_context
        if (cc.width, cc.height) == (SIZE, SIZE):
            return False  # already done (rerun)
        stream.thread_type = "AUTO"
        with av.open(str(tmp), "w", options={"movflags": "faststart"}) as dst:
            out = dst.add_stream("libsvtav1", rate=fps,
                                 options={"g": "2", "crf": "30", "preset": "12"})
            out.width = out.height = SIZE
            out.pix_fmt = "yuv420p"
            for frame in src.decode(stream):  # pts is kept, so timestamps don't move
                small = frame.reformat(width=SIZE, height=SIZE, format="yuv420p")
                small.pict_type = NO_PICT
                dst.mux(out.encode(small))
                n_in += 1
            dst.mux(out.encode())
    # verify the new file before replacing the original
    with av.open(str(tmp)) as chk:
        s = chk.streams.video[0]
        c2 = getattr(s, "cctx", None) or s.codec_context
        n_out, size = s.frames, (c2.width, c2.height)
    if size != (SIZE, SIZE) or (n_out and n_out != n_in):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{path}: bad re-encode (frames {n_in}->{n_out}, size {size})")
    tmp.replace(path)
    return True


def resize_image(cell):
    if cell is None or cell.get("bytes") is None:
        raise SystemExit("An image cell has no embedded bytes (path-only image); cannot resize.")
    img = Image.open(io.BytesIO(cell["bytes"]))
    if img.size == (SIZE, SIZE):
        return cell
    buf = io.BytesIO()
    img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR).save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": cell.get("path")}


def resize_dataset(root):
    from lerobot.datasets.video_utils import get_video_info

    for leftover in (root / "videos").rglob("*.tmp.mp4"):  # junk from a crashed run
        leftover.unlink()
    for leftover in root.rglob("*.parquet.tmp"):
        leftover.unlink()

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    fps = int(info["fps"])
    cameras = {k: f for k, f in info["features"].items() if f["dtype"] in ("video", "image")}
    for key, feature in cameras.items():
        extra = feature.get("info") or {}
        if extra.get("is_depth_map") or extra.get("video.is_depth_map"):
            raise SystemExit(f"{key} is a depth map; this resize only handles RGB")

        if feature["dtype"] == "video":
            files = [p for p in sorted((root / "videos" / key).rglob("*.mp4"))]
            if not files:
                raise SystemExit(f"No mp4 files found for camera {key}")
            for n, path in enumerate(files, 1):
                did = resize_video(path, fps)
                print(f"resize {key}: {n}/{len(files)}" + ("" if did else " (already done)"), flush=True)
            feature["info"] = get_video_info(files[0])
        else:
            for path in sorted((root / "data").rglob("*.parquet")):
                table = pq.read_table(path)
                i = table.schema.get_field_index(key)
                if i < 0:
                    raise SystemExit(f"{path} has no column {key}")
                field = table.schema.field(i)
                cells = [resize_image(c) for c in table.column(i).to_pylist()]
                table = table.set_column(i, field, pa.array(cells, type=field.type))
                write_parquet_safe(table, path)
                print(f"resized images in {path.name}", flush=True)

        names = feature.get("names") or []
        chan = next((n for n in ("channels", "channel") if n in names), None)
        channels_first = (names.index(chan) == 0) if chan else feature["shape"][0] in (1, 3)
        feature["shape"] = [3, SIZE, SIZE] if channels_first else [SIZE, SIZE, 3]
    info_path.write_text(json.dumps(info, indent=4))
    print(f"Resized to {SIZE}x{SIZE}: {list(cameras)}")


# ------------------------------------------------- pointer repair / verify
def repair_episode_pointers(root):
    """Fix meta/episodes/{chunk,file}_index so they match the episode file's own name."""
    for f in episode_files(root):
        chunk, fidx = idx(f.parent.name), idx(f.name)
        t = pq.read_table(f)
        changed = False
        for name, val in (("meta/episodes/chunk_index", chunk), ("meta/episodes/file_index", fidx)):
            i = t.schema.get_field_index(name)
            if i < 0:
                continue
            if set(t.column(i).to_pylist()) != {val}:
                field = t.schema.field(i)
                t = t.set_column(i, field, pa.array([val] * t.num_rows, type=field.type))
                changed = True
        if changed:
            write_parquet_safe(t, f)
            print(f"repaired meta pointers in {f.name}")


def repair_data_pointers(root):
    """Point every episode at the data parquet that REALLY contains it
    (fixes references to files that don't exist, e.g. a missing file-002.parquet)."""
    actual = {}
    for f in sorted((root / "data").rglob("*.parquet")):
        eps = pq.read_table(f, columns=["episode_index"]).column(0).to_pylist()
        for ep in set(eps):
            actual[ep] = (idx(f.parent.name), idx(f.name))
    for f in episode_files(root):
        t = pq.read_table(f)
        names = t.schema.names
        if not {"episode_index", "data/chunk_index", "data/file_index"} <= set(names):
            continue
        eps = t.column("episode_index").to_pylist()
        changed = False
        for col, pos in (("data/chunk_index", 0), ("data/file_index", 1)):
            old = t.column(col).to_pylist()
            new = [actual[e][pos] if e in actual else o for e, o in zip(eps, old)]
            if new != old:
                i = t.schema.get_field_index(col)
                field = t.schema.field(i)
                t = t.set_column(i, field, pa.array(new, type=field.type))
                changed = True
        if changed:
            write_parquet_safe(t, f)
            print(f"repaired data pointers in {f.name}")


def verify_files(root, label=""):
    """Every data / video file referenced by the episode metadata must exist."""
    info = json.loads((root / "meta" / "info.json").read_text())
    data_tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    vid_tpl = info.get("video_path",
                       "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    video_keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    missing, n_eps, ep_ids = set(), 0, []
    for f in episode_files(root):
        t = pq.read_table(f)
        names = set(t.schema.names)
        n_eps += t.num_rows
        if "episode_index" in names:
            ep_ids += t.column("episode_index").to_pylist()

        def combos(ck, fk):
            if ck in names and fk in names:
                return set(zip(t.column(ck).to_pylist(), t.column(fk).to_pylist()))
            return set()

        for c, i in combos("data/chunk_index", "data/file_index"):
            p = root / data_tpl.format(chunk_index=c, file_index=i)
            if not p.exists():
                missing.add(str(p.relative_to(root)))
        for k in video_keys:
            for c, i in combos(f"videos/{k}/chunk_index", f"videos/{k}/file_index"):
                p = root / vid_tpl.format(video_key=k, chunk_index=c, file_index=i)
                if not p.exists():
                    missing.add(str(p.relative_to(root)))
    if missing:
        raise SystemExit(f"[{label}] {len(missing)} referenced file(s) are missing, e.g.:\n  "
                         + "\n  ".join(sorted(missing)[:20]))
    if n_eps != info["total_episodes"]:
        raise SystemExit(f"[{label}] meta/episodes has {n_eps} rows but info.json says "
                         f"{info['total_episodes']}")
    if len(set(ep_ids)) != len(ep_ids):
        raise SystemExit(f"[{label}] duplicate episode_index values in meta/episodes")
    print(f"[{label}] verified: {n_eps} episodes, all referenced files exist")


# ------------------------------------------------------------------ splitting
def assign_splits(ep_ids, tasks_col, target, seed):
    groups = defaultdict(list)
    for ep, tasks in zip(ep_ids, tasks_col):
        groups[tuple(sorted(map(str, tasks)))].append(ep)
    rng = random.Random(seed)
    ordered = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        ordered += groups[key]
    total = len(ordered)
    splits = {k: [] for k in RATIOS}
    for n, ep in enumerate(ordered, 1):
        open_splits = [k for k in splits if len(splits[k]) < target[k]]
        best = max(open_splits, key=lambda k: target[k] * n / total - len(splits[k]))
        splits[best].append(ep)
    return {k: sorted(v) for k, v in splits.items()}, len(groups)


def write_split_files(splits, ep_ids, lengths, tasks_col):
    split_of = {ep: k for k, v in splits.items() for ep in v}
    new_idx = {ep: n for v in splits.values() for n, ep in enumerate(v)}
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_FILE, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode_index", "split", "new_episode_index", "length", "tasks"])
        for ep, ln, tk in sorted(zip(ep_ids, lengths, tasks_col)):
            w.writerow([ep, split_of[ep], new_idx[ep], ln, " | ".join(map(str, tk))])
    MAP_FILE.write_text(json.dumps(splits))
    print(f"Saved split table: {CSV_FILE} ({len(ep_ids)} rows) and {MAP_FILE}")


def main():
    from huggingface_hub import HfApi, snapshot_download
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    free = shutil.disk_usage(WORK.parent if WORK.parent.exists() else "/").free / 1e9
    print(f"Free disk: {free:.1f} GB")

    if DRY_RUN:
        user = "local"
    else:
        user = os.environ["TARGET_USER"]
        who = HfApi().whoami()  # fails early if the token is bad
        if who["name"] != user:
            raise SystemExit(f"HF_TOKEN belongs to {who['name']}, but the target account is {user}")
        role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
        if role == "read":
            raise SystemExit("HF_TOKEN is read-only; create a token with WRITE access")
        snapshot_download(SOURCE, repo_type="dataset", local_dir=SRC)

    info_path = SRC / "meta" / "info.json"
    if not info_path.exists():
        raise SystemExit(f"{SOURCE} is not a LeRobot dataset (no meta/info.json). Files: "
                         f"{sorted(str(p.relative_to(SRC)) for p in SRC.rglob('*') if p.is_file())[:30]}")
    version = json.loads(info_path.read_text())["codebase_version"]
    if version != "v3.0":
        raise SystemExit(f"Dataset is {version}, this notebook needs v3.0. Convert it first.")

    repair_episode_pointers(SRC)
    repair_data_pointers(SRC)
    verify_files(SRC, "source")
    resize_dataset(SRC)
    verify_files(SRC, "source after resize")

    # The repo_id set here becomes the prefix: <user>/<NAME>_train, _val, _test
    ds = LeRobotDataset(f"{user}/{NAME}", root=SRC)
    eps = ds.meta.episodes
    ep_ids = [int(x) for x in eps["episode_index"]]
    lengths = [int(x) for x in eps["length"]]
    tasks_col = [list(t) for t in eps["tasks"]]
    total = len(ep_ids)
    if total != ds.meta.total_episodes:
        raise SystemExit(f"episode rows ({total}) != total_episodes ({ds.meta.total_episodes})")
    print(f"Source: {total} episodes, {ds.meta.total_frames} frames")

    # Exact 70/10/20 episode counts
    target = {k: round(total * r) for k, r in RATIOS.items() if k != "train"}
    target["train"] = total - sum(target.values())
    splits, n_groups = assign_splits(ep_ids, tasks_col, target, SEED)

    assert sorted(sum(splits.values(), [])) == sorted(ep_ids), "splits overlap or miss episodes"
    assert {k: len(v) for k, v in splits.items()} == target, "split sizes are wrong"
    print(f"{n_groups} task group(s). Episodes per split:", {k: len(v) for k, v in splits.items()})

    # Saved BEFORE the slow part, so the ids survive even if something crashes later
    write_split_files(splits, ep_ids, lengths, tasks_col)

    shutil.rmtree(OUT, ignore_errors=True)
    result = split_dataset(ds, splits, output_dir=OUT)

    assert sum(d.meta.total_frames for d in result.values()) == ds.meta.total_frames, \
        "frame count mismatch"
    for name, d in result.items():
        assert d.meta.total_episodes == len(splits[name]), f"{name}: episode count mismatch"
        verify_files(Path(d.root), name)

    for name, d in result.items():
        print(f"{name}: {d.meta.total_episodes} episodes, {d.meta.total_frames} frames -> {d.repo_id}")
        if DRY_RUN:
            continue
        for attempt in range(1, 4):
            try:
                d.push_to_hub(private=PRIVATE)
                break
            except Exception as e:
                print(f"upload attempt {attempt} failed: {e!r}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(30)
        print(f"uploaded: https://huggingface.co/datasets/{d.repo_id}")
        try:
            HfApi().upload_file(path_or_fileobj=str(CSV_FILE), path_in_repo="split_episodes.csv",
                                repo_id=d.repo_id, repo_type="dataset")
        except Exception as e:  # not critical
            print(f"could not upload split_episodes.csv to {d.repo_id}: {e!r}")


if __name__ == "__main__":
    main()
