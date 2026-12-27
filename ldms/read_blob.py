"""Read one indexed LDMS measurement chunk or stream a segment as JSON lines."""
import argparse
import base64
import json
import math
import os
from pathlib import Path
import struct
import sys

TAGS = {1: "rocm_device_raw", 2: "rocm_device_raw", 3: "rocm_trace_raw",
        4: "rocm_pc_raw", 5: "rocm_pc_raw"}
TRACE = ("start_timestamp end_timestamp", "correlation_internal correlation_external",
         "thread_id", "agent_id", "queue_id", "kernel_id", "dispatch_id",
         "src_agent_id", "dst_agent_id", "bytes", "address", "src_address",
         "dst_address", "flags", "version", "instance",
         "private_segment_size group_segment_size workgroup_x workgroup_y workgroup_z grid_x grid_y grid_z")
DEVICE = "agent_id sample_timestamp counter_instance_id counter_id counter_name value_valid counter_group collection_epoch value"
DISPATCH = "collection_method dispatch_id kernel_id kernel_name replay_pass replay_pass_count requested_pass_count dispatch_start_ns dispatch_end_ns"
PC = "agent_id timestamp dispatch_id correlation_internal correlation_external code_object_id code_object_offset exec_mask workgroup_x workgroup_y workgroup_z wave_in_group"
LOCATION = "chiplet shader_engine shader_array cu_or_wgp_id simd_id wave_slot pipe_id hardware_workgroup_slot vm_id queue_id ace_id"
ISSUE = "instruction_type reason_not_issued issue_valu issue_matrix issue_lds issue_lds_direct issue_scalar issue_vmem_tex issue_flat issue_exp issue_misc issue_brmsg stall_valu stall_matrix stall_lds stall_lds_direct stall_scalar stall_vmem_tex stall_flat stall_exp stall_misc stall_brmsg dual_issue_valu"
MEMORY = "memory_load_count memory_store_count memory_bvh_count memory_sample_count memory_ds_count memory_km_count"
NAMES = {"counter_name", "collection_method", "kernel_name", "kind_name", "operation_name"}
SIGNED = set((LOCATION + " " + ISSUE + " " + MEMORY).split())


def layout(kind, mask):
    if kind == 3 and mask < 1 << len(TRACE):
        fields = "kind operation kind_name operation_name"
        defaults = dict.fromkeys(" ".join(TRACE).split(), "0")
        defaults["valid_fields"] = str(mask)
        for bit, names in enumerate(TRACE):
            if mask & (1 << bit):
                fields += " " + names
    elif kind in (1, 2) and mask == 0:
        fields = DEVICE + (" " + DISPATCH if kind == 2 else "")
        defaults = dict.fromkeys(DISPATCH.split(), "0")
        defaults.update(collection_method="device", kernel_name="",
                        replay_pass_count="1", requested_pass_count="1")
    elif (kind == 4 and mask == 0) or (kind == 5 and mask in (0, 1)):
        fields = PC + " " + LOCATION
        defaults = dict.fromkeys((ISSUE + " " + MEMORY).split(), -1)
        defaults.update(sampling_method="host_trap" if kind == 4 else "stochastic",
                        wave_count="0", wave_issued="0", has_memory_counter=str(mask))
        if kind == 5:
            fields += " wave_count wave_issued " + ISSUE
        if mask:
            fields += " " + MEMORY
    else:
        raise ValueError("unknown record type or field mask")
    keys = fields.split()
    # PC queue_id is signed (sentinel -1), whereas trace queue_id is u64.
    fmt = "".join("d" if k == "value" else "q" if kind in (4, 5) and k in SIGNED else "Q" for k in keys)
    return keys, defaults, struct.Struct("<Q" + fmt)


def decode(payload, tag):
    if not payload.endswith(b"\0"):
        raise ValueError("incomplete payload")
    if payload.startswith(b"{"):  # Original fat1 captures
        msg = json.loads(payload[:-1])
        if msg["schema"] != tag + "_window" or not isinstance(msg["records"], list):
            raise ValueError("legacy tag/schema mismatch")
        return msg
    if not payload.startswith(b"RLP1:"):
        raise ValueError("unknown measurement version")
    data = base64.b64decode(payload[5:-1], validate=True)
    pos = 0

    def words(n):
        nonlocal pos
        result = struct.unpack_from("<" + "Q"*n, data, pos)
        pos += n*8
        return result

    def text():
        nonlocal pos
        length, = words(1)
        if length > len(data)-pos:
            raise ValueError("truncated string")
        pos += length
        return data[pos-length:pos].decode("utf-8", "surrogateescape")

    pid, start, end, seq, chunk, chunks, limit, count = words(8)
    producer, job = text(), text()
    nstrings, blocks = words(2)
    if not (chunk < chunks and 0 < count <= limit and 0 < blocks <= count
            and count <= len(data)//8 and nstrings <= len(data)//8):
        raise ValueError("invalid message dimensions")
    names = [text() for _ in range(nstrings)]
    records = [None] * count
    for _ in range(blocks):
        kind, mask, n, stride = words(4)
        if TAGS.get(kind) != tag:
            raise ValueError("record type does not match LDMS tag")
        keys, defaults, row = layout(kind, mask)
        if not n or stride != row.size or n*stride > len(data)-pos:
            raise ValueError("invalid block size")
        for _ in range(n):
            index, *values = row.unpack_from(data, pos)
            pos += stride
            if index >= count or records[index] is not None:
                raise ValueError("invalid or duplicate row ordinal")
            record = defaults.copy()
            for key, v in zip(keys, values):
                if key in NAMES:
                    if v >= len(names):
                        raise ValueError("invalid name reference")
                    v = names[v]
                elif key == "value":
                    if not math.isfinite(v):
                        raise ValueError("nonfinite measurement")
                elif kind not in (4, 5) or key not in SIGNED:
                    v = str(v)
                record[key] = v
            records[index] = record
    if pos != len(data) or None in records:
        raise ValueError("extra data or missing rows")
    return dict(schema=tag+"_window", producer=producer, job_id=job, pid=pid,
                window_start_ns=start, window_end_ns=end, window_sequence=seq,
                chunk_index=chunk, chunk_count=chunks, records_max_len=limit, records=records)


def messages(path, index=None, live=False, max_bytes=900*1024):
    tag, sep, suffix = path.name.partition(".DAT.")
    if not sep or tag not in TAGS.values():
        raise ValueError("expected a measurement DAT segment")
    with path.open("rb") as data, path.with_name(tag+".OFFSET."+suffix).open("rb") as idx:
        for file, magic in ((data, b"blobdat\0"), (idx, b"bloboff\0")):
            header = file.read(8)
            if live and len(header) < 8 and magic.startswith(header):
                return
            if header != magic:
                raise ValueError("invalid segment header")
        size = os.fstat(data.fileno()).st_size
        entries, tail = divmod(os.fstat(idx.fileno()).st_size-8, 8)
        if not live and (tail or (not entries and size != 8)):
            raise ValueError("incomplete offset index")
        if index is not None and not 0 <= index < entries:
            raise ValueError("message index outside segment")
        if not entries:
            return

        def offset(i):
            idx.seek(8+i*8)
            return struct.unpack("<Q", idx.read(8))[0]

        # The referenced writer retains cumulative byte counts on rotation.
        base = offset(0)-8
        if base < 0:
            raise ValueError("bad initial offset")
        for i in range(entries) if index is None else [index]:
            begin = offset(i)-base
            end = offset(i+1)-base if i+1 < entries else size
            if live and i+1 == entries:
                end = min(end, begin+max_bytes)
            if live and (begin >= size or end > size):
                return
            if not (8 <= begin < end <= size and end-begin <= max_bytes):
                raise ValueError("invalid offset range or oversized payload")
            data.seek(begin)
            payload = data.read(end-begin)
            if live and i+1 == entries:
                # DAT may be ahead of the last visible index entry.
                last = payload.find(b"\0")
                if last < 0 and len(payload) == max_bytes:
                    raise ValueError("oversized live payload")
                if last < 0:
                    return
                payload = payload[:last+1]
            yield decode(payload, tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", nargs="+", type=Path)
    parser.add_argument("--index", type=int, help="zero-based message within each file")
    parser.add_argument("--live", action="store_true", help="skip uncommitted tails")
    parser.add_argument("--max-bytes", type=int, default=900*1024)
    parser.add_argument("--counts", action="store_true")
    args = parser.parse_args()
    from collections import Counter
    counts = Counter()
    try:
        for path in args.segments:
            for msg in messages(path, args.index, args.live, args.max_bytes):
                if args.counts:
                    for rec in msg["records"]:
                        counts[rec.get("counter_name") or rec.get("kind_name") or rec.get("sampling_method")] += 1
                else:
                    print(json.dumps(msg, separators=(",", ":")))
        if args.counts:
            print(json.dumps(counts, sort_keys=True))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        sys.exit(f"{path}: {exc}")
