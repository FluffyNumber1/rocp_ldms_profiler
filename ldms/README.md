# Direct LDMS aggregator

Use the stock LDMS message service and blob_msg_writer. The files under
reference/ are for inspection only. The project builds just the application
tool and an optional HIP example.

## Start the writer

On fat1 with the working LDMS runtime environment, start this in a separate
terminal. Use a fresh directory each run. For concurrent jobs choose a unique
control ID and give it to the application processes. This example uses the
same unauthenticated test listener as the manual run.

```bash
export LDMS_PREFIX="$HOME/ovis/4.5.2"
export PATH="$LDMS_PREFIX/bin:$LDMS_PREFIX/sbin:$PATH"
export LD_LIBRARY_PATH="$LDMS_PREFIX/lib:$LDMS_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -d "$HOME/ovis/mcp-openssl11/lib" ]; then
    export LD_LIBRARY_PATH="$HOME/ovis/mcp-openssl11/lib:$LD_LIBRARY_PATH"
fi
export LDMSD_PLUGIN_LIBPATH="$LDMS_PREFIX/lib/ovis-ldms:$LDMS_PREFIX/lib64/ovis-ldms${LDMSD_PLUGIN_LIBPATH:+:$LDMSD_PLUGIN_LIBPATH}"
export ROCP_CONTROL_JOB=fat1-demo
RUN_DIR=$(mktemp -d "/dev/shm/rocprof-$USER.XXXXXXXX") || exit 1
echo "$RUN_DIR"
cat > "$RUN_DIR/aggregator.conf" <<EOF
msg_enable
load name=blob_msg_writer
config name=blob_msg_writer path=$RUN_DIR container=data message_tag=rocm_device_raw message_tag=rocm_trace_raw message_tag=rocm_pc_raw message_tag=rocprof.control.v2.${ROCP_CONTROL_JOB}.reply
EOF
ldmsd -F -x sock:12411 -a none -c "$RUN_DIR/aggregator.conf" -l "$RUN_DIR/aggregator.log"
```

Keep this running through application exit. Stop with Ctrl+C to flush files.
The [fat1 guide](../control/FAT1_MANUAL_TEST.md) covers the application shell,
library paths, control commands and verification. A remote deployment needs
a reachable host and site-appropriate LDMS authentication.

## Measurement format

The [encoder](../include/wire.hpp) emits one self-contained RLP1 chunk per
LDMS STRING. The stock writer stores its bytes unchanged. No custom daemon
or shared-memory handoff is required. Control commands and replies stay v2 text.
**Existing JSON-only consumers need the new decoder before producers change.**
The [Python reader](read_blob.py) also reads original JSON fat1 captures.
Use Python 3.6+ in the repository root.

```bash
# Snapshot of visible device records, skipping an incomplete trailing message
python3 ldms/read_blob.py --live --counts "$RUN_DIR"/data/rocm_device_raw.DAT.*
# First trace message of each closed segment, as reconstructed JSON lines
python3 ldms/read_blob.py --index 0 "$RUN_DIR"/data/rocm_trace_raw.DAT.*
# Validate closed files and count all event kinds and counters
python3 ldms/read_blob.py --counts "$RUN_DIR"/data/rocm_*.DAT.*
```

Each DAT begins with `blobdat\0`. Its OFFSET file starts with `bloboff\0`
followed by little-endian u64 message starts. The reader subtracts the
first offset minus eight for cumulative rotations. A message ends at the
next start or DAT EOF. For live reads, DAT and OFFSET may become visible at
different times. Retry with a fresh snapshot after a flush. An empty live
result is not evidence of an idle GPU. The example uses tmpfs without automatic
retention. LDMS receipts alone do not establish durable storage.

### RLP1 layout

The bytes are ASCII `RLP1:`, standard padded Base64, then one NUL.
Base64 adds roughly 33% over raw bytes while keeping the tested text transport.
All binary fields are little-endian 8-byte words unless described below.
Strings are a u64 byte length followed by the bytes, without padding.
The 900 KiB default limit includes prefix, Base64 and NUL. Adjust the reader's
`--max-bytes` with the producer limit. Oversize chunks fail publication.

1. Header words in order: PID, window start ns, end ns, window sequence,
   chunk index, chunk count, maximum rows per chunk, actual rows.
2. Producer and job ID strings. Job ID is SLURM_JOB_ID, FLUX_JOB_ID or "none".
   ROCP_CONTROL_JOB is separate. Host window times and SDK timestamps can
   use different clocks.
3. Name count, block count, then the name strings. Name references are
   zero-based and local to the chunk.
4. Each block starts with type, mask, row count and row byte width. Rows begin
   with their zero-based ordinal in this chunk, preserving mixed event order.
   The reader checks widths, name references, dimensions and ordinals.
   There is no checksum. Structural checks cannot detect all bit changes.

| Type | LDMS tag | Layout |
| --- | --- | --- |
| 1 | rocm_device_raw | Periodic counter, instance, profile, epoch and binary64 value |
| 2 | rocm_device_raw | Extended counter with dispatch, symbol and pass fields |
| 3 | rocm_trace_raw | Event kind, operation and fields selected by TraceValidField |
| 4 | rocm_pc_raw | Host-trap PC and hardware location |
| 5 | rocm_pc_raw | Stochastic PC, scheduler snapshot and optional memory counters |

See `layout()` in the reader for the ordered fields and defaults. Unsigned
identifiers remain exact. PC location and snapshot fields use signed integers.
The trace mask describes valid fields, including valid zeros. For PC samples
the mask indicates memory counter presence. Preserve the profile, epoch and
instance when aggregating. Check chunk indices within each stream, process
and window. The reader decodes independent messages and does not infer missing
windows, upstream loss or GPU-wide transition boundaries.

The reader restores the previous JSON object shape on demand. Examples in
[experiments](../experiments/rocprof-output-examples.json) show the decoded
fields. Reading an indexed message decodes only that chunk. Base64 prevents
direct memory-mapped row access in the stored DAT file.
