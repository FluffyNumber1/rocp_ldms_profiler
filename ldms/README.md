# Direct LDMS aggregator

Use the stock LDMS message service and blob_msg_writer. The files under
reference/ are for inspection only. The project builds just the application
tool and an optional HIP example.

## Start the writer

Start the writer in a separate terminal. Adjust LDMS_PREFIX for your
installation. Use a unique control ID for each concurrent job and pass it
to every participating process. The unauthenticated listener is for isolated
testing only and may bind all interfaces.

```bash
export LDMS_PREFIX=/opt/ldms
export PATH="$LDMS_PREFIX/bin:$LDMS_PREFIX/sbin:$PATH"
export LD_LIBRARY_PATH="$LDMS_PREFIX/lib:$LDMS_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LDMSD_PLUGIN_LIBPATH="$LDMS_PREFIX/lib/ovis-ldms:$LDMS_PREFIX/lib64/ovis-ldms${LDMSD_PLUGIN_LIBPATH:+:$LDMSD_PLUGIN_LIBPATH}"
export ROCP_CONTROL_JOB=example-job
RUN_DIR=$(mktemp -d "/dev/shm/rocprof-$USER.XXXXXXXX") || exit 1
echo "$RUN_DIR"
cat > "$RUN_DIR/aggregator.conf" <<EOF
msg_enable
load name=blob_msg_writer
config name=blob_msg_writer path=$RUN_DIR container=data message_tag=rocm_device_raw message_tag=rocm_trace_raw message_tag=rocm_pc_raw message_tag=rocprof.control.${ROCP_CONTROL_JOB}.reply
EOF
ldmsd -F -x sock:12411 -a none -c "$RUN_DIR/aggregator.conf" -l "$RUN_DIR/aggregator.log"
```

Keep this running through application exit. Stop with Ctrl+C to flush files.
See the [application setup](../README.md#run-the-example). A remote deployment needs
a reachable host and site-appropriate LDMS authentication.

## Measurement format

The [publisher](../include/publisher.hpp) sends one NUL-terminated JSON object
per LDMS STRING. The stock writer stores the payload unchanged. A message
contains the producer, scheduler job ID (or "none"), PID, host window bounds
in Unix ns, sequence, zero-based chunk index, chunk count and record limit.
The control job ID is separate. SDK timestamps can use different clocks.

Each chunk carries its own column names. Read a value by finding the field
in `columns` and taking the same position in each row. This shortened example
shows two instances of one device counter.

```json
{
  "schema": "rocm_device_raw_window",
  "columns": ["counter_name", "counter_instance_id", "value", "collection_epoch"],
  "records": [
    ["SQ_WAVES", "1225542048598196224", 24576, "1"],
    ["SQ_WAVES", "1225542048598200320", 28672, "1"]
  ]
}
```

The field lists are the `write_record` functions in [device.cpp](../src/device.cpp),
[trace.cpp](../src/trace.cpp) and [pc.cpp](../src/pc.cpp). Keep their fields
unconditional so every row matches its header. Row-level unsigned integers
use decimal strings to preserve 64-bit precision. Signed PC fields and
counter values are JSON numbers. Parse header timestamps as exact integers.
Use `valid_fields` for trace validity, `value_valid` for counters, and
`sampling_method` and `has_memory_counter` for PC fields. Zero placeholders
can represent unavailable fields.

DAT starts with `blobdat\0` and contains consecutive NUL-terminated messages.
OFFSET starts with `bloboff\0` and contains little-endian 64-bit message starts.
Some writer versions retain cumulative offsets across rotation. For those files
subtract the first offset minus eight to obtain segment-local starts.
Read the final files after the writer closes. Live file sizes can lag.


The default 900 KiB message cap includes the terminator. Reduce
`max_records_per_message` if large kernel names cause oversized chunks.
The previous RLP1 format requires its historical decoder. No decoder is
needed to store the new JSON messages. Replies are plain text with the operation and resulting state.
