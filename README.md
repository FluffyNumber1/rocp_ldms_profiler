# ROCprofiler to LDMS

The HIP application loads `build/librocprof_ldms_tool.so`. The tool collects
SDK records, groups them into windows, and publishes JSON batches as LDMS STRING
messages directly to the aggregator. Its installed `blob_msg_writer` writes
the messages to tmpfs. No project-specific plugin or daemon runs between them.

```text
HIP application + ROCprofiler SDK + tool  -->  ldmsd  -->  blob_msg_writer  -->  DAT / OFFSET
              application worker         <--  ldmsd  <--  ldms_msg_publish
              application replies        -->  ldmsd
```

## Run the example

Build on the application host with matching ROCprofiler SDK and LDMS headers
and libraries. The example requires HIP. Adjust the library directory for
installations using lib64.

```bash
export ROCM_PATH=/opt/rocm LDMS_PREFIX="/opt/ldms"
make -j4 tool vector-add LDMS_LIBDIR="$LDMS_PREFIX/lib"
```

1. On the aggregator, follow the [writer setup](ldms/README.md). Start it first.
2. On the application host, use [config/rocprofiler.conf](config/rocprofiler.conf).
   It targets the same host on port 12411. For a remote aggregator, set
   `[ldms] host` to its reachable name and match its port and authentication.
3. Launch from the repository root. Use the same control ID as the writer
   example if you want commands and stored replies. Omit the control export
   for measurements alone.

```bash
export ROCP_CONTROL_JOB=example-job
ROCM_LDMS_CONFIG="$PWD/config/rocprofiler.conf" \
ROCP_TOOL_LIBRARIES="$PWD/build/librocprof_ldms_tool.so" \
  ./build/vector_add --seconds 600
```

The shipped INI starts SQ_WAVES on SDK agent 0 every 100 ms plus kernel
dispatch and memory-copy traces. The worker flushes and publishes every
second, with at most 256 records per message. SDK ordinals are not physical
GPU identities. The sample uses unauthenticated LDMS for local testing.

For live control, run this in another shell with the LDMS client environment
on the aggregator. Bash sends the text following <<< to the publisher on stdin.
Wait for the application reply before each change. Rebuild the tool and use the
new unversioned command and reply tags together. Older senders are incompatible.

```bash
export ROCP_CONTROL_JOB=example-job
ldms_msg_publish -x sock -h 127.0.0.1 -p 12411 -a none -P 0600 \
  -m "rocprof.control.${ROCP_CONTROL_JOB}.command" -t string \
  <<< "status"
# After collection starts, request a profile absent from the startup INI.
ldms_msg_publish -x sock -h 127.0.0.1 -p 12411 -a none -P 0600 \
  -m "rocprof.control.${ROCP_CONTROL_JOB}.command" -t string \
  <<< "counters drain device_trace SQ_INSTS_VALU 200"
```

The application subscribes to rocprof.control.<job>.command and returns
results on rocprof.control.<job>.reply. Use one sender and wait for each
process to reply before sending another change. Each process handles commands
in local arrival order. A delayed command can override a more recent request.

| Example payload | Effect |
| --- | --- |
| `status` | Report the current collector state |
| `pause drain` | Stop active collectors and publish buffered records |
| `resume drain device_trace 0 100` | Start the initial device group at 100 ms with tracing |
| `counters drain device_trace SQ_INSTS_VALU 200` | Prepare or reuse a counter profile, retaining tracing |
| `select discard trace 0 100` | Keep tracing and discard pending records from stopped collectors |

Use `drain` or `discard` on changes. The requested mode is the complete
desired set (`device`, `device_trace`, `trace`, `pc` or `pc_trace`).
The group and interval on `select` and `resume` apply only to device counting.
Group indices are process-local. Use names when profile histories differ.
Interval-only changes wake the sampling thread without restarting its context.
Only services configured at launch can be enabled. Live dispatch/replay
control is unsupported. A successful reply does not guarantee a GPU-wide
boundary or that other processes received the same command.

## Output and migration

See the [output contract and example](ldms/README.md#measurement-format).
Each LDMS STRING contains a JSON object with one ordered `columns` list and
a `records` array of rows. Consumers of RLP1 or older JSON object records must
update their parsers. Control messages and the LDMS tags are unchanged.
The publisher always sends measurements. The former benchmark settings
`output_mode=encode`, `output_mode=discard` and `noop=true` are rejected.
The separate `discard` command policy still works.

The SDK, callback buffers, serialization and LDMS connections live in the
application. A crash can lose pending data. An independent writer can retain
messages already received. No shared-memory relay is involved.

## Select a collection mode

Edit `config/rocprofiler.conf`. PC sampling, periodic device counters, and
dispatch counters are separate modes because they compete for GPU performance
monitoring resources. Trace can accompany PC, device, or single-pass dispatch
counting. This implementation requires tracing disabled during kernel replay
so replayed executions are not reported as ordinary application events.

PC sampling:

```ini
[pc]
enabled=true
method=stochastic
interval_cycles=1048576

[device]
enabled=false

[trace]
enabled=false
```

For host-trap PC sampling, change the PC section to:

```ini
[pc]
enabled=true
method=host_trap
interval_us=100000
```

`method` defaults to `stochastic` for existing configuration files. `host-trap`
is also accepted as a spelling of `host_trap`. Stochastic uses `interval_cycles`;
host-trap uses `interval_us` (microseconds, default 100000 = 100 ms). The interval
setting for the other method is ignored. ROCm 7.2's TIME sampling unit maps to
microseconds, as shown in AMD's [PC-sampling implementation](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.0/projects/rocprofiler-sdk/source/lib/rocprofiler-sdk/pc_sampling/ioctl/ioctl_adapter.cpp).

The tool queries each GPU's advertised method/unit support, skips unsupported
GPUs with a log message, and fails initialization if none support the requested
method. It does not switch methods automatically. The selected interval is
clamped to the SDK's supported range, with power-of-two adjustment when required;
the startup log shows the effective interval and the requested value. Host-trap
still requires a supported GPU, driver, firmware and ROCm stack; it does not
enable PC sampling on arbitrary GPUs.

PC records include `sampling_method`. Host-trap carries the
PC, timestamp, dispatch/correlation IDs, active-lane mask, workgroup and hardware
location fields. It does not carry stochastic instruction/issue/stall snapshots
or memory counters. For host-trap rows, `wave_count` and `wave_issued` are zero
placeholders, the stochastic-only signed fields are `-1`, and
`has_memory_counter=0`; these placeholders must not be treated as measurements.

Periodic device counters:

```ini
[pc]
enabled=false

[device]
enabled=true
interval_ms=50
counters=SQ_WAVES

[trace]
enabled=false
```

Application tracing:

```ini
[pc]
enabled=false

[device]
enabled=false

[trace]
enabled=true
```

The trace event flags choose which categories are collected. The old
`trace.fast_json` flag is ignored. `trace.batched_callbacks` caches event
name lookups and inserts each callback's records into the window as a batch.

Device output contains one record per counter instance. When `value_valid` is `"0"`, the numeric zero is a placeholder for a non-finite value.

### Dispatch counters and kernel replay

Implemented from AMD's [SDK replay how-to](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/how-to/using-kernel-replay.html),
[replay API](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/api-reference/kernel_replay.html),
and [dispatch counting API](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/include/rocprofiler-sdk/dispatch_counting_service.h).
The replay contract was checked against AMD's development headers and queue
implementation on October 7, 2026. It is experimental and may change.

**Use ROCm Core SDK 10.1.0 (ROCprofiler-SDK 1.4.1) for the released beta.**
AMD's [October 5, 2026 release notes](https://rocm.docs.amd.com/en/latest/about/release-notes.html#kernel-replay-feature-beta)
list kernel replay and its custom-tool callback domain. A supporting development
SDK is also an option. ROCm 7.2 does not include replay; its dispatch API supports
single-pass counting. Replay requires matching SDK headers and libraries containing
`rocprofiler-sdk/experimental/kernel_replay.h`. The build detects that
header; requesting replay without it fails tool initialization before connecting
to LDMS. Existing modes do not configure the replay service or its allocation
tracker. `CPPFLAGS=-DROCM_LDMS_HAS_KERNEL_REPLAY=0` can explicitly disable replay
when building against experimental headers. Do not mix development headers with
an older SDK library. AMD's `rocprofv3 --replay-mode` flags are CLI options; our
custom tool selects this service through the INI and SDK callbacks.

| Collection | What it measures | Collection control |
|---|---|---|
| PC sampling | Sampled instruction locations and supported wave information | `pc.method` and microsecond/cycle interval |
| Device counters | GPU-wide counter readings over time | `device.interval_ms`, counters, agents |
| Dispatch counters | One counter group for selected kernel executions | `[dispatch] method=single`, kernel/occurrence filters |
| Replay counters | Multiple counter groups on repeated executions of the same selected dispatch | `[dispatch] method=kernel_replay`, one group per pass |
| Application tracing | Selected API, kernel, copy, allocation and other event timelines | `[trace]` event flags; publication interval does not throttle collection |

For replay, disable `[pc]`, `[device]` and `[trace]` and enable:

```ini
[dispatch]
enabled=true
method=kernel_replay
agents=0
counter_groups=SQ_WAVES,GRBM_COUNT;GRBM_GUI_ACTIVE
kernel_include=.*
kernel_exclude=
first_dispatch=1
every_n=100
max_dispatches=10
```

Commas join counters within a group; semicolons separate groups. Each group
must fit one hardware counter pass on every selected GPU. Names are resolved
against that GPU's supported counters, and SDK profile creation validates the
group's hardware resources; failure stops initialization instead of silently
omitting counters. These are example counter names, not a universal preset.
The tool does not automatically partition an oversized counter group.
`agents` uses SDK GPU ordinals, as the existing device collector does.

Filters use C++ ECMAScript regex search on the SDK symbol name, often mangled.
Exclusion wins. Occurrences are counted per GPU after name filtering:
`first_dispatch=1,every_n=100` selects occurrences 1, 101, 201, etc., up to
`max_dispatches` selected dispatches on each GPU. Zero explicitly removes that
limit; the default is 100. Unselected dispatches execute once without dispatch
counter collection. Unknown names only match filters that accept an empty string.
For the single-pass comparison use `method=single` with exactly one group,
for example `counter_groups=SQ_WAVES,GRBM_COUNT`, and identical filters.

For two groups a selected dispatch executes **two total passes**, with group 0
on pass 0 and group 1 on pass 1. Replay runs synchronously on the submitting
thread; it is not background periodic device sampling. SDK snapshot, restore,
draining and per-agent serialization can materially change application timing.
One group executes once without a replay snapshot. PC sampling and periodic
device counting are disabled with either dispatch mode; this first replay
integration collects hardware counters, not ATT or application traces.

Results reuse the counter message tag, and envelope. Added fields
are `collection_method` (`device`, `dispatch`, `kernel_replay`), `kernel_id`,
`kernel_name`, `counter_group`, `replay_pass`, `replay_pass_count`,
`requested_pass_count`, `dispatch_start_ns` and `dispatch_end_ns`.
Pass/group indices are zero-based. Join rows using producer/job/pid/agent/
dispatch ID **and pass**, not dispatch ID alone: all passes share that ID.
`sample_timestamp` is the epoch time of callback normalization; dispatch start/end
are SDK timestamps on its clock, and are zero for periodic device readings.
Raw messages keep the complete symbol.

If the SDK declines a snapshot, or bypasses replay for a graph/multi-packet
submission, ordinary counting collects group 0 only. The output reports one
actual pass and the requested group count; missing groups must not be interpreted
as zero-valued measurements. `collection_method=kernel_replay` identifies the
requested method; `replay_pass_count>1` identifies an actual replay pass.


Counter record dispatch timestamps provide each profiled kernel's GPU duration.
Dispatch shutdown drains outstanding record callbacks before final publication,
with a bounded 30-second wait that reports incomplete collection.

Use replay only on kernels whose memory and synchronization behavior meet
AMD's limitations. It restores tracked coarse-grained VRAM and module globals,
not managed memory, `hipMallocAsync` allocations or host memory. Other-thread
async copies are not fenced, and there is no MPI coordination. Graph and
multi-packet launches run once. Start with a small compute workload and a low
dispatch limit before trying long or concurrent applications.

For PC sampling, also export `ROCPROFILER_PC_SAMPLING_BETA_ENABLED=1` before launch.
