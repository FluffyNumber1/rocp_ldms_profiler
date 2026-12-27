# Job-wide ROCprofiler control through native LDMS

For the step-by-step SSH demonstration with three terminals, see
[FAT1_MANUAL_TEST.md](FAT1_MANUAL_TEST.md).

One `ldms_msg_publish` command to the aggregator reaches every connected
application subscribed to the same job tag. No custom controller, token, hash,
registry, or control plugin is required. The aggregator hosts the blob writer.
SDK contexts live inside each application, not in the aggregator.

## Flow and code

```text
terminal: ldms_msg_publish -> aggregator message service
    -> each application's exact-tag remote subscription
    -> ControlBus bounded queue (LDMS callback does no SDK work)
    -> tool.cpp publication worker, under the lifecycle mutex
    -> compare requested state -> stop/flush only affected collectors -> start changes
    -> per-process result on the job reply tag and in application stderr
```

* `include/control_protocol.hpp`: bounded text command parsing.
* `src/control_bus.cpp` / `include/control_bus.hpp`: native LDMS subscription,
  transport and bounded queue. LDMS handles transport authentication and message
  permissions; the tool adds no publisher-UID or admin/app-user restriction.
* `src/tool.cpp`: `handle_control()` checks command order; `transition()` calls
  the collector stop/flush/select/start functions on the existing worker.
* Existing collectors retain SDK contexts, buffers and counter profiles on pause.
  Final application shutdown destroys resources.

The custom `rocprofctl.cpp` and its build target were removed. Old v1 commands,
`ROCP_CONTROL_ID` and `ROCP_CONTROL_TOKEN` are no longer the control interface.

## Launch setup (application nodes)

Use the working ROCm/LDMS library environment, then rebuild:

```bash
make tool vector-add ROCM_PATH=/opt/rocm LDMS_PREFIX="$HOME/ovis/4.5.2" \
  LDMS_LIBDIR="$HOME/ovis/4.5.2/lib"
```

Use the [direct aggregator setup](../ldms/README.md). The aggregator
must enable its native message service (`msg_enable`). All applications must
connect their control rail to this same aggregator; an existing measurement
forwarding hierarchy does not automatically route commands in reverse.

Example application configuration for fat1 with its aggregator on port 12411:

```ini
[tool]
window_ms=1000
max_records_per_message=256
[ldms]
host=127.0.0.1
port=12411
xprt=sock
auth=none
message_type=string
[device]
enabled=true
agents=0
counters=SQ_WAVES
counter_groups=SQ_INSTS_VALU
interval_ms=100
flush_on_window=true
[trace]
enabled=true
flush_on_window=true
hip_runtime=false
kernel_dispatch=true
memory_copy=true
[pc]
enabled=false
[dispatch]
enabled=false
```

Group 0 is `counters`; group 1 is the first `counter_groups` entry. All processes
must prepare equivalent groups before launch. Counter availability depends on
the GPU/SDK. `agents=0` is an SDK ordinal, not an established HIP device mapping.

**Terminal 1, fat1:** save that configuration as `job-control.conf`. With the
aggregator already running, launch the ten-minute test:

```bash
export ROCP_CONTROL_JOB="fat1-control-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$ROCP_CONTROL_JOB"                 # copy this value to Terminal 2
export ROCP_CONTROL_HOST=127.0.0.1
export ROCP_CONTROL_PORT=12411
ROCM_LDMS_CONFIG="$PWD/job-control.conf" \
ROCP_TOOL_LIBRARIES="$PWD/build/librocprof_ldms_tool.so" \
  build/vector_add --seconds 600 >application.log 2>&1
```

For your own application, replace `build/vector_add --seconds 600` with its
command. For a multi-node job export the **same** `ROCP_CONTROL_JOB` and reachable
aggregator hostname/port to every process before launch. Generate this scope
once per job attempt, not once per rank; use a cluster/job/attempt name to avoid
reusing an old job's scope. Leaving it unset disables live control.

## Send commands (terminal on the aggregator or a connected host)

**Terminal 2, fat1 for this example:**

```bash
export PATH="$HOME/ovis/4.5.2/bin:$PATH"
command -v ldms_msg_publish
export ROCP_CONTROL_JOB='PASTE-THE-VALUE-FROM-TERMINAL-1'
export AGG_HOST=127.0.0.1 AGG_PORT=12411 LDMS_AUTH=none

# Shell convenience only; publication uses the stock LDMS executable.
control() {
  printf '%s\n' "$*" | ldms_msg_publish -x sock \
    -h "$AGG_HOST" -p "$AGG_PORT" -a "$LDMS_AUTH" -P 0600 \
    -m "rocprof.control.v2.${ROCP_CONTROL_JOB}.command" -t string
}

control v2 0 status
control v2 1 pause drain
control v2 2 resume drain device_trace 0 100
control v2 3 select drain device_trace 1 200
control v2 4 select discard trace 0 100
control v2 5 resume drain device_trace 0 100
```

Wait for the result of each change before sending the next. Each mutation uses
an increasing job-wide number (1, 2, 3...). This is independent of local state
revisions. Retrying the latest identical command returns its cached result
without stopping/starting again. Older numbers and conflicting reuse are
rejected. Rejections/failures also consume the number: use a new number after
resolving readiness/configuration issues. `status` does not consume a number.
Use one command issuer per job. There is no distributed controller election.

**Terminal 3, fat1:** inspect application results while the workload continues:

```bash
tail -f application.log
# Or inspect the completed log:
grep -E 'CONTROL_READY|CONTROL v2|verification' application.log
```

Replies also publish to `rocprof.control.v2.<job>.reply`. Each includes command
number, job, producer hostname, PID, local revision, active collectors, selected
group/interval, dropped count and outcome. An existing LDMS consumer can
subscribe to that exact reply tag. `CONTROL_READY` means the subscription is
established; `status` can still report `waiting_hsa` until device startup finishes.

For a fanout test use one application per GPU allocation on two nodes, sharing
the job tag and aggregator. Verify an APPLIED reply with the same command number
from **both** host/PID pairs and continuing application progress during pause.
Verify device records move to group 1 and a new collection epoch after select.
Do not launch competing device-counter profilers on the same GPU to test fanout.

## Correctness and limits

* LDMS publication success is not proof of application success. Count replies
  against the expected processes; a missing reply is an unknown outcome. Native
  messaging has no retained job state: late subscribers miss previous commands.
  Wait for all expected processes to subscribe; issue status before mutations.
* This is per-process ordered control, not an atomic all-node transition or a
  GPU-wide barrier. Some processes may reject a plan that others accept.
* The latest command/result alone is cached. Status exposes `last_sequence` for
  reconciliation. There is no automatic reconnect; disconnected processes need
  restart/reconciliation. Queue overflow is bounded, not silently buffered forever.
* The mode specifies the complete desired set. Use `device_trace` to keep
  tracing active during counter changes. Selecting `device` turns tracing off.
  Only collectors being stopped or restarted receive drain/discard. A device
  profile switch leaves an active trace window open for normal publication.
  A pause stops every active collector.
* An interval-only update wakes the sampling thread without changing the device
  epoch (`detail=interval_updated`). Identical settings return `APPLIED` with
  `detail=unchanged` and advance only the command sequence. Starting collectors
  without stopping any returns `detail=started`.
* Drain stops and flushes, then publishes pending records to the transport; it
  does not prove durable storage or upstream completeness. Discard suppresses
  pending records while stopping/flushing; it is not an instantaneous GPU cancel.
* Collector services must be enabled at startup. Device counter profiles can now
  be added during execution with the `counters` command. Supported modes:
  `device`, `trace`, `device_trace`, `pc`, `pc_trace`. Dispatch/replay live control
  remains unsupported. A failed SDK transition blocks further mutations until
  restart rather than reporting an unverified state as safe to resume.
* There is no application-side publisher-UID or admin/app-user check. LDMS
  authentication and message permissions still apply. A matching message that
  LDMS delivers is eligible for execution after protocol/state validation.
  `auth=none` does not authenticate publishers. The control rail uses the
  `[ldms] auth/xprt` settings. Replies are still published with permission 0600;
  removing the UID check does not automatically grant a different account access
  to replies or change LDMS routing permissions.
References: [native publisher](https://ovis-hpc.readthedocs.io/projects/ldms/en/latest/rst_man/src/ldmsd/test/ldms_msg_publish.html),
[LDMS messaging](https://ovis-hpc.readthedocs.io/projects/ldms/en/latest/rst_man/man/ldms_msg.html).
The earlier successful individual-control fat1 experiment is preserved in
[experiments/README.md](../experiments/README.md); it is not validation of this
new job-wide interface.


## Runtime counter requests (added after the December 14 baseline test)

With device counting enabled initially, counter names no longer have to be listed
in `counter_groups` before launch. Send a new counter set directly:

```bash
control v2 6 counters drain device_trace SQ_INSTS_VALU 200
# Multiple counters, if the GPU/SDK can collect the combination:
control v2 7 counters drain device_trace SQ_WAVES,SQ_INSTS_VALU 100
```

Grammar: `v2 SEQUENCE counters drain|discard device|device_trace NAME[,NAME...] INTERVAL_MS`.
No spaces within the counter list. Existing status/pause/resume/select commands
are unchanged. A counters request selects and starts the requested collection;
it is not a prepare-only operation.

The worker resolves names against each selected agent's startup-discovered
counter catalog. It creates profiles for all agents before stopping collection.
If a name is unavailable or SDK creation fails, newly created uncommitted handles
are released, the request is REJECTED, and existing collection continues. A
different profile restarts only device counting if the other modes stay the same.
An SDK failure during that transition still enters the existing error state.

Identical counter sets reuse an existing profile group (name order does not
matter). New groups append stable process-local indices; the tool retains at
most 64 total groups including startup groups. There is no profile eviction or
context recreation during a live transition. Resources are released at final
shutdown. Previously created profiles remain selectable by their group number.

Replies now include `counter_names=...`, `group=...` and `groups=...`. In paused
or trace-only mode these describe the retained device selection, not active
counting. Group IDs are local to each application process; use names for job-wide
requests and inspect each result when processes have different profile histories.

This does not dynamically enable an SDK service omitted at startup, alter GPU
selection, change PC-sampling configuration, or implement dispatch/replay control.
`rocprofiler_configure()` is not called again. Only device counter profiles are
created during execution; contexts and services are reused.

### Manual fat1 extension check

For this shorter alternative, follow steps 1–5 of [the manual guide](FAT1_MANUAL_TEST.md)
with a fresh control ID. The supplied configuration starts with only `SQ_WAVES`.
Use the following sequence in place of the ten tests, then skip the start counts
in step 7 and continue at step 8. Inspect application.log after every command.

```bash
control v2 0 status
# Expect groups=1, counter_names=SQ_WAVES.
control v2 1 pause drain
control v2 2 counters drain device_trace SQ_INSTS_VALU 200
# Expect APPLIED, group=1, groups=2, counter_names=SQ_INSTS_VALU.
# Let it collect about 20 seconds.
control v2 3 counters drain device_trace SQ_WAVES 100
# Expect group=0, groups=2 (profile reused).
control v2 4 counters drain device_trace NOT_A_REAL_COUNTER 100
# Expect REJECTED, unchanged group/epoch and continued application progress.
control v2 5 counters discard device_trace SQ_INSTS_VALU 200
# Expect group=1, groups=2 (profile reused).
```

An identical retry of command 5 should return its cached reply without creating
another epoch. Inspect records and stored replies after completion as in the
manual guide, expecting replies 0–5 and rejection of command 4. The fat1 runtime test started with SQ_WAVES alone, then
produced SQ_INSTS_VALU records after command 2. The application verified
successfully and reported successful publication and transport receipts.

