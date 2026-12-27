# Historical control-plane proposal (superseded)

The implemented interface now uses native job-tag LDMS fanout. See
[control/README.md](../control/README.md) for current commands and limits.
The registry, token and custom-controller ideas below are historical proposals.

Implementation update: a first subset now exists; see
[`control/README.md`](../control/README.md) for the supported operations and test
commands. The broader design below remains a roadmap, particularly registration,
leases, reconnect, distributed arbitration, and cross-method switching.

Reviewed 2026-12-07. Original status: implementation design grounded in the current
repository and upstream API documentation; not an implemented or GPU-validated
control service. The installed fat1 SDK version still needs to be recorded.

## Decision

Use LDMS messaging to carry commands from a controller through the aggregator
to the ROCprofiler tool loaded in each application. The SDK contexts belong to
that process. The blob writer cannot operate them directly. Keep this
infrastructure independent of MCP. A CLI is the first
client; an MCP adapter can later invoke the same controller API.

For the first implementation, applications open a dedicated control rail to
the aggregator's existing LDMS host/port. Keep the existing measurement rail.
No inbound application listener or per-process port is needed. A second rail
isolates control connection lifecycle and avoids changing the measurement
publisher's receipt accounting. It does not guarantee bandwidth isolation
inside the aggregator.

```text
CLI / future MCP adapter
        | local authenticated controller API
        v
Controller: registrations, target expansion, requests, results
        | LDMS command publications / state subscriptions
        v
Aggregator ldmsd, messaging enabled, existing LDMS port
        | remote subscriptions on application-initiated control rails
        +--------------------+--------------------+
        v                    v                    v
Application A           Application B         Application C
control callback        control callback      control callback
 -> bounded queue        -> bounded queue      -> bounded queue
 -> lifecycle worker     -> lifecycle worker   -> lifecycle worker
 -> SDK contexts         -> SDK contexts       -> SDK contexts
```

Measurement publication remains application -> LDMS -> existing storage.
If applications currently connect to a node-local ldmsd rather than directly
to the aggregator, explicitly configure a separate aggregator control endpoint
or implement reverse forwarding at each hop. Existing producer/updater or
upstream data subscriptions do not automatically create that reverse route.

## What the repository actually does

| Location | Finding and required change |
| --- | --- |
| `src/tool.cpp`, `initialize`, `start`, `runtime_initialized` | Configures only enabled collectors. Device startup is deferred until HSA initialization. Introduce separate prepared plans and active state; preserve runtime readiness gating. |
| `src/tool.cpp`, `timer_loop`, `publish_windows` | Publication runs on another thread and tests static enabled flags. Serialize flush/rotation with transitions; publish pending data from inactive collectors too. |
| `src/publisher.cpp` | Publishes on an LDMS rail; no command subscription. Preserve this data path and add a separate control client. |
| `src/device.cpp:124`, `set_profile` | Passes `agent->profile` to the SDK's context-start callback. Use a selected, prevalidated profile from a per-agent plan bank. Capture callback failure in the transition result rather than only logging it. |
| `src/device.cpp:258`, `start` | Starts contexts, then the sampling thread. On partial startup failure it calls destructive shutdown. Replace with rollback that preserves prepared resources. |
| `src/device.cpp:276`, `sampling_loop` | Caches the interval when the thread starts. Stop/join and restart the thread to change interval safely in version 1. |
| `src/device.cpp:319`, `shutdown` | Stops sampling and destroys buffers and counter profiles. Split reusable stop/drain from final destruction. |
| `src/pc.cpp:567`, `stop` | Already retains context and buffers. Make stop/flush return checked status; it currently clears running state even after a stop error. |
| `src/trace.cpp:271`, `shutdown` | Stops context and destroys its buffer. Add reusable stop/drain. |
| `src/dispatch.cpp`, `dispatch`, `records`, `shutdown` | Tracks pending callbacks, retains symbol names, and destroys profiles at shutdown. Add admission gating and checked draining. Retain the symbol context while counting is paused so later kernels can still be named. |
| `src/config.cpp` | Rejects simultaneous PC/device/dispatch enablement. Preserve exclusivity of active modes; introduce a distinct catalog of prepared plans, subject to actual SDK compatibility. |

An allocated context is not sufficient after our current `shutdown()`: its
buffer/profile/callback state may have been destroyed. Pause means stop and
retain those dependencies. Final shutdown remains destructive. The application
continues computing while collection is paused; it is not SIGSTOP.

## Exact LDMS routing

Use the deployed `ldms_msg` C API, already represented by
`ldms/reference/ldms_msg.c`. The local reference proves the distinction between
message delivery and subscription acknowledgement:

1. Application registers `ldms_msg_subscribe(command_tag, 0, receive_cb, ...)`.
2. Application connects a rail to the aggregator and calls
   `ldms_msg_remote_subscribe(rail, command_tag, 0, status_cb, ..., rate)`.
3. Wait for successful `LDMS_MSG_EVENT_SUBSCRIBE_STATUS` before announcing
   control readiness. `status_cb` is not the command receive callback.
4. Controller publishes the command to the aggregator with
   `ldms_msg_publish(controller_rail, command_tag, ...)`.
5. LDMS forwards the subscribed message back down the application's rail;
   the local `receive_cb` validates and enqueues it. It never runs SDK stop,
   flush, waits, or lifecycle destruction on the LDMS I/O thread.
6. Application publishes registration, heartbeat, and request results to the
   aggregator. Controller uses local and remote subscriptions for those tags.
7. On reconnect, recreate remote subscriptions and announce the current state
   and a fresh connection generation. Never assume disconnected commands were
   durably queued by LDMS.

The reference implementation's `__remote_client_cb` forwards events to the
subscriber transport; `__process_msg_subunsub_reply` invokes the status callback.
Both endpoints must have messaging enabled and use rail transports. The
existing trial's `msg_enable` remains necessary at ldmsd.

Use exact process tags, for example:

```text
rocprof.control.v1.<session_uuid>.<process_uuid>.command
rocprof.control.v1.<session_uuid>.<process_uuid>.state
rocprof.control.v1.<session_uuid>.registration
```

Controller expands a job/node selector to a fixed list of registered process
UUIDs and publishes individually. New ranks are excluded unless explicitly
requested. PID, job ID and hostname are metadata, not unique identities.
Registration includes process start identity, UID, optional scheduler job/rank,
SDK build version, GPU identity provenance, prepared plans and actual state.

## Command and result contract

Use desired-state commands, not toggle commands. Proposed payload:

```json
{
  "version": 1,
  "request_id": "uuid",
  "session_id": "uuid",
  "process_id": "uuid",
  "connection_generation": 3,
  "expected_state_revision": 8,
  "operation": "set_collection",
  "desired": {"state": "running", "plan_id": "device-detail"},
  "lease_ms": 10000
}
```

Plans are immutable validated configurations with a content hash. They specify
counter method/group, targeted agents, sample interval and tracing selection.
Do not accept arbitrary shell commands, paths or unvalidated config replacement.
Pause is desired state `paused`; resume names the retained plan explicitly.

Transport receipt is not successful application. Return `accepted` followed by
`applied`, `rejected`, or `failed`, with request ID, previous and resulting
revision, actual plan, per-agent outcomes, SDK errors, boundary/drain quality,
and transition timing. A controller timeout means outcome unknown, not failed.
Reconcile by querying state before issuing a conflicting command.

Duplicate request IDs with the same payload return the cached result without
reapplying; conflicting payloads are rejected. Bound the result cache and queue.
Revision and connection-generation checks reject stale requests after cache
eviction or reconnect. Serialize changes per process and permit one controller
lease holder. Temporary diagnostics expire against a local monotonic deadline
and return to the configured baseline; if restoration fails, report the actual
paused/error state. Controller disappearance must not leave a diagnostic mode
running indefinitely. Pause persistence versus leased pause must be explicit.

Use deployment-supported authenticated LDMS connections plus application-level
command authorization. Message read permissions and a JSON username are not
proof of command authority. Verify credential propagation in the deployed
forwarding path; if end-to-end controller identity cannot be established there,
use signed, scoped commands verified in the tool. Protect registrations/results
against spoofing as well. Loopback/no-auth remains a single-user test setting.

## Lifecycle worker and transition algorithm

The lifecycle worker owns the active plan, revision, and context transitions.
Network callbacks enqueue requests. HSA readiness callbacks signal readiness;
they must not race a second direct device start against the worker. Serialize
publication/flush operations with transitions using a dedicated gate, without
holding that gate in callbacks which a flush waits on. Finalization closes
admission and wins over pending transitions.

```text
RUNNING(A) -> QUIESCING(A) -> PAUSED -> STARTING(B) -> RUNNING(B)
                                      |
                                      +-> restore A, or ERROR_PAUSED
```

1. Authorize, validate revision/plan/support and acquire required profiling
   resource ownership before disturbing A. Reject unsupported transitions early.
2. Stop the device sampling thread and join it. Gate new dispatch selections.
   Stop active measurement contexts, checking every SDK status. Do not pretend
   a failed stop succeeded or start a conflicting service after it.
3. Flush buffered services, wait for tracked dispatch completions with a bounded
   deadline, and publish remaining A records. Retain resources referenced by
   outstanding callbacks. A timeout is an incomplete boundary, not permission
   to destroy callback state. If safe switching is unproven, stay paused/error.
4. Select B's prepared profiles and restart required contexts; start the device
   sampling thread only after context startup succeeds and HSA is ready.
5. Record actual per-agent results. On partial failure, stop contexts started by
   this transition and attempt restoration of A. Report rollback failure too.
6. Advance the revision and acknowledge the resulting state. Record both the
   collection gap and any uncertain tail; do not claim a GPU-wide atomic cut.

No network command guarantees synchronized switching across nodes or a clean
application phase boundary. Strict phase boundaries require an application or
Kokkos/ROCTx safe-point hook and a separate coordination protocol. Do not insert
an implicit hipDeviceSynchronize into ordinary control requests.

## Supported operation roadmap

| Operation | Implementation decision |
| --- | --- |
| Pause/resume existing device or trace collection | First target. Split stop/drain from resource destruction; exercise repeated cycles. |
| Change device sample interval | Restart only the sampling schedule under the transition worker; keep profile identity explicit. |
| Change device counter group | Precreate per-agent profiles. Stop, select profile, restart; the SDK callback chooses it at context start. Validate restart behavior on the installed build. |
| Enable a previously prepared trace plan | Start/stop prepared trace contexts. Validate combinations; filtering already-collected records does not reduce instrumentation overhead. |
| Device counting <-> single-pass dispatch | Prepare compatible services during initialization, stop the old service, then start the other. Advertise only after a transition-matrix test proves coexistence while inactive. |
| PC pause/resume | Reuse stop/start with checked drain and hardware support verification. |
| PC method/interval change or PC <-> counters | Treat as capability-gated research until configuration-time restrictions and hardware resource conflicts are tested. Do not assume arbitrary new service configuration after startup. |
| Kernel replay | Exclude from initial live switching; this repo requires experimental SDK support and special pending-pass/symbol handling. |

AMD documents device profile selection at context start and resource restrictions
for active device contexts. That is the strongest concrete hook for counter-group
switching. Newer SDK on-demand tool initialization is a separate feature; it does
not prove that every configured service can be mutated in place on fat1.

If multiple instrumented processes share a GPU, a per-process state machine is
not enough to arbitrate device-wide profiling resources. Register verified GPU
identities and use node-level ownership/leases for conflicting modes; reject
busy resources rather than silently profiling a different device. SDK errors
remain authoritative. Unknown external profilers cannot be ruled out by our
registry. Initial validation should use one process per assigned GPU.

## Measurement provenance during switching

Add session/process UUID, plan hash, config epoch and collection segment ID to
the JSON measurement contract.
Preserve counter-instance IDs, method, clock domains and original timestamps.
Never derive counter deltas across a stop/restart without verified semantics.

Stamp identity at acquisition, not when publication happens. Device reads can
carry a token in SDK user_data resolving to immutable sample time/epoch metadata
(today user_data stores the epoch timestamp directly). Dispatch selection can
retain epoch in its existing pending-token table. For trace/PC buffers, use
immutable service/activation provenance and verified draining; if a late record
cannot be assigned unambiguously, mark its transition attribution unknown.
Changing a global epoch at publication would mislabel late callbacks.

Emit transition events through the normal data path and state acknowledgements
through control. Separate `context_stopped`, `callbacks_drained`, and
`data_delivery_confirmed`: they are different guarantees. Heartbeats continue
while profiling is paused so silence is not confused with process death.

## Build order and acceptance tests

1. Capture fat1 SDK/library versions and compile a context restart/profile-switch
   probe against its actual headers. Verify device and trace pause/resume before
   building the distributed controller.
2. Add `control_protocol`, `control_client`, and `collection_manager` C++ modules;
   extend the four collectors with status-returning lifecycle methods and plan
   state. Keep resource destruction exclusively in finalization.
3. Build an LDMS-only `rocprofctl` client/controller (C++ initially, to avoid the
   missing Python LDMS bindings encountered on fat1). Start with register,
   status, pause, resume and select-prepared-plan. No MCP dependency.
4. Test one real aggregator with two synthetic application subscribers: exact
   targeting, failed subscription, duplicate requests, stale generations,
   queue overflow, disconnect/reconnect, expired leases and partial fanout.
5. On fat1, run real HIP work for 30 minutes, repeatedly pause/resume and switch
   between two validated device profiles. Verify application progress continues,
   stable resource usage, correct counter identity after every transition,
   explicit collection gaps, no cross-epoch deltas, and clean final shutdown.
6. Inject start/stop/drain errors and a controller disconnect. Verify rollback,
   fail-safe lease expiry and preservation of late callback state. Then expand
   the measured SDK/GPU transition matrix to dispatch and PC sampling.

Proposed CLI interface (not executable yet):

```text
rocprofctl --endpoint agg:411 list --job JOB
rocprofctl --endpoint agg:411 pause --job JOB --wait
rocprofctl --endpoint agg:411 resume --job JOB --plan baseline --wait
rocprofctl --endpoint agg:411 select --job JOB --plan device-detail --lease 10s --wait
```

Each response lists every targeted process and its actual outcome. Success on
some nodes is partial success, never an all-job acknowledgement.

## Sources

- [LDMS message API and threading contract](https://ovis-hpc.readthedocs.io/projects/ldms/en/latest/rst_man/man/ldms_msg.html). Check deployed headers against the repository reference snapshot; latest docs alone are not deployment provenance.
- [LDMS message channel abstraction](https://ovis-hpc.readthedocs.io/projects/ldms/en/latest/rst_man/man/ldms_msg_chan.html). Potential later connection-management replacement; first verify deployed availability/topology rather than introducing a newer API dependency.
- [AMD device counting API, ROCm 7.1.1](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.1.1/_doxygen/rocprofiler-sdk/html/group__device__counting__service.html).
- [AMD ROCm 10.1 release notes](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html). On-demand tool initialization is version-specific; do not equate it with unrestricted live context mutation.

This review changed documentation only. Distributed routing, restart behavior,
GPU resource arbitration and switch fidelity still need the tests above.

