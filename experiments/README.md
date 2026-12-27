# Retired MCP experiment: findings and handoff

The MCP implementation was removed at the user's request on 2026-12-07. The following is a historical review; references to prototype files describe the removed implementation, not files available in this checkout. No remote processes were stopped by this cleanup.

# ROCprofiler–LDMS–MCP architecture review and handoff

Review date: 2026-12-07. Status: functional prototype demonstrated; production
readiness not established. This records a design recommendation, not approval of
a production deployment or a claim that the proposed components exist already.

## Start here next session

1. Review this document and agree on capacity, latency, overhead, and retention
   requirements before choosing a database or adding more services.
2. Establish the actual deployed versions and process state on fat1. Do not assume
   a previous run, SSH tunnel, or server is still active. Run IDs below are historical.
3. Design the deterministic aggregation and coverage contracts, then implement one
   vertical slice and compare it against independently calculated raw-data results.
4. Validate a sustained run and controlled failures before adding agent-driven
   configuration changes or application launch tools.

The user ended work for the day after requesting this handoff. Saving this review
does not stop any remote processes. No remote shutdown was performed or verified.

## What has actually worked

The demonstrated path is:

```text
HIP application + ROCprofiler -> LDMS -> blob_msg_writer -> tmpfs
                                                       -> MCP -> Codex agent
```

User-provided output for `fat1-20261207T061903Z-184379` showed counters and traces
advancing across file rotations. The agent retrieved and hash-verified evidence
from later segments after the cumulative-offset reader correction was deployed.
An agent analysis reported 48,023 records from 493 messages across 56 record pages:
48,019 kernel completions and four copy records. The reported typical kernel
duration was approximately 166 microseconds, with roughly 10.09 ms inter-kernel
gaps, consistent with the test's deliberately synchronized and paced workload.

Those statistics are reported trial results, not independently recomputed by this
review. Exact deployed SDK provenance was not established. This is not a GPU
saturation benchmark, proof of upstream completeness, or a collection-overhead
measurement. A complete, clean end-to-end 30-minute run was not confirmed in the
conversation before this handoff.

The existing implementation has direct bounded blob reads, pagination, metadata,
raw evidence hashes, page-level descriptive statistics, and completion-based
expiry. It has no incremental summary database, continuous aggregation worker,
or authoritative run supervisor. AMD-SMI/RDC telemetry was not part of this trial.

## Failures observed and lessons

| Failure | Finding / correction | Remaining validation |
|---|---|---|
| OpenSSL dependencies missing | Earlier working compatibility libraries were under `$HOME/ovis/mcp-openssl11/lib`; runner now recognizes that location | Verify the installation on each target; do not assume paths elsewhere |
| Publication rejected | Publisher needed an LDMS rail and receiver needed `msg_enable` | Test receiver loss and transport recovery, not just successful publication |
| No timely SDK records | Live runner enables device and trace `flush_on_window` | Measure overhead and callback/flush behavior under load |
| Only first seven messages readable | Reference writer retains cumulative offsets across rollover; reader originally assumed file-relative offsets | Keep both format modes explicit and test against installed writer versions |
| Newest segment header warnings | Previously failing segments later decoded; consistent with buffered header/index visibility | Local reader now distinguishes short headers from invalid complete headers; deployment of that last diagnostic change was not confirmed |
| Stale run marked running | `running` only meant absence of a completion marker | Add independently observed liveness, freshness, and terminal outcomes |
| Writer exited before application finalized | Writer log showed SIGINT; application was orphaned and appeared stuck in shutdown | Runner now isolates child sessions and bounds shutdown waits; revised Linux interruption behavior was not confirmed remotely |
| Agent had no tools | PATH differences and unavailable tunnel/server | Local launcher discovers Codex, probes actual tools, requires connection and cumulative offset mode for real trials |
| Expensive routine analysis | Agent paged raw records to calculate window statistics | Move deterministic calculations out of the model |

Do not conflate transport acceptance, peer acknowledgment, writer commit, parsing,
aggregation, and complete source delivery. Hash verification checks returned
bytes against a reference; it does not prove that all source events were captured.

## Recommended architecture

```mermaid
flowchart LR
    A[ROCprofiler and application context] --> L[LDMS]
    S[AMD-SMI or RDC telemetry] --> L
    L --> R[Bounded raw evidence in tmpfs]
    R --> W[Incremental analysis worker]
    W --> D[Compact summaries and checkpoints]
    D --> M[Read-only MCP service]
    R --> M
    M --> G[Agent]
```

A supervisor, separate from this query path, owns startup/shutdown, identities,
health and retention. An interactive shell, agent connection, or MCP restart must
not determine whether the application and receiver survive.

The worker processes new messages incrementally and creates compact, versioned
summaries. MCP reads summaries for routine questions and reads original records
for evidence or bounded specialized queries. Preserve unknown schemas as raw
data; only recognized, versioned schemas receive derived interpretations.

Do not replace LDMS or introduce another raw-data copy merely to expose MCP tools.
The current bounded decoder still allocates temporary Python objects: it is not
zero-copy processing. The analysis worker also has a parsing cost to benchmark.

## Required contracts before implementation

### Capacity, retention and overload

Specify records/second, bytes/second, active jobs, agents/queues/kernel groups,
query concurrency, acceptable lag, memory limits and collection overhead.

Raw storage scales approximately as rate × average record size × retention.
For illustration, 1,000,000 records/s × 200 bytes × 1,800 seconds = 360 GB, before
indexes and other overhead. This is an example, not a measured trial rate.
The free space reported by tmpfs is not a reserved memory budget for this service.

Choose explicitly between capacity-limited full-run retention, a bounded raw-data
history plus longer-lived summaries, or reduced collection. Summaries alone do
not bound raw growth. Cap grouping cardinality, sketch storage and outlier lists.
Define what happens when collection or analysis falls behind: bounded buffering,
explicit loss, or workload-affecting backpressure. Never silently discard data or
describe all deployment modes as low overhead.

### Time, correctness and coverage

- Retain SDK event time, publisher window time and ingestion time separately.
  Units do not establish alignment between clocks or hosts.
- Distinguish provisional and finalized windows; define late-event updates and
  how intervals crossing boundaries are handled.
- Keep counts of received, parsed, rejected, aggregated and known-dropped data.
  Expose the input frontier actually included in each result.
- Commit summary updates and the input checkpoint atomically so worker restart
  does not double count committed input. This is local replay correctness, not
  a claim of end-to-end exactly-once delivery.
- Separate pagination exhaustion, live-tail readiness, historical parse errors,
  expired evidence and unknown upstream loss. An unrelated newer segment must
  not misleadingly invalidate historical-window coverage.
- Preserve immutable snapshot identifiers or explicit input boundaries for
  repeatable queries. The current cursor is not a global point-in-time snapshot.

### Identity and interpretation

Record run UUID, capture user, supplied workload owner, executable/build identity,
process start time, host/boot identity, scheduler job/step/allocation, configuration
epoch, and exact collector/library versions. Supplied labels are not authenticated
ownership; a PID can be reused.

Establish GPU mappings using observed topology and identifiers rather than
equating HIP, profiler and SMI ordinals. Include partition/die information where
applicable. Counter definitions must state units, scope, gauge/cumulative behavior,
reset semantics and source/version. Unknown definitions block derived rates or
utilization claims, not access to raw observations.

### Lifecycle and isolation

Use explicit states such as starting, collecting, draining, complete, failed and
abandoned, with independent freshness/liveness observations. Receiver shutdown
must follow application publication/drain. A forced stop must not masquerade as
successful collection. Retention must respect active readers and late writes.

The prototype uses private per-user storage and a loopback MCP endpoint reached
through SSH. It is not a multi-tenant authorization boundary. A shared service
needs job/user authorization before it can expose other users' measurements.

## Query and storage decisions

Candidate tools are `get_performance_windows`, `compare_intervals`,
`get_kernel_outliers`, `get_collection_health`, and `get_evidence`.

Keep agents/queues/counter instances and collection modes separate. Record exact
counts/min/max and explicit approximation parameters for percentile sketches.
Do not average p95 values across windows: merge compatible sketches instead.
Do not sum overlapping kernel durations and call the result elapsed utilization.
Keep a bounded set of outlier references and report when underlying evidence expires.

SQLite on tmpfs is a candidate for summaries and transactional checkpoints, not a
selected production solution. Benchmark ingestion, grouping, query concurrency,
restart behavior and memory first. Keep raw blobs out of that database. A process
restart may recover from retained tmpfs; machine reboot does not provide the same
recovery guarantee. Native aggregation closer to the writer is an alternative if
parsing and copying dominate. Adding a distributed database is not yet justified.

The current store serializes query/cleanup access in one server, and historical
queries scan segment indexes/messages repeatedly. Neither behavior establishes
multi-job scalability. Index time ranges and separate routine summary queries
from expensive evidence scans before increasing query concurrency.

## Relevant research and documentation

| Source | Applicable lesson |
|---|---|
| [LDMS, SC14](https://www.sandia.gov/app/uploads/sites/218/2022/08/SC14_Final.pdf) | Hierarchical, continuous HPC monitoring; preserve the existing collection infrastructure |
| [DCDB/Wintermute](https://arxiv.org/html/1910.06156) | Continuous and on-demand analytics operators at different collection levels; closest architectural analogue |
| [Caliper architecture](https://software.llnl.gov/Caliper/workflow.html) and [aggregation services](https://software.llnl.gov/Caliper/services.html) | Separate measurement, aggregation and reporting; explicitly choose aggregation keys |
| [The Dataflow Model](https://research.google.com/pubs/archive/43864.pdf) | Event/processing time, windowing, triggers and later refinements |
| [DDSketch, VLDB 2019](https://www.vldb.org/pvldb/vol12/p2195-masson.pdf) | Mergeable relative-error quantiles; evaluate memory caps and guarantees for the chosen implementation |
| [ADIOS2 SST](https://adios2.readthedocs.io/en/master/engines/engines.html) | Explicit bounded queues and blocking/discard policies; borrow the contract without assuming a transport replacement |
| [AMD-SMI overview](https://rocm.blogs.amd.com/software-tools-optimization/amd-smi-overview/README.html) | Device identifiers and process/system context; verify installed feature support |

These are architectural precedents, not evidence that the prototype matches their
scale or overhead. No novelty or comprehensive literature-review claim is made.

## Caraway: known versus unresolved

The [public Sandia testbed listing](https://www.sandia.gov/asc/advanced-simulation-and-computing/computational-systems/haaps/)
describes Caraway with four nodes, EPYC 7401 CPUs, MI25 GPUs and FDR InfiniBand.
That does not match the user's fat1 gfx90a output and earlier MI250 scheduler
label. Treat the public listing as historical context, not current inventory.

Observed in supplied logs: fat1 runs the workload and local blob writer; home
files uploaded through Caraway are accessible there; the user's login flow is
Windows -> interactive Caraway authentication -> fat1. The working query path
uses two SSH forwarding steps: Windows:8000 -> Caraway:18000 -> fat1:8000.

Unresolved: `/opt/CARAWAY_INTRO` contents, current allocation policy and scheduler
state, approved service placement, actual GPU topology, installed SDK/driver/LDMS
versions, network capacity, CPU/memory budget and tmpfs/swap policy. Do not reuse
old reservation names or infer current cluster health from historical logs.

## Next-session plan and acceptance gates

1. **Requirements and deployment inventory.** Agree on target rates, job count,
   query latency, overhead budget, raw retention and summary retention. Read the
   cluster introduction through the user's authorized session; capture relevant
   environment/version facts without secrets. Verify deployed code against local
   code and identify any remaining old processes before starting another run.
2. **Versioned data/coverage contract.** Specify identities, timestamp semantics,
   schema/version metadata, segment commit/rollover conventions, watermarks or
   completion boundaries, and explicit outcomes for loss and interrupted runs.
3. **One deterministic aggregation slice.** Implement per-agent/queue kernel
   duration summaries and bounded outliers with a checkpoint. Validate exact
   statistics and declared approximation error against an independent offline
   calculation; retain full evidence references.
4. **Capacity experiment.** Measure baseline workload, collection-only, collection
   plus aggregation, and concurrent queries. Record CPU, RSS/tmpfs use, bytes/s,
   backlog/lag, query p50/p95 and application runtime. Test at the agreed target
   and a defined overload level; report behavior rather than extrapolating from
   this paced vector-add test.
5. **Failure and recovery tests.** Exercise partial headers/payloads, rotation,
   source resets, late records, receiver disconnect, worker/MCP restart, terminal
   interruption, capacity exhaustion, reader/cleanup races and clean completion.
   Require bounded memory/backlog behavior, no silent committed-input double
   counting, and explicit uncertainty whenever coverage cannot be established.
6. **Real sustained validation.** Complete a supervised 30-minute run with advancing
   measurements through multiple rotations and a verified shutdown/retention
   transition. Confirm the agent can answer routine questions with summaries and
   selected evidence rather than enumerating all raw records.

Do not add autonomous configuration/launch controls until these read-path and
lifecycle gates pass. Numerical SLOs are still to be agreed; no arbitrary latency
or overhead target has been signed off.

## Files to revisit

- `run_store.py`: identity, lifecycle, locks, retention and cleanup ownership.
- `blob_query.py`: offset modes, short/live headers, coverage and scan/index cost.
- `analytics.py`: currently page-level statistics, not incremental run summaries.
- `server.py`: read-only API and current janitor ownership.
- `fat1_trial.sh`: deployment assumptions, process isolation and bounded cleanup.
- `chat_live.ps1` / `probe.py`: Codex discovery, tunnel readiness and format-mode checks.
- `../src/publisher.cpp`: rail transport and unverified disconnected-shutdown behavior.

Local checks available: `check.py`, `check_edges.py`, `check_rollover.py`,
`check_integration.py`, and `check_live.py`. HTTP integration uses a mock model;
synthetic tests do not substitute for the installed LDMS/GPU validation. Windows
may skip symlink tests when permissions prevent their creation.


## Native LDMS control experiment (2026-12-07)

The subsequent native control test on fat1, run
`fat1-20261207T161646Z-186854`, completed ten minutes of real HIP work.
User-supplied logs showed all eight transitions APPLIED: pause/resume, device
counter group/interval changes, device-only and trace-only operation, and both
drain and discard policies. It produced 31,896 SQ_WAVES records, 5,992
SQ_INSTS_VALU records, 43,737 traces and six correctly associated device epochs.
Application progress advanced through both pauses and final verification passed.
The discard transitions reported 28, 64 and 89 intentionally dropped records.
These results do not establish upstream completeness or profiling overhead.

After this experiment, the test harnesses/mock headers, automated runner,
verifier and trial-only shell wrapper were removed at the user's request.
The runtime implementation and walkthrough remain in control/README.md.
Local regression checks passed after a readability refactor and before removal;
that refactor has not been revalidated on fat1. Earlier test-script instructions
in this historical document describe retired scaffolding.

## 2026-12-09: native job-wide control simplification

Replaced the custom rocprofctl client and per-process secret/revision protocol
with stock ldms_msg_publish and a shared job command tag. Each application
subscribes directly to the aggregator. One increasing job command number guards
retries and stale/conflicting requests; replies identify host/PID and local state.
No application hashes, registry or controller daemon. See control/README.md.

Local verification compiled the actual tool.cpp reply/transition/handler methods
with mock collectors using C++17, -Wall -Wextra -Werror. Passed parsing bounds,
two receivers with different local revisions, pause/resume/profile select,
discard, duplicate retry, stale/conflicting commands, unsupported-plan rejection
and failure lockout. Temporary checks were removed from the repository.
This does not establish LDMS network fanout, deployed credential forwarding or
GPU behavior; rebuild and run the documented fat1 and two-node tests next.

## Runtime device profiles and UID-check removal

Added `v2 SEQ counters POLICY device|device_trace NAMES INTERVAL_MS`. The worker
validates and creates per-agent profiles before stopping current collection,
reuses identical sets, and rolls back newly created handles if any agent fails.
Committed groups have stable indices and a 64-group lifetime cap; old groups are
retained for reuse and released by shutdown. Replies include selected names.
Existing device contexts/services are reused. Removed the receiver's same-UID
restriction at explicit request; LDMS authentication and permissions remain.

Temporary local checks compiled the actual prepare_profile/profile_names and
worker transition/handler methods with SDK/collector mocks under C++17 with
-Wall -Wextra -Werror. Passed parser bounds, runtime add/reuse, all-agent name
validation, cleanup after second-agent SDK failure, no stop on rejected profile,
paused/running selection, profile cap, legacy numeric selection, duplicate/stale
requests and failed-transition lockout. Temporary checks were removed. These
checks do not substitute for a build/live runtime-profile test on fat1.
