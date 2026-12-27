# Explaining live control in tool.cpp

Presenter notes for the [manual fat1 demonstration](FAT1_MANUAL_TEST.md).
The numbered regions below describe the baseline version before the runtime-profile extension; use the
function names if later edits move them. Snippets are excerpts, with omissions
identified, rather than replacement implementations.

## Opening explanation

> The application loads our ROCprofiler library. That library subscribes to an
> LDMS command tag for this application run. The aggregator forwards commands to
> the subscribers, and each application's existing publication worker handles
> the SDK changes. We retain the contexts on pause and can select another counter
> profile prepared at startup or requested during execution. Each process publishes its result back through LDMS.

The current route is directly from aggregator to application. It does not use an
intermediate node sampler daemon, discovery service, or automatic launcher.

## Source navigation

Open `src/tool.cpp`. These are the regions to show, in presentation order:

| Region | Lines | What to explain |
| --- | --- | --- |
| `initialize()` | 50-115 | Read the control ID, construct the tag, prepare collectors. |
| `start()` | 117-158 | Subscribe through ControlBus; start the publication worker. |
| `timer_loop()` | 302-331 | Pick up queued commands and serialize them with publication. |
| `handle_control()` | 527-556 | Parse, reject stale commands, handle retries, return replies. |
| `transition()` | 410-525 | Stop, drain/discard, select prepared profile, restart. |
| `stop_collectors()` / `flush_collectors()` | 368-406 | Call only the selected collectors and accumulate failures. |
| `control_reply()` | 333-364 | Report host/PID, sequence, state and outcome. |
| `runtime_initialized()` | 240-260 | Coordinate initial device startup with the worker. |
| `shutdown()` / `stop_timer()` | 160-237 / 558-566 | Stop accepting transitions and join worker before cleanup. |
| `tool_init()` / `rocprofiler_configure()` | 609-643 / 655-662 | SDK entry points that create and start the tool. |

Source: [tool.cpp](../src/tool.cpp).

## 1. Selecting the application run: initialize()

Relevant statements, omitting validation and collector configuration:

```cpp
const char* id = std::getenv("ROCP_CONTROL_JOB");
// Inside the enabled-control branch:
control_id_ = id;
control_prefix_ = "rocprof.control.v2." + control_id_;
```

> This is an explicit routing label, not necessarily the scheduler's job ID.
> Every process we want controlled together inherits the same value. Separate
> applications use different values. If the variable is unset, live control is off.

The rest of initialize prepares enabled collectors and their supported counter
groups. The SDK contexts belong to this process. Live dispatch/replay control is
currently rejected; arbitrary new services/counters cannot be introduced here
by a later command.

## 2. Establishing delivery: start()

After selecting the endpoint from configuration or environment overrides:

```cpp
if (!control_bus_.open(endpoint, control_prefix_ + ".command")) {
  std::cerr << "control subscription failed\n";
  return false;
}
```

The worker is started with:

```cpp
timer_thread_ = std::thread{&RocprofilerTool::timer_loop, this};
```

> This opens a separate control connection to the aggregator, usually on the
> same port as measurements. It subscribes to our application's command tag.
> The existing publication worker will process incoming commands.

To show the actual LDMS calls, open [control_bus.cpp](../src/control_bus.cpp),
`ControlBus::open()` at line 44. It calls `ldms_msg_subscribe()` for the local
receiver, connects to the aggregator, then calls `ldms_msg_remote_subscribe()`
to request forwarding over that connection. `subscription_event()` reports
subscription status; `message_event()` receives the command payload.

The receive callback copies messages into a mutex-protected queue capped at 64.
It checks message bounds and does no SDK lifecycle work. The application-side
UID check has been removed; LDMS authentication and message permissions still apply.

## 3. Where tool.cpp picks up a command: timer_loop()

This is the key section to show:

```cpp
std::lock_guard<std::mutex> lifecycle_lock{runtime_mutex_};
if (!shutting_down_) {
  std::string message;
  if (control_bus_.receive(message, std::chrono::milliseconds(0))) {
    handle_control(message);
  }
  if (std::chrono::steady_clock::now() >= next_publication) {
    publish_windows();
    next_publication = std::chrono::steady_clock::now() + interval;
  }
}
```

> The LDMS thread only delivers and queues. This worker pops one command and
> executes it. It also publishes records, so periodic publication cannot run
> concurrently with one of our control transitions.

The enclosing loop checks approximately every 100 ms. The command-queue lock is
released before handle_control executes. runtime_mutex_ also coordinates with
initial HSA/device startup. This is not a guaranteed 100 ms response deadline;
SDK and publication work can take longer.

## 4. From text to a transition: handle_control()

The parser is defined in [control_protocol.hpp](../include/control_protocol.hpp).
For example:

```text
v2 3 select drain device_trace 1 200
```

means sequence 3, select device counting plus tracing, drain first, choose device
group 1, and sample every 200 ms. Status does not mutate state. The new-mutation
branch is:

```cpp
control_sequence_ = request.sequence;
reply = transition(request);
control_last_command_ = request.wire();
control_last_reply_ = reply;
```

> We keep the last command and result. Repeating that same command returns the
> cached result without another stop/start. Older commands and conflicting reuse
> of the same number are rejected. One issuer should control a run at a time.

A rejected or failed new mutation also consumes its sequence number. Local
revision is reported for diagnostics, not used as a broadcast prerequisite.

## 5. The actual change: transition()

The worker checks readiness, validates the target mode and prepares any new
counter profile before changing the running collectors. It compares the requested
state with the active flags under runtime_mutex_ once per command.

```cpp
const bool switch_profile = device_active_ && want_device &&
                            selected_group != control_group_;
const Collectors stopping{device_active_ && (!want_device || switch_profile),
                          pc_active_ && !want_pc, trace_active_ && !want_trace};
const Collectors starting{want_device && (!device_active_ || switch_profile),
                          want_pc && !pc_active_, want_trace && !trace_active_};
```

For a group change within `device_trace`, both sets contain only device
counting. Tracing continues to receive callbacks. The worker stops and flushes
the device context and either calls `publish_selected(stopping)` or discards
pending device records. The trace window stays on its regular publication
schedule. Periodic publication and final shutdown still cover all configured
streams. The worker serializes these operations, so a slow device transition
can delay publication even while tracing stays active.

Only newly enabled or restarting collectors start, in trace, PC, device order.
For device counting, `select_profile(selected_group, request.interval_ms)`
sets the profile handle before the SDK start callback runs. A pure interval
change updates the sampling thread under its own mutex and wakes its timed wait.
Identical settings skip the transition and leave the revision unchanged.

Pause targets every active collector. Resume and select specify the full desired
mode. On a start failure the worker attempts cleanup of the starting set only,
flags the control fault and rejects further changes until application restart.

## 6. Where the SDK calls actually happen

If asked to go below tool.cpp, open [device.cpp](../src/device.cpp):

| Function | Line | Action |
| --- | --- | --- |
| `stop_sampling_thread()` | 280 | Signal and join the thread that requests device samples. |
| `stop()` | 391 | Join sampling, then call rocprofiler_stop_context for active agents. |
| `flush()` | 400 | Call rocprofiler_flush_buffer for agent buffers. |
| `select_profile()` | 383 | Require stopped state; choose an already-created profile. |
| `start()` | 200 | Advance epoch, start contexts, then restart the sampling thread. |
| `set_profile()` | 125 | Supply the selected profile through the SDK's startup callback. |

The important assignments/calls are:

```cpp
// select_profile(), while sampling and contexts are stopped:
agent->profile = agent->profiles.at(group);

// start():
rocprofiler_start_context(agent->context);

// set_profile(), called by the SDK on context startup:
const auto status = set_config(context_id, agent->profile);
agent->profile_ok = status == ROCPROFILER_STATUS_SUCCESS;
```

These lines are from separate functions. The device code retains the same context
and switches the prepared profile. Tracing and PC similarly have separate stop,
flush and start functions. Their final shutdown methods handle cleanup.

## 7. Why callbacks can continue without racing our containers

> The lifecycle lock protects transitions, not every record callback. SDK data
> callbacks copy records into a Window protected by its own mutex. They do not
> acquire runtime_mutex_, so a flush can deliver records while the worker holds
> the lifecycle lock.

The protections are distinct:

* The worker joins the device sampling thread before changing the selected
  group. Interval-only updates share the sampling mutex with the timer wait.
* Retaining AgentState, buffers and profiles on pause avoids freeing callback
  user data during a live transition.
* [Window::add()/add_batch()/rotate()](../include/window.hpp) use the same mutex.
  Rotation swaps records into a snapshot; publication uses that detached snapshot.
* The discard flag is protected by that window mutex as well.
* Device requests remember group and epoch in a separately locked bounded map.
  The callback uses acquisition metadata, not the current profile, to label a
  delayed result. Missing history yields unknown attribution.

Do not describe this as a GPU-wide barrier. The locks make our accesses ordered;
they do not prove all pre-stop in-flight GPU work has reported before a reply or
before the discard gate reopens. Exact installed-SDK callback guarantees remain
relevant. The device start path expects the profile callback to have completed
when rocprofiler_start_context returns.

## 8. Returning the result: control_reply() and handle_control()

control_reply builds host/PID identity, command number, local revision, active
collectors, selected group/interval, dropped count and outcome. handle_control
logs and sends it:

```cpp
std::clog << "CONTROL " << reply << '\n';
if (!control_bus_.send(control_prefix_ + ".reply", reply)) {
  std::cerr << "control result delivery failed; request outcome must be reconciled\n";
}
```

ControlBus::send calls native `ldms_msg_publish()` over the application's control
connection. The aggregator can forward the reply to a subscribed controller or
store it with the blobwriter, as we did in the test.

> The result comes from the application after the transition. Successful command
> publication alone is not proof that the application applied it. For an MCP,
> subscribe to the reply tag before sending the command and return actual replies.

APPLIED does not establish an all-node atomic transition or durable storage.
Malformed requests are currently logged locally without a structured error reply.
There is no automatic reconnect or discovery in this implementation.

## 9. Shutdown and demonstration evidence

shutdown sets shutting_down_ under runtime_mutex_, stops the runtime-startup
context as appropriate, joins the worker via stop_timer(), closes the control
connection, and then shuts down collectors and finishes measurement publication.
This prevents the worker from restarting resources during final cleanup.

In the December 14 fat1 test, all six replies were captured at the aggregator;
the application completed correctly. Stored records verified counter-group
switching and 100/200/100 ms cadence, a pause of both streams, and continued
tracing while device collection was disabled. This validates the tested single
process, not multi-node fanout or exact GPU-boundary completeness.

For a short screen-share explanation, show these three regions first:
**start() -> timer_loop() -> transition()**. Then show handle_control() for replies
and device.cpp for the actual SDK calls if Ben wants the details.

## Extension: new counters during execution

`handle_control()` now also accepts the `counters` operation, with counter names
instead of a prepared group number. Before stopping any collectors, transition()
calls `device_.prepare_profile(request.counters, selected_group, error)`. This
validates names for every selected agent, reuses an identical profile if present,
or creates all required SDK profiles with rollback of uncommitted handles on
failure. Group indices append rather than changing the meaning of old records.
The existing stopped-state selection then uses selected_group, and the context
startup callback applies the new profile. Counter-name lookup tables used by
buffer callbacks remain immutable; profile-bank changes are worker-owned.

Status and acknowledgements include counter_names. See control/README.md for
manual testing with only the initial counter configured and no extra startup
profiles. This extension passed mocked local checks, not a new fat1 GPU trial.

