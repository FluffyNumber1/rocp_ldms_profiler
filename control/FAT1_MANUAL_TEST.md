# fat1 manual test for selective ROCprofiler control

Run a ten-minute vector-add workload with one LDMS aggregator and the
application-side ROCprofiler tool. Start with only `SQ_WAVES` and add
`SQ_INSTS_VALU` during execution. No separate sampler daemon, custom
controller or MCP server is needed. See the [code walkthrough](TOOL_CPP_WALKTHROUGH.md).

| Terminal | Where | Purpose |
| --- | --- | --- |
| Upload | Windows PowerShell, then SFTP | Transfer the archive to Caraway |
| 1 | fat1 via Caraway | Build and run the foreground aggregator |
| 2 | fat1 via Caraway | Run the application for 600 seconds |
| 3 | fat1 via Caraway | Send commands, check replies and inspect output |

Use authorized GPU access. This single-node test uses `auth=none` and the
daemon may listen on all interfaces. Use only in an appropriate test environment.
Run one demo at a time because the terminals share `manual-run-path.txt`.

## 1. Upload to Caraway

**Windows PowerShell**

```powershell
cd C:\Users\rnadana\rocprof_rework

sftp rnadana@caraway
```

**At the `sftp>` prompt**

```text
lcd C:/Users/rnadana/rocprof_rework
put rocp-native-control.tar.gz
bye
```

## 2. Terminal 1 — Build on fat1

**Windows PowerShell**

```powershell
caraway
```

**Caraway**

```bash
ssh fat1
```

**fat1**

```bash
mkdir -p ~/rocp-native-control

tar -xzf ~/rocp-native-control.tar.gz \
  -C ~/rocp-native-control

cd ~/rocp-native-control
```

Verify that the latest optimization made it across.

```bash
grep -nE 'switch_profile|interval_updated' src/tool.cpp
```

Expect both terms. Save the environment once for all three terminals.

```bash
cat > fat1-env.sh <<'EOF'
export ROCM_PATH=/opt/rocm
export LDMS_PREFIX="$HOME/ovis/4.5.2"

export PATH="$LDMS_PREFIX/bin:$LDMS_PREFIX/sbin:$ROCM_PATH/bin:$PATH"

export LD_LIBRARY_PATH="$LDMS_PREFIX/lib:$LDMS_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ -d "$HOME/ovis/mcp-openssl11/lib" ]; then
    export LD_LIBRARY_PATH="$HOME/ovis/mcp-openssl11/lib:$LD_LIBRARY_PATH"
fi

export LDMSD_PLUGIN_LIBPATH="$LDMS_PREFIX/lib/ovis-ldms:$LDMS_PREFIX/lib64/ovis-ldms${LDMSD_PLUGIN_LIBPATH:+:$LDMSD_PLUGIN_LIBPATH}"
EOF

source fat1-env.sh
```

Check dependencies. Resolve any `not found` entry or missing command before continuing.

```bash
ldd "$LDMS_PREFIX/lib/libldms.so" | grep -E 'not found|libssl|libcrypto'

command -v g++ hipcc ldmsd ldms_msg_publish
```

Force a rebuild.

```bash
make -B -j4 tool vector-add \
  ROCM_PATH="$ROCM_PATH" \
  LDMS_PREFIX="$LDMS_PREFIX" \
  LDMS_LIBDIR="$LDMS_PREFIX/lib"
```

```bash
ls -lh build/librocprof_ldms_tool.so build/vector_add

ldd build/librocprof_ldms_tool.so | grep 'not found'

ss -ltnp | grep ':12411'
```

Expect both binaries and no output from the last two commands. If port 12411
is occupied, identify the listener before proceeding.

## 3. Terminal 1 — Start the aggregator

Create a unique run ID once on fat1.

```bash
export ROCP_CONTROL_JOB="fat1-selective-$(date -u +%Y%m%dT%H%M%SZ)-$$"

export RUN_DIR="/dev/shm/rocprof-control-$USER/$ROCP_CONTROL_JOB"

mkdir -p "$RUN_DIR"

printf '%s\n' "$RUN_DIR" > manual-run-path.txt

echo "$RUN_DIR"
```

Create the only LDMS daemon configuration needed for this test.

```bash
cat > "$RUN_DIR/aggregator.conf" <<EOF
msg_enable
load name=blob_msg_writer
config name=blob_msg_writer path=$RUN_DIR container=data message_tag=rocm_device_raw message_tag=rocm_trace_raw message_tag=rocprof.control.v2.${ROCP_CONTROL_JOB}.reply
EOF
```

Start the aggregator.

```bash
ldmsd -F \
  -x sock:12411 \
  -a none \
  -c "$RUN_DIR/aggregator.conf" \
  -l "$RUN_DIR/aggregator.log"
```

**Leave Terminal 1 running until Terminal 2 finishes.** It may be silent.

## 4. Terminal 2 — Launch the application

Open another Windows terminal. In PowerShell run `caraway`, then at the Caraway prompt run `ssh fat1`.

**fat1**

```bash
cd ~/rocp-native-control

source fat1-env.sh

export RUN_DIR="$(cat manual-run-path.txt)"
export ROCP_CONTROL_JOB="$(basename "$RUN_DIR")"

export ROCP_CONTROL_HOST=127.0.0.1
export ROCP_CONTROL_PORT=12411
```

Confirm the listener. The log may still be empty.

```bash
ss -ltnp | grep ':12411'
cat "$RUN_DIR/aggregator.log"
```

Use the repository configuration directly.

```bash
cp config/rocprofiler.conf "$RUN_DIR/application.conf"

cat "$RUN_DIR/application.conf"
```

| Setting | Initial value |
| --- | --- |
| Device counting | Enabled, agent ordinal 0 |
| Initial counter | SQ_WAVES only, no additional device profiles |
| Sampling interval | 100 ms |
| Publication interval | 1,000 ms |
| Kernel dispatch and memory copy tracing | Enabled |
| PC sampling and dispatch counting | Disabled |

Start the ten-minute workload when ready to issue commands. The application
deliberately sleeps 10 ms between synchronized kernels.

```bash
ROCM_LDMS_CONFIG="$RUN_DIR/application.conf" \
ROCP_TOOL_LIBRARIES="$PWD/build/librocprof_ldms_tool.so" \
  ./build/vector_add --seconds 600 \
  > "$RUN_DIR/application.log" 2>&1

echo "Application exit status: $?"
```

**Leave Terminal 2 running.** The ten-minute timer starts at launch.

## 5. Terminal 3 — Set up manual control

Open another Windows terminal. In PowerShell run `caraway`, then at the Caraway prompt run `ssh fat1`.

**fat1**

```bash
cd ~/rocp-native-control

source fat1-env.sh

export RUN_DIR="$(cat manual-run-path.txt)"
export ROCP_CONTROL_JOB="$(basename "$RUN_DIR")"
```

Define a shell function to send each command through the stock LDMS publisher.

```bash
control() {
    printf '%s\n' "$*" |
      ldms_msg_publish \
        -x sock \
        -h 127.0.0.1 \
        -p 12411 \
        -a none \
        -P 0600 \
        -m "rocprof.control.v2.${ROCP_CONTROL_JOB}.command" \
        -t string
}
```

Define a shortcut to view the application log.

```bash
check() {
    tail -n 15 "$RUN_DIR/application.log"
}
```

Check startup.

```bash
check

find "$RUN_DIR/data" -type f -printf '%f %s bytes\n'
```

Look for `CONTROL_READY`, `buffered tracing enabled`, `device counters enabled`,
`collection started` and increasing `PROGRESS kernel_launches=...` values.

## 6. Terminal 3 — Manual tests

**Run each block individually.** Allow 20–30 seconds between changes. Wait for
the matching application acknowledgement before continuing. If it hasn't appeared
after one second, run `check` again. Publisher exit alone cannot confirm execution.

### Test 1 — Verify initial state

```bash
control v2 0 status
sleep 1
check
```

Expect `OK`, `state=running`, `device=1`, `trace=1`, `group=0`, `groups=1`, `interval_ms=100` and `counter_names=SQ_WAVES`. If `waiting_hsa` appears, wait for startup and repeat status.

### Test 2 — Increase sampling resolution without restarting

```bash
control v2 1 select drain device_trace 0 50
sleep 1
check
```

Expect `APPLIED`, `interval_ms=50` and `detail=interval_updated`. Neither context should restart. Check for no additional `buffered tracing enabled` or `device counters enabled` lines.

### Test 3 — Request identical settings

```bash
control v2 2 select discard device_trace 0 50
sleep 1
check
```

Expect `APPLIED`, `detail=unchanged`, `dropped=0` and the same revision as command 1. No records should be discarded.

### Test 4 — Dynamically create a new counter profile

```bash
control v2 3 counters drain device_trace SQ_INSTS_VALU 200
sleep 1
check
```

Expect `APPLIED`, `device=1`, `trace=1`, `group=1`, `groups=2`, `interval_ms=200` and `counter_names=SQ_INSTS_VALU`. Look for a new `device counters enabled` line with no new `buffered tracing enabled` line.

### Test 5 — Reject an unsupported counter

```bash
control v2 4 counters drain device_trace NOT_A_REAL_COUNTER 100
sleep 1
check
```

Expect `REJECTED`, `counter_names=SQ_INSTS_VALU` and `interval_ms=200`. Both collectors should continue operating.

### Test 6 — Switch back using discard

```bash
control v2 5 counters discard device_trace SQ_WAVES 100
sleep 1
check
```

Expect `APPLIED`, `group=0`, `groups=2`, `counter_names=SQ_WAVES` and `detail=discarded_pending`. Only pending device records should be subject to discard. The drop count can be zero. Tracing should continue.

### Test 7 — Disable device counting while retaining tracing

```bash
control v2 6 select drain trace 0 100
sleep 1
check
```

Expect `APPLIED`, `device=0`, `pc=0` and `trace=1`.

### Test 8 — Re-enable device counting

```bash
control v2 7 resume drain device_trace 0 100
sleep 1
check
```

Expect `APPLIED`, `device=1`, `trace=1` and `detail=started`. Tracing should still have only its original startup message.

### Test 9 — Pause everything

```bash
control v2 8 pause drain
sleep 1
check
```

Expect `APPLIED`, `state=paused`, `device=0`, `pc=0` and `trace=0`. Wait about 20 seconds and run the following again.

```bash
check
```

Kernel launch progress should continue increasing while profiling is paused.

### Test 10 — Resume everything

```bash
control v2 9 resume drain device_trace 1 200
sleep 1
check
```

Expect `APPLIED`, `state=running`, `device=1`, `trace=1`, `group=1` and `counter_names=SQ_INSTS_VALU`. Both contexts should restart this time.

## 7. Terminal 3 — Verify selective restarts

```bash
grep -E 'CONTROL v2|buffered tracing enabled|device counters enabled' \
  "$RUN_DIR/application.log"
```

```bash
grep -c 'buffered tracing enabled' "$RUN_DIR/application.log"

grep -c 'device counters enabled' "$RUN_DIR/application.log"
```

For one device agent and the exact command sequence above, expect the following.

| Collector | Starts | When |
| --- | ---: | --- |
| Tracing | 2 | Initial launch and command 9 |
| Device counting | 5 | Initial launch and commands 3, 5, 7 and 9 |

These counts check context restarts. Inspect the measurements separately for
timing gaps, counter epochs and actual trace coverage.

## 8. Terminal 3 — Inspect live measurement data

Use the binary blob reader.

```bash
python3 ldms/read_blob.py --live --counts \
  "$RUN_DIR"/data/rocm_device_raw.DAT.*
```

```bash
python3 ldms/read_blob.py --live --counts \
  "$RUN_DIR"/data/rocm_trace_raw.DAT.*
```

Look for both counter names and kernel dispatch traces. The writer may still
have buffered data, including zero-byte OFFSET or reply files. Repeat the
checks after closing the aggregator.

## 9. Finish the application and aggregator

**Terminal 2** — Wait for `Application exit status: 0`.

**Terminal 3** — Check application verification and measurement transport receipts.

```bash
grep -E 'verification|Kernel launches:|TIMING tool\.(final_publish_ok|transport_receipts_ok)' \
  "$RUN_DIR/application.log"
```

Expect all three lines, in any order.

```text
TIMING tool.final_publish_ok=1
TIMING tool.transport_receipts_ok=1
Vector-add verification PASSED
```

**Terminal 1** — Only after the application exits, press **Ctrl+C** and wait
for the shell prompt so the aggregator closes the writer cleanly.

**Terminal 3** — Check finalized measurements and stored acknowledgements.

```bash
python3 ldms/read_blob.py --counts \
  "$RUN_DIR"/data/rocm_device_raw.DAT.*

python3 ldms/read_blob.py --counts \
  "$RUN_DIR"/data/rocm_trace_raw.DAT.*

find "$RUN_DIR/data" -type f -name '*.reply.DAT*' \
  -exec strings {} +
```

Expect `v2 0 OK`, `v2 4 REJECTED` for the invalid counter and `APPLIED` for the
remaining commands. Omit `--counts` to inspect decoded records. Check cadence
within each counter instance. Commands 1 and 2 should preserve the initial
epoch, and the interval should change from about 100 ms to 50 ms after command 1.
Check kernel dispatch IDs around switches separately. A full pause intentionally
interrupts tracing. This test cannot prove lossless delivery or a GPU-wide barrier.

## 10. Download the results for analysis

**Terminal 3 — fat1**

The run directory is in tmpfs. Save the results after closing the aggregator.
The archive and download below reuse the same name on subsequent runs.

```bash
tar -czf "$HOME/rocprof-selective-results.tar.gz" \
  -C "$(dirname "$RUN_DIR")" "$(basename "$RUN_DIR")"

ls -lh "$HOME/rocprof-selective-results.tar.gz"
```

**Windows PowerShell**

```powershell
cd C:\Users\rnadana\rocprof_rework

sftp rnadana@caraway
```

**At the `sftp>` prompt**

```text
lcd C:/Users/rnadana/rocprof_rework
get rocprof-selective-results.tar.gz
bye
```

---

## Rebuild the upload archive after future source changes

The supplied archive is ready to upload. To refresh it later, run this in Windows PowerShell before step 1.

```powershell
cd C:\Users\rnadana\rocprof_rework
tar -czf rocp-native-control.tar.gz `
  Makefile include src config control README.md ldms/README.md ldms/read_blob.py vector_add.cpp
```


## What the December 14 test established

Run: `fat1-manual-20261214T144454Z-225177`, application PID 225467.

* The application completed correctly after ten minutes.
* Status and all five changes were acknowledged; all six replies were stored.
* Counter records matched group 0 / SQ_WAVES and group 1 / SQ_INSTS_VALU.
* Per-instance sampling medians followed 100 -> 200 -> 100 ms across the relevant
  phases; four collection epochs were present.
* Counter and trace publications paused together; traces continued during the
  later device-counting pause.
* The finished capture contained 16,576 device records and 108,052 trace records.
* All stored blob offsets and message boundaries validated. Measurement transport
  receipts were 819/819, matching 262 device and 557 trace messages.

The extra correlation-retirement records had a known kind but an `unknown`
operation-name fallback. They were not malformed JSON. See the historical trace
configuration in the original run for those categories.

This validates one process on fat1. It does not establish multi-node fanout,
lossless GPU-wide switching, exact command-to-GPU timing boundaries, or profiling
overhead. Discard intentionally loses pending records; the application is not
paused or synchronized as a whole by these controls.

Detailed capture review: [fat1-native-control-20261214-review.json](../experiments/fat1-native-control-20261214-review.json).
Implementation walkthrough: [README.md](README.md).


