# ROCprofiler, amdgpu_sampler and rdc_sampler coexistence

Source review, 2026-12-15. No simultaneous hardware run yet.

Use one LDMS aggregator. On each GPU node, put amdgpu_sampler and
rdc_sampler in separate ldmsd processes with distinct listener ports, set
names and producer identities. Run our ROCprofiler tool in the application.
Use the amdgpu_sampler default fields and the rdc_sampler default metrics.
Set `RDC_DISABLE_ROCP=1` in the environment of the daemon hosting RDC
before it starts. Leave RDC profiling fields out. This reserves the
profiling work for our application by disabling RDC's optional ROCP module.
It does not fix the separate SMI handle problem.

## Which builds need separate processes?

The [main](https://github.com/ovis-hpc/ldms/blob/main/ldms/src/sampler/amdgpu_sampler/ldms-sampler_amdgpu_sampler.rst)
and [b4.5](https://github.com/ovis-hpc/ldms/blob/b4.5/ldms/src/sampler/amdgpu_sampler/ldms-sampler_amdgpu_sampler.rst)
manuals warn about shared AMD SMI state. The [RDC plugin](https://github.com/ovis-hpc/ldms/blob/main/ldms/src/sampler/rdc_sampler/rdcinfo.c)
starts embedded RDC. Older librdc calls amdsmi_shut_down before amdsmi_init
when loaded. This can invalidate handles already held by amdgpu_sampler.
Metric filters and sampling intervals cannot prevent that initialization.

| Source inspected | Embedded RDC implementation | Recommendation |
| --- | --- | --- |
| [7.14](https://github.com/ROCm/rocm-systems/blob/81f82feea7120c02434d4432a2f373af0aa18dd0/projects/rdc/rdc_libs/rdc/src/RdcEmbeddedHandler.cc), [10.0](https://github.com/ROCm/rocm-systems/blob/6b0e43f341195e203754e08f850e437ff2fc09f9/projects/rdc/rdc_libs/rdc/src/RdcEmbeddedHandler.cc), [10.1](https://github.com/ROCm/rocm-systems/blob/7da43026e4f2ef7600433c38c820732f7a205d22/projects/rdc/rdc_libs/rdc/src/RdcEmbeddedHandler.cc), [10.2](https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/rdc/rdc_libs/rdc/src/RdcEmbeddedHandler.cc) | Old shutdown/init | Separate daemons |
| [10.3 BKC Nov 17](https://github.com/ROCm/rocm-systems/blob/2358b6d38727180e5c62154e4388c6c5a2e39d17/projects/rdc/include/rdc_lib/impl/RdcEmbeddedHandler.h) | No SmiSession member | Separate daemons |
| [10.3 release branch Dec 14](https://github.com/ROCm/rocm-systems/blob/c6a97ad0d9d6f0f646d102b08ef3852cb6f3dca2/projects/rdc/include/rdc_lib/impl/RdcEmbeddedHandler.h), [10.4 BKC Dec 15](https://github.com/ROCm/rocm-systems/blob/3ef4c15e399cd4e63b1211293757c172a6b082fe/projects/rdc/include/rdc_lib/impl/RdcEmbeddedHandler.h) | SmiSession member present | Candidates for same-daemon tests |

[AMD PR 14071](https://github.com/ROCm/rocm-systems/pull/14071) merged
November 21 as 6000ba0a6a4. The current 10.3 branch includes it despite
the LDMS manual's release note. Confirm the installed librdc build or
backport with AMD. A branch head does not establish packaged availability.
The LDMS manual lists 7.14 as the minimum for amdgpu_sampler.

## Independent profiler check

Our [device](../src/device.cpp), [trace](../src/trace.cpp), [PC](../src/pc.cpp)
and [dispatch](../src/dispatch.cpp) collectors use the SDK directly.
They do not initialize AMD SMI. [RDC module setup](https://github.com/ROCm/rocm-systems/blob/c6a97ad0d9d6f0f646d102b08ef3852cb6f3dca2/projects/rdc/rdc_libs/rdc/src/RdcModuleMgrImpl.cc)
includes an optional ROCP module. Its [disable switch](https://github.com/ROCm/rocm-systems/blob/c6a97ad0d9d6f0f646d102b08ef3852cb6f3dca2/projects/rdc/rdc_libs/rdc_modules/rdc_rocp/RdcTelemetryLib.cc)
was present in each release branch inspected above. Loading a module alone
does not establish an active GPU counter conflict.

## Hardware acceptance check

1. Record GPU model, LDMS revision and actual libraries loaded by each
   process. On Linux use `grep -E 'lib(amd_smi|rdc|rocprofiler)' /proc/PID/maps`
   with the daemon or application PID. Record package versions and build IDs.
2. Check each plugin alone, then both in separate daemons. Confirm timestamps
   advance and readings respond to idle/load changes on the same physical GPU.
   Check logs for invalid handles, stale values and failed field reads.
3. Add the application with tracing alone, then device counting and tracing.
   Repeat the [runtime switch](../control/README.md#manual-fat1-extension-check).
   Verify both counter names in their corresponding epochs, application
   progress, verification and receipts, and continuous valid sampler readings.
4. On a confirmed patched build repeat in one daemon, loading AMD SMI first
   and then RDC. Repeat in reverse order and through plugin shutdown/reload.
   Check the surviving plugin after stopping the other. Report PC sampling,
   dispatch/replay and concurrent RDC profiling as untested until run separately.
