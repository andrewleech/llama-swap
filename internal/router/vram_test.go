package router

import (
	"errors"
	"io"
	"reflect"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/gpu"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/router/scheduler"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

func res(vram int, devices ...int) config.ResourceConfig {
	return config.ResourceConfig{VRAMMiB: vram, Devices: devices}
}

func dev(idx, total, free int) gpu.DeviceVRAM {
	return gpu.DeviceVRAM{Index: idx, TotalMiB: total, FreeMiB: free}
}

var t0 = time.Unix(1_000_000, 0)

func TestPlanVRAM_FitsWithoutEviction(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 10000)}
	running := []vramModel{{id: "a", res: res(3000, 0), lastUsed: t0}}
	evict, err := planVRAMEviction("b", res(6000, 0), running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	if len(evict) != 0 {
		t.Fatalf("expected co-residency (no eviction), got %v", evict)
	}
}

func TestPlanVRAM_EvictIdleLRU(t *testing.T) {
	// dev0: 16000 total, only 2000 free -> need 6000 -> deficit 4000.
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 2000)}
	running := []vramModel{
		{id: "recent", res: res(3000, 0), lastUsed: t0.Add(10 * time.Minute)},
		{id: "old", res: res(5000, 0), lastUsed: t0}, // least recently used, covers 4000 alone
	}
	evict, err := planVRAMEviction("t", res(6000, 0), running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	if !reflect.DeepEqual(evict, []string{"old"}) {
		t.Fatalf("expected to evict only the LRU 'old', got %v", evict)
	}
}

func TestPlanVRAM_PrefersIdleOverBusy(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 2000)} // deficit 4000
	running := []vramModel{
		{id: "busy-old", res: res(5000, 0), inFlight: 1, lastUsed: t0},                // LRU but busy
		{id: "idle-new", res: res(5000, 0), inFlight: 0, lastUsed: t0.Add(time.Hour)}, // newer but idle
	}
	evict, err := planVRAMEviction("t", res(6000, 0), running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	if !reflect.DeepEqual(evict, []string{"idle-new"}) {
		t.Fatalf("idle should be preferred over busy even when busy is LRU, got %v", evict)
	}
}

func TestPlanVRAM_IncludesBusyWhenIdleInsufficient(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 2000)} // deficit 6000
	running := []vramModel{
		{id: "idle", res: res(3000, 0), inFlight: 0, lastUsed: t0},
		{id: "busy", res: res(4000, 0), inFlight: 2, lastUsed: t0.Add(time.Minute)},
	}
	evict, err := planVRAMEviction("t", res(8000, 0), running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	// idle (3000) alone leaves 3000 short; busy must join. Scheduler will then
	// queue the request until 'busy' drains rather than reject it.
	want := []string{"busy", "idle"}
	if !reflect.DeepEqual(evict, want) {
		t.Fatalf("expected both idle and busy evicted, got %v", evict)
	}
}

func TestPlanVRAM_CannotFit_ExternalHoldsMemory(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 2000)} // deficit 6000
	running := []vramModel{{id: "a", res: res(3000, 0), lastUsed: t0}}
	_, err := planVRAMEviction("t", res(8000, 0), running, devs)
	var cf shared.CannotFitError
	if !errors.As(err, &cf) {
		t.Fatalf("expected CannotFitError, got %v", err)
	}
}

func TestPlanVRAM_CannotFit_ExceedsCapacity(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 16000)}
	_, err := planVRAMEviction("t", res(20000, 0), nil, devs)
	var cf shared.CannotFitError
	if !errors.As(err, &cf) {
		t.Fatalf("expected CannotFitError for over-capacity footprint, got %v", err)
	}
}

func TestPlanVRAM_SplitModel(t *testing.T) {
	// target splits 24000 across dev0+dev1 -> 12000 each. dev0 fits, dev1 short.
	devs := map[int]gpu.DeviceVRAM{
		0: dev(0, 16000, 12000),
		1: dev(1, 16000, 5000),
	}
	running := []vramModel{{id: "b", res: res(8000, 1), lastUsed: t0}} // frees 8000 on dev1
	evict, err := planVRAMEviction("t", res(24000, 0, 1), running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	if !reflect.DeepEqual(evict, []string{"b"}) {
		t.Fatalf("expected to evict 'b' to free dev1, got %v", evict)
	}
}

func TestPlanVRAM_UnmanagedTargetRunsAlone(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 16000)}
	running := []vramModel{
		{id: "a", res: res(3000, 0), lastUsed: t0},
		{id: "b", res: res(3000, 0), lastUsed: t0},
	}
	evict, err := planVRAMEviction("t", config.ResourceConfig{}, running, devs)
	if err != nil {
		t.Fatalf("err=%v", err)
	}
	if !reflect.DeepEqual(evict, []string{"a", "b"}) {
		t.Fatalf("unmanaged target should evict all, got %v", evict)
	}
}

func TestPlanVRAM_TargetAlreadyResident(t *testing.T) {
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 100)}
	running := []vramModel{{id: "t", res: res(8000, 0), lastUsed: t0}}
	evict, err := planVRAMEviction("t", res(8000, 0), running, devs)
	if err != nil || evict != nil {
		t.Fatalf("resident target: evict=%v err=%v (want nil,nil)", evict, err)
	}
}

func TestPlanVRAM_IgnoresUnmanagedRunningAsVictim(t *testing.T) {
	// An opaque running tenant occupies dev0; its memory is already reflected in
	// free. It must NOT be chosen as a victim, so the target cannot fit.
	devs := map[int]gpu.DeviceVRAM{0: dev(0, 16000, 2000)}
	running := []vramModel{{id: "opaque", res: config.ResourceConfig{}, lastUsed: t0}}
	_, err := planVRAMEviction("t", res(8000, 0), running, devs)
	var cf shared.CannotFitError
	if !errors.As(err, &cf) {
		t.Fatalf("expected CannotFitError (opaque tenant not evictable), got %v", err)
	}
}

// fakeProber lets the swapper test run without a GPU.
type fakeProber struct {
	devs map[int]gpu.DeviceVRAM
	err  error
}

func (f fakeProber) Probe() (map[int]gpu.DeviceVRAM, error) { return f.devs, f.err }

func TestVRAMSwapper_ProbeFailureFallsBackToExclusive(t *testing.T) {
	sw := &vramSwapper{
		resources: map[string]config.ResourceConfig{"t": res(8000, 0), "a": res(4000, 0)},
		prober:    fakeProber{err: errors.New("nvidia-smi missing")},
		logger:    logmon.NewWriter(io.Discard),
	}
	evict, err := sw.EvictionForState("t", []scheduler.RunningModel{{ID: "a"}})
	if err != nil {
		t.Fatalf("probe failure should not error, got %v", err)
	}
	if !reflect.DeepEqual(evict, []string{"a"}) {
		t.Fatalf("probe failure should fall back to exclusive (evict all), got %v", evict)
	}
}
