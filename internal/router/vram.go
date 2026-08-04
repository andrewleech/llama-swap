package router

import (
	"fmt"
	"sort"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/gpu"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/router/scheduler"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

// vramProbeTTL bounds how stale a VRAM snapshot may be when reused across a
// burst of scheduling decisions.
const vramProbeTTL = time.Second

// VRAM is a router whose eviction policy is driven by live GPU memory: a model
// is loaded alongside whatever is already resident when it fits, and otherwise
// the least-recently-used idle models are evicted until it does. Requests are
// held (queued) rather than rejected whenever eviction of a busy model would
// make room; only a genuine impossibility (footprint exceeds capacity, or the
// shortfall is held by processes this router does not manage) is refused.
type VRAM struct {
	*baseRouter
}

// vramProber is the subset of *gpu.Prober the swapper needs (injectable in tests).
type vramProber interface {
	Probe() (map[int]gpu.DeviceVRAM, error)
}

func NewVRAM(conf config.Config, proxylog, upstreamlog *logmon.Monitor) (*VRAM, error) {
	resources := make(map[string]config.ResourceConfig, len(conf.Models))
	for id, mc := range conf.Models {
		resources[id] = mc.Resources
	}

	swapper := &vramSwapper{
		resources: resources,
		prober:    gpu.NewProber(vramProbeTTL),
		logger:    proxylog,
	}

	// Any model may run; the planner decides co-residency from live VRAM.
	processes := make(map[string]process.Process, len(conf.Models))
	base, err := newBaseRouter("vram", conf, processes, proxylog, swapper)
	if err != nil {
		return nil, fmt.Errorf("creating base router: %w", err)
	}

	for mid, modelCfg := range conf.Models {
		procLog := logmon.NewWriter(upstreamlog)
		p, err := process.New(base.procCtx, mid, modelCfg, procLog, proxylog)
		if err != nil {
			base.shutdownFn()
			base.procCancel()
			return nil, fmt.Errorf("creating process for %q: %w", mid, err)
		}
		processes[mid] = p
	}

	r := &VRAM{baseRouter: base}
	go base.run()
	return r, nil
}

// vramSwapper is a scheduler.StatefulSwapper backed by a live VRAM probe.
type vramSwapper struct {
	resources map[string]config.ResourceConfig
	prober    vramProber
	logger    *logmon.Monitor
}

// EvictionFor satisfies the plain Swapper interface. The scheduler always
// prefers EvictionForState for a StatefulSwapper, so this only runs if some
// caller uses the base interface; it degrades gracefully by treating every
// running model as idle with a zero last-used time.
func (s *vramSwapper) EvictionFor(target string, running []string) []string {
	rs := make([]scheduler.RunningModel, len(running))
	for i, id := range running {
		rs[i] = scheduler.RunningModel{ID: id}
	}
	evict, _ := s.EvictionForState(target, rs)
	return evict
}

func (s *vramSwapper) EvictionForState(target string, running []scheduler.RunningModel) ([]string, error) {
	devs, err := s.prober.Probe()
	if err != nil {
		// Availability over precision: if we cannot read VRAM, fall back to the
		// exclusive behaviour (evict everything) so the target still loads,
		// rather than refusing the request on a transient probe hiccup.
		s.logger.Warnf("vram: probe failed, falling back to exclusive load for %s: %v", target, err)
		return evictAll(target, running), nil
	}

	rms := make([]vramModel, 0, len(running))
	for _, r := range running {
		rms = append(rms, vramModel{
			id:       r.ID,
			res:      s.resources[r.ID],
			inFlight: r.InFlight,
			lastUsed: r.LastUsed,
		})
	}
	return planVRAMEviction(target, s.resources[target], rms, devs)
}

func (s *vramSwapper) OnSwapStart(target string, running []string) {
	s.logger.Infof("vram: model=%s starting (running=%v)", target, running)
}

func evictAll(target string, running []scheduler.RunningModel) []string {
	var evict []string
	for _, r := range running {
		if r.ID != target {
			evict = append(evict, r.ID)
		}
	}
	sort.Strings(evict)
	return evict
}

// vramModel is a running model plus its declared footprint and runtime state,
// the input to the pure planner.
type vramModel struct {
	id       string
	res      config.ResourceConfig
	inFlight int
	lastUsed time.Time
}

// planVRAMEviction is the pure fit/eviction decision (no probe, no scheduler).
//
//   - If target is already resident, nothing is evicted.
//   - An unmanaged target runs alone (evict everything).
//   - Otherwise the target's per-device demand (its VRAM split evenly across its
//     devices) is compared to live free memory. If it fits, nothing is evicted
//     (co-residency). If not, managed models on the deficit devices are evicted
//     idle-first then least-recently-used, accounting each one's declared freed
//     memory, until the deficit clears.
//   - If even evicting every managed model on those devices leaves a shortfall,
//     the target cannot fit (memory held by external processes, or footprint
//     exceeds capacity) and a CannotFitError is returned. Busy victims are
//     included in the evict set when needed — the scheduler then queues the
//     request until they drain rather than rejecting it.
func planVRAMEviction(target string, tr config.ResourceConfig, running []vramModel, devs map[int]gpu.DeviceVRAM) ([]string, error) {
	for _, m := range running {
		if m.id == target {
			return nil, nil // already resident
		}
	}

	if !tr.Managed() {
		var evict []string
		for _, m := range running {
			evict = append(evict, m.id)
		}
		sort.Strings(evict)
		return evict, nil
	}

	n := len(tr.Devices)
	demand := tr.VRAMMiB / n
	if tr.VRAMMiB%n != 0 {
		demand++ // round up so an uneven split never under-reserves
	}

	targetDevs := make(map[int]bool, n)
	deficit := make(map[int]int)
	for _, d := range tr.Devices {
		targetDevs[d] = true
		dev, ok := devs[d]
		if !ok {
			return nil, shared.CannotFitError{Message: fmt.Sprintf(
				"model %q requires GPU %d but the VRAM probe did not report it", target, d)}
		}
		if demand > dev.TotalMiB {
			return nil, shared.CannotFitError{Message: fmt.Sprintf(
				"model %q needs %d MiB on GPU %d which has only %d MiB total", target, demand, d, dev.TotalMiB)}
		}
		if demand > dev.FreeMiB {
			deficit[d] = demand - dev.FreeMiB
		}
	}
	if len(deficit) == 0 {
		return nil, nil // fits alongside whatever is resident
	}

	// Candidates: managed running models occupying a deficit device, ordered
	// idle-first then least-recently-used, so we evict the cheapest victims.
	var cands []vramModel
	for _, m := range running {
		if !m.res.Managed() {
			continue // opaque tenant: its memory is already reflected in free
		}
		for _, d := range m.res.Devices {
			if targetDevs[d] {
				cands = append(cands, m)
				break
			}
		}
	}
	sort.SliceStable(cands, func(i, j int) bool {
		bi, bj := cands[i].inFlight > 0, cands[j].inFlight > 0
		if bi != bj {
			return !bi // idle models before busy ones
		}
		return cands[i].lastUsed.Before(cands[j].lastUsed) // LRU first
	})

	var evict []string
	for _, c := range cands {
		if len(deficit) == 0 {
			break
		}
		freed := c.res.VRAMMiB / len(c.res.Devices)
		helps := false
		for _, d := range c.res.Devices {
			if _, ok := deficit[d]; ok {
				helps = true
				break
			}
		}
		if !helps {
			continue // evicting c would not touch a deficit device
		}
		evict = append(evict, c.id)
		for _, d := range c.res.Devices {
			if rem, ok := deficit[d]; ok {
				if rem-freed <= 0 {
					delete(deficit, d)
				} else {
					deficit[d] = rem - freed
				}
			}
		}
	}

	if len(deficit) > 0 {
		short := make([]int, 0, len(deficit))
		for d := range deficit {
			short = append(short, d)
		}
		sort.Ints(short)
		return nil, shared.CannotFitError{Message: fmt.Sprintf(
			"model %q cannot fit: GPU(s) %v still short after evicting all managed models "+
				"(remaining memory is held by external processes)", target, short)}
	}

	sort.Strings(evict)
	return evict, nil
}
