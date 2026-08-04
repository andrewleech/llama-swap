// Package gpu provides a small live probe of per-GPU VRAM, used by the router's
// "vram" mode to decide model co-residency and eviction. It shells out to
// nvidia-smi rather than linking NVML so it stays dependency-free; results are
// cached briefly so a burst of scheduling decisions doesn't spawn a process
// each time. Probing the live device (not a static budget) is deliberate: it
// accounts for VRAM held by processes llama-swap does not manage.
package gpu

import (
	"bufio"
	"bytes"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// DeviceVRAM is a snapshot of one GPU's memory, in MiB.
type DeviceVRAM struct {
	Index    int
	TotalMiB int
	FreeMiB  int
}

// Prober reports per-device VRAM, caching results for a short TTL.
type Prober struct {
	ttl time.Duration
	run func() ([]byte, error) // injectable for tests

	mu     sync.Mutex
	cached map[int]DeviceVRAM
	at     time.Time
	now    func() time.Time
}

// NewProber returns a Prober that runs nvidia-smi and caches for ttl.
func NewProber(ttl time.Duration) *Prober {
	return &Prober{ttl: ttl, run: runNvidiaSmi, now: time.Now}
}

func runNvidiaSmi() ([]byte, error) {
	cmd := exec.Command("nvidia-smi",
		"--query-gpu=index,memory.total,memory.free",
		"--format=csv,noheader,nounits")
	return cmd.Output()
}

// Probe returns per-device VRAM keyed by GPU index, serving a cached snapshot
// while it is younger than the configured TTL. The returned map must not be
// mutated by callers.
func (p *Prober) Probe() (map[int]DeviceVRAM, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.cached != nil && p.now().Sub(p.at) < p.ttl {
		return p.cached, nil
	}
	out, err := p.run()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi probe failed: %w", err)
	}
	devs, err := parseNvidiaSmi(out)
	if err != nil {
		return nil, err
	}
	p.cached = devs
	p.at = p.now()
	return devs, nil
}

// parseNvidiaSmi parses "index, total, free" CSV lines (MiB, no units).
func parseNvidiaSmi(out []byte) (map[int]DeviceVRAM, error) {
	devs := make(map[int]DeviceVRAM)
	sc := bufio.NewScanner(bytes.NewReader(out))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) != 3 {
			return nil, fmt.Errorf("unexpected nvidia-smi line %q", line)
		}
		idx, err := strconv.Atoi(strings.TrimSpace(fields[0]))
		if err != nil {
			return nil, fmt.Errorf("parsing gpu index in %q: %w", line, err)
		}
		total, err := strconv.Atoi(strings.TrimSpace(fields[1]))
		if err != nil {
			return nil, fmt.Errorf("parsing memory.total in %q: %w", line, err)
		}
		free, err := strconv.Atoi(strings.TrimSpace(fields[2]))
		if err != nil {
			return nil, fmt.Errorf("parsing memory.free in %q: %w", line, err)
		}
		devs[idx] = DeviceVRAM{Index: idx, TotalMiB: total, FreeMiB: free}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("reading nvidia-smi output: %w", err)
	}
	if len(devs) == 0 {
		return nil, fmt.Errorf("nvidia-smi returned no devices")
	}
	return devs, nil
}
