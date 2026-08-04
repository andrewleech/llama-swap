package gpu

import (
	"errors"
	"testing"
	"time"
)

func TestParseNvidiaSmi(t *testing.T) {
	out := []byte("0, 16384, 12000\n1, 16384, 512\n")
	devs, err := parseNvidiaSmi(out)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(devs) != 2 {
		t.Fatalf("want 2 devices, got %d", len(devs))
	}
	if devs[0] != (DeviceVRAM{Index: 0, TotalMiB: 16384, FreeMiB: 12000}) {
		t.Errorf("dev0=%+v", devs[0])
	}
	if devs[1].FreeMiB != 512 {
		t.Errorf("dev1 free=%d want 512", devs[1].FreeMiB)
	}
}

func TestParseNvidiaSmi_Errors(t *testing.T) {
	if _, err := parseNvidiaSmi([]byte("")); err == nil {
		t.Error("empty output should error (no devices)")
	}
	if _, err := parseNvidiaSmi([]byte("0, 16384\n")); err == nil {
		t.Error("wrong field count should error")
	}
	if _, err := parseNvidiaSmi([]byte("x, 1, 2\n")); err == nil {
		t.Error("non-numeric index should error")
	}
}

func TestProber_Caches(t *testing.T) {
	calls := 0
	now := time.Unix(0, 0)
	p := &Prober{
		ttl: time.Second,
		run: func() ([]byte, error) { calls++; return []byte("0, 100, 50\n"), nil },
		now: func() time.Time { return now },
	}
	if _, err := p.Probe(); err != nil {
		t.Fatal(err)
	}
	now = now.Add(500 * time.Millisecond) // within ttl -> cached
	if _, err := p.Probe(); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("expected 1 nvidia-smi call within ttl, got %d", calls)
	}
	now = now.Add(2 * time.Second) // past ttl -> refresh
	if _, err := p.Probe(); err != nil {
		t.Fatal(err)
	}
	if calls != 2 {
		t.Fatalf("expected refresh past ttl, got %d calls", calls)
	}
}

func TestProber_Error(t *testing.T) {
	p := &Prober{
		ttl: time.Second,
		run: func() ([]byte, error) { return nil, errors.New("boom") },
		now: func() time.Time { return time.Unix(0, 0) },
	}
	if _, err := p.Probe(); err == nil {
		t.Error("probe should propagate run error")
	}
}
