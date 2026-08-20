package process

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/event"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

// TestProcessCommand_TTL_SleepsInsteadOfStop verifies that a Sleep-opted-in
// model with an idle TTL calls the backend's sleep API instead of killing the
// process, that the process stays StateReady throughout (sleep never changes
// ProcessState — verified empirically against real vLLM: /health and
// /v1/models both keep returning 200 while asleep), and that
// shared.ModelSleepingEvent fires before the sleep call lands on the wire —
// the mark-before-act ordering the whole design depends on for closing the
// admission race.
func TestProcessCommand_TTL_SleepsInsteadOfStop(t *testing.T) {
	skipIfNoSimpleResponder(t)

	var sleepCalls atomic.Int32
	var sawLevel atomic.Pointer[string]
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/sleep" {
			level := r.URL.Query().Get("level")
			sawLevel.Store(&level)
			sleepCalls.Add(1)
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	var eventFiredBeforeSleepCall atomic.Bool
	unsub := event.On(func(ev shared.ModelSleepingEvent) {
		// If the sleep call had already landed, sleepCalls would be >0 here.
		// Racing this exactly is inherently timing-sensitive, so this is a
		// best-effort corroboration, not the sole proof — the ordering is
		// guaranteed by the source (event.Emit precedes the sleepModel call
		// in the same goroutine, with nothing async between them), not by
		// this assertion.
		eventFiredBeforeSleepCall.Store(sleepCalls.Load() == 0)
	})
	t.Cleanup(unsub)

	cmd, _ := simpleResponderCmd(t, "-silent")
	cfg := config.ModelConfig{
		Cmd:                cmd,
		Proxy:              mock.URL,
		CheckEndpoint:      "/health",
		HealthCheckTimeout: 10,
		UnloadAfter:        1, // 1-second TTL
		Sleep:              true,
	}
	if runtime.GOOS == "windows" {
		cfg.CmdStop = "taskkill /f /t /pid ${PID}"
	}

	p := newProcessCommand(t, cfg)
	runAsync(t, p)
	defer func() {
		if p.State() == StateReady {
			p.Stop(testStopTimeout)
		}
	}()

	// Wait for the TTL goroutine to fire the sleep call.
	deadline := time.Now().Add(5 * time.Second)
	for sleepCalls.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(testPollInterval)
	}

	if got := sleepCalls.Load(); got != 1 {
		t.Fatalf("sleep calls=%d want 1", got)
	}
	if got := sawLevel.Load(); got == nil || *got != "1" {
		t.Errorf("sleep level=%v want %q (level 2 is a known vLLM restore bug, must never be used)", got, "1")
	}
	if got := p.State(); got != StateReady {
		t.Errorf("state after sleep=%s want %s (sleep must not change ProcessState)", got, StateReady)
	}
	if !eventFiredBeforeSleepCall.Load() {
		t.Errorf("ModelSleepingEvent did not appear to fire before the sleep API call")
	}
}

// TestProcessCommand_TTL_ReSleepsAfterWake is a regression test for a real
// bug caught during live end-to-end testing (not by the unit tests above):
// the TTL goroutine originally `return`ed unconditionally after a successful
// sleep, terminating itself. Since sleep never changes ProcessState, nothing
// else restarts that goroutine — so a model that woke up, served a request,
// and went idle again would never be put back to sleep a second time. This
// verifies the fix: the goroutine survives a sleep (State stays Ready, so it
// keeps polling), skips re-attempting sleep on an already-sleeping process,
// and re-arms correctly once Wake() clears that state — producing a second
// sleep call after a second idle period.
func TestProcessCommand_TTL_ReSleepsAfterWake(t *testing.T) {
	skipIfNoSimpleResponder(t)

	var sleepCalls atomic.Int32
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/sleep" {
			sleepCalls.Add(1)
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	cmd, _ := simpleResponderCmd(t, "-silent")
	cfg := config.ModelConfig{
		Cmd:                cmd,
		Proxy:              mock.URL,
		CheckEndpoint:      "/health",
		HealthCheckTimeout: 10,
		UnloadAfter:        1,
		Sleep:              true,
	}
	if runtime.GOOS == "windows" {
		cfg.CmdStop = "taskkill /f /t /pid ${PID}"
	}

	p := newProcessCommand(t, cfg)
	runAsync(t, p)
	defer func() {
		if p.State() == StateReady {
			p.Stop(testStopTimeout)
		}
	}()

	deadline := time.Now().Add(5 * time.Second)
	for sleepCalls.Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(testPollInterval)
	}
	if got := sleepCalls.Load(); got != 1 {
		t.Fatalf("sleep calls after first idle period=%d want 1", got)
	}
	if got := p.State(); got != StateReady {
		t.Fatalf("state after first sleep=%s want %s", got, StateReady)
	}

	// Simulate what the router's doWake does: call Wake directly (this is
	// the same interface method FIFO.OnRequest's asleep branch triggers).
	if err := p.Wake(t.Context()); err != nil {
		t.Fatalf("Wake: %v", err)
	}
	// Simulate the served request that follows a real wake — this is what
	// actually resets lastUse in production (Wake itself also touches it
	// pre-emptively, but a real request does too, via ServeHTTP).
	req := httptest.NewRequest("GET", "/", nil)
	p.ServeHTTP(httptest.NewRecorder(), req)

	deadline = time.Now().Add(5 * time.Second)
	for sleepCalls.Load() < 2 && time.Now().Before(deadline) {
		time.Sleep(testPollInterval)
	}
	if got := sleepCalls.Load(); got != 2 {
		t.Fatalf("sleep calls after second idle period=%d want 2 (TTL goroutine must survive a sleep and re-arm after wake)", got)
	}
}

// TestProcessCommand_TTL_SleepFailure_FallsBackToStop verifies that when the
// sleep API call itself fails, the TTL goroutine falls back to a real Stop —
// the resource must still eventually be freed rather than silently staying
// fully reserved forever because sleep didn't work.
func TestProcessCommand_TTL_SleepFailure_FallsBackToStop(t *testing.T) {
	skipIfNoSimpleResponder(t)

	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/sleep" {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	cmd, _ := simpleResponderCmd(t, "-silent")
	cfg := config.ModelConfig{
		Cmd:                cmd,
		Proxy:              mock.URL,
		CheckEndpoint:      "/health",
		HealthCheckTimeout: 10,
		UnloadAfter:        1,
		Sleep:              true,
	}
	if runtime.GOOS == "windows" {
		cfg.CmdStop = "taskkill /f /t /pid ${PID}"
	}

	p := newProcessCommand(t, cfg)
	runAsync(t, p)
	defer func() {
		if p.State() == StateReady {
			p.Stop(testStopTimeout)
		}
	}()

	deadline := time.Now().Add(5 * time.Second)
	for p.State() != StateStopped && time.Now().Before(deadline) {
		time.Sleep(testPollInterval)
	}

	if got := p.State(); got != StateStopped {
		t.Fatalf("state after failed sleep=%s want %s (must fall back to a real stop)", got, StateStopped)
	}
}

// TestWakeModel_NoOpOnAwakeBackend and the sleep/wake client tests below
// cover sleep_client.go directly against a fake HTTP backend, independent of
// the process machinery.
func TestWakeModel_Success(t *testing.T) {
	var calls int32
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/wake_up" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		atomic.AddInt32(&calls, 1)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	if err := wakeModel(t.Context(), mock.URL); err != nil {
		t.Fatalf("wakeModel: %v", err)
	}
	if calls != 1 {
		t.Errorf("calls=%d want 1", calls)
	}
}

func TestSleepModel_UsesLevel1(t *testing.T) {
	var sawQuery string
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawQuery = r.URL.RawQuery
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	if err := sleepModel(t.Context(), mock.URL); err != nil {
		t.Fatalf("sleepModel: %v", err)
	}
	if sawQuery != "level=1" {
		t.Errorf("query=%q want %q (level 2 must never be requested — known vLLM restore bug)", sawQuery, "level=1")
	}
}

func TestIsModelSleeping(t *testing.T) {
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/is_sleeping" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		_ = json.NewEncoder(w).Encode(map[string]bool{"is_sleeping": true})
	}))
	t.Cleanup(mock.Close)

	sleeping, err := isModelSleeping(t.Context(), mock.URL)
	if err != nil {
		t.Fatalf("isModelSleeping: %v", err)
	}
	if !sleeping {
		t.Errorf("isModelSleeping=false want true")
	}
}

func TestSleepModel_HTTPErrorPropagates(t *testing.T) {
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	t.Cleanup(mock.Close)

	if err := sleepModel(t.Context(), mock.URL); err == nil {
		t.Fatal("sleepModel: want error on non-200, got nil")
	}
}

// TestWakeModel_ConcurrentSleepAndWake is a lightweight regression guard for
// the race verified live against vLLM (see kvcached-repro on titan): firing
// wake concurrently with (or immediately after) sleep must not deadlock or
// panic. This fake backend can't reproduce vLLM's actual internal engine-core
// serialization, so it doesn't prove the same safety property — that proof is
// the empirical test against the real backend — but it does guard the Go
// client code itself against a concurrent-call regression.
func TestWakeModel_ConcurrentSleepAndWake(t *testing.T) {
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(mock.Close)

	var wg sync.WaitGroup
	errs := make(chan error, 2)
	wg.Add(2)
	go func() {
		defer wg.Done()
		errs <- sleepModel(t.Context(), mock.URL)
	}()
	go func() {
		defer wg.Done()
		errs <- wakeModel(t.Context(), mock.URL)
	}()
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Errorf("concurrent sleep/wake call failed: %v", err)
		}
	}
}
