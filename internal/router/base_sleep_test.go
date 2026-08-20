package router

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/event"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

// These tests exercise wake through the REAL channel-based run loop with
// genuinely concurrent goroutines — the FIFO-level tests in
// scheduler/fifo_sleep_test.go drive the same decision tree synchronously in
// one goroutine and can't catch a race in doWake, the wakeDoneCh select, or
// ServeHTTP's own admission/respond channels. Requested explicitly
// (datasheet-wiki, 2026-08-20): the original single-request live smoke test
// on comsol proved the happy path but left both failure-under-load and
// real concurrency unproven.

// markAsleep emits ModelSleepingEvent and waits for the run loop to have
// consumed it (asleep[modelID]=true) before the test proceeds.
func markAsleep(t *testing.T, b *baseRouter, modelID string) {
	t.Helper()
	event.Emit(shared.ModelSleepingEvent{ProcessName: modelID})
	waitProcessed(t, b.testProcessed, 1)
}

// TestBaseRouter_Wake_ConcurrentRequestsCoalesceToOneWake fires 16 concurrent
// requests at a sleeping model — the concurrencyLimit now configured on the
// production OvisOCR2-bulk entry — and verifies: exactly one Wake() call
// (joinOrStartWake coalescing actually holds under real goroutine
// concurrency, not just sequential test calls), all 16 served with no drops
// or double-grants, and a 17th request arriving during the same wake is
// rejected at admission (429) rather than piling up or breaking the other
// 16 — proving waiters parked on an in-flight wake don't consume admission
// slots in a way that starves or self-throttles the model awake.
func TestBaseRouter_Wake_ConcurrentRequestsCoalesceToOneWake(t *testing.T) {
	a := newFakeProcess("a")
	a.markReady() // sleep never changes ProcessState — verified empirically
	a.wakeBlock = make(chan struct{})

	const n = 16
	conf := config.Config{
		HealthCheckTimeout: 5,
		Models: map[string]config.ModelConfig{
			"a": {ConcurrencyLimit: n},
		},
	}
	b := newTestBaseWithConfig(t, conf, map[string]process.Process{"a": a}, &stubPlanner{})
	markAsleep(t, b, "a")

	codes := make([]int, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			w := httptest.NewRecorder()
			b.ServeHTTP(w, newRequest("a"))
			codes[i] = w.Code
		}(i)
	}

	waitSignal(t, a.wakeStarted, "wake start")
	waitProcessed(t, b.testProcessed, n) // every one of the n requests has been through OnRequest

	if got := a.wakeCalls.Load(); got != 1 {
		t.Fatalf("wakeCalls=%d want 1 (all %d concurrent requests must coalesce into one wake)", got, n)
	}

	// A 17th request arrives while the wake is still in flight: must be
	// rejected at admission, not silently dropped or queued forever, and
	// must not disturb the 16 already-admitted waiters.
	w17 := httptest.NewRecorder()
	b.ServeHTTP(w17, newRequest("a"))
	if w17.Code != http.StatusTooManyRequests {
		t.Errorf("17th (over-limit) request status=%d want 429", w17.Code)
	}

	close(a.wakeBlock)
	wg.Wait()

	served := 0
	for i, code := range codes {
		if code == http.StatusOK {
			served++
		} else {
			t.Errorf("request %d status=%d want 200", i, code)
		}
	}
	if served != n {
		t.Errorf("served=%d want %d (no waiter dropped or double-granted)", served, n)
	}
	if got := a.serveCalls.Load(); got != int32(n) {
		t.Errorf("serveCalls=%d want %d", got, n)
	}
}

// TestBaseRouter_Wake_FailureWhileStillReady_ErrorsNotHang is the router-level
// regression for the gap found reviewing OnWakeDone's failure path: sleep and
// wake never change ProcessState, so when /wake_up itself fails (timeout,
// wedged engine, network blip) the process is STILL reported StateReady —
// indistinguishable at the state layer from a successful wake. The scheduler
// must not fast-path a redispatch into that ambiguity (that IS the hang wake
// was built to prevent); it must error the caller in bounded time. A
// subsequent request must still be able to recover once the backend is
// actually reachable again.
func TestBaseRouter_Wake_FailureWhileStillReady_ErrorsNotHang(t *testing.T) {
	a := newFakeProcess("a")
	a.markReady()
	a.wakeErr = errors.New("wake_up: context deadline exceeded")

	b := newTestBase(t, map[string]process.Process{"a": a}, &stubPlanner{})
	markAsleep(t, b, "a")

	done := make(chan int, 1)
	go func() {
		w := httptest.NewRecorder()
		b.ServeHTTP(w, newRequest("a"))
		done <- w.Code
	}()

	select {
	case code := <-done:
		if code == http.StatusOK {
			t.Fatalf("request succeeded despite wake failure (status=%d)", code)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("request hung after wake failure — this is exactly the hang wake exists to prevent")
	}

	// Recovery: the backend becomes reachable again (wakeErr cleared) and a
	// fresh request must retry the wake and succeed, not stay stuck believing
	// the model is unrecoverably asleep.
	a.wakeErr = nil
	w2 := httptest.NewRecorder()
	b.ServeHTTP(w2, newRequest("a"))
	if w2.Code != http.StatusOK {
		t.Fatalf("recovery request status=%d want 200 (must retry wake, not stay stuck)", w2.Code)
	}
	if got := a.wakeCalls.Load(); got != 2 {
		t.Errorf("wakeCalls=%d want 2 (one failed attempt, one successful retry)", got)
	}
}
