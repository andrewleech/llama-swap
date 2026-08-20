package scheduler

import (
	"errors"
	"testing"

	"github.com/mostlygeek/llama-swap/internal/process"
)

// TestFIFO_AsleepModel_StartsWake covers OnRequest's step 2: a request for a
// model already marked asleep must trigger a wake instead of falling through
// to the normal swap decision tree, even though the process itself reports
// StateReady (sleep never changes ProcessState).
func TestFIFO_AsleepModel_StartsWake(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady // sleep never changes ProcessState
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	s.OnRequest(req("a"))

	if got := len(eff.wakes); got != 1 {
		t.Fatalf("StartWake calls=%d want 1", got)
	}
	if eff.wakes[0] != "a" {
		t.Errorf("StartWake called for %q want %q", eff.wakes[0], "a")
	}
	// Must NOT have taken the fast path or started a swap despite
	// state==ready.
	if got := eff.served("a"); got != 0 {
		t.Errorf("served(a)=%d want 0 before OnWakeDone", got)
	}
	if got := eff.startsFor("a"); got != 0 {
		t.Errorf("StartSwap(a)=%d want 0 (asleep model must wake, not swap)", got)
	}
}

// TestFIFO_AsleepModel_CoalescesWaiters covers the property that makes async
// wake actually pay off: N concurrent requests to a sleeping model must
// produce exactly one StartWake call, all sharing its result — the same
// coalescing swap already does for N concurrent cold-start requests.
func TestFIFO_AsleepModel_CoalescesWaiters(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	s.OnRequest(req("a"))
	s.OnRequest(req("a"))
	s.OnRequest(req("a"))

	if got := len(eff.wakes); got != 1 {
		t.Fatalf("StartWake calls=%d want 1 (three requests share one wake)", got)
	}

	s.OnWakeDone(WakeDone{ModelID: "a"})

	if got := eff.served("a"); got != 3 {
		t.Errorf("served(a)=%d want 3 (one wake serves all waiters)", got)
	}
}

// TestFIFO_OnWakeDone_Success_GrantsDirectly covers that a successful wake
// grants waiters immediately with no further readiness wait: ProcessState
// was "ready" throughout the sleep cycle (verified empirically — /health and
// /v1/models both return 200 while asleep), unlike a swap target which must
// be waited on.
func TestFIFO_OnWakeDone_Success_GrantsDirectly(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	s.OnRequest(req("a"))
	s.OnWakeDone(WakeDone{ModelID: "a"})

	if got := eff.served("a"); got != 1 {
		t.Fatalf("served(a)=%d want 1", got)
	}
	if s.asleep["a"] {
		t.Errorf("asleep[a] still true after successful OnWakeDone")
	}
	if _, ok := s.activeWake["a"]; ok {
		t.Errorf("activeWake[a] still present after OnWakeDone")
	}
}

// TestFIFO_OnWakeDone_Failure_RedispatchesNotErrors covers the corrected
// design from the original plan: a failed wake must NOT error the waiter.
// The realistic cause is the TTL goroutine's own sleep call having failed
// and fallen back to a real Stop() — the backend was never actually asleep,
// wake_up fails (connection refused), and the correct outcome is the normal
// cold-restart path, which this test simulates via the stubPlanner starting
// a swap once asleep is cleared and the model is re-evaluated as genuinely
// stopped.
func TestFIFO_OnWakeDone_Failure_RedispatchesNotErrors(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateStopped // sleep attempt failed, TTL fell back to Stop
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a") // stale mark: scheduler believes "a" is asleep
	s.OnRequest(req("a"))
	if got := len(eff.wakes); got != 1 {
		t.Fatalf("StartWake calls=%d want 1", got)
	}

	s.OnWakeDone(WakeDone{ModelID: "a", Err: errors.New("connection refused")})

	if got := eff.errored("a"); got != 0 {
		t.Errorf("errored(a)=%d want 0 (failed wake must self-heal via cold-restart, not error the caller)", got)
	}
	if got := eff.startsFor("a"); got != 1 {
		t.Errorf("StartSwap(a)=%d want 1 (re-dispatched through normal decision tree, sees StateStopped)", got)
	}
	if s.asleep["a"] {
		t.Errorf("asleep[a] still true after failed OnWakeDone — must clear unconditionally")
	}
}

// TestFIFO_OnWakeDone_Failure_StillReady_ErrorsWaitersNotHang covers the real
// failure mode the original design missed: /wake_up itself fails (timeout,
// wedged engine, network blip) while the backend genuinely is still asleep.
// Sleep/wake never change ProcessState, so this looks identical at the state
// layer to a successful wake — eff.states stays StateReady throughout. The
// old unconditional "clear asleep, redispatch" behavior would have hit the
// fast path here and forwarded straight into the hang wake exists to
// prevent. The fix: error the waiters now (bounded time) and leave
// asleep[modelID] set so the next request gets a fresh wake attempt instead
// of retrying in a loop within this one.
func TestFIFO_OnWakeDone_Failure_StillReady_ErrorsWaitersNotHang(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady // backend never left ready — still asleep, wake_up itself failed
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	s.OnRequest(req("a"))
	s.OnRequest(req("a"))
	if got := len(eff.wakes); got != 1 {
		t.Fatalf("StartWake calls=%d want 1", got)
	}

	s.OnWakeDone(WakeDone{ModelID: "a", Err: errors.New("wake_up: context deadline exceeded")})

	if got := eff.errored("a"); got != 2 {
		t.Errorf("errored(a)=%d want 2 (both waiters must get a prompt error, not hang or fast-path into a still-asleep backend)", got)
	}
	if got := eff.served("a"); got != 0 {
		t.Errorf("served(a)=%d want 0 (must not fast-path to a backend that never confirmed it woke)", got)
	}
	if !s.asleep["a"] {
		t.Errorf("asleep[a] cleared after a failure that left state==Ready — next request would wrongly fast-path instead of retrying the wake")
	}
	if _, ok := s.activeWake["a"]; ok {
		t.Errorf("activeWake[a] still present after OnWakeDone")
	}

	// A subsequent request must retry the wake, not fast-path or hang.
	s.OnRequest(req("a"))
	if got := len(eff.wakes); got != 2 {
		t.Errorf("StartWake calls=%d want 2 (next request must retry the wake)", got)
	}
	if got := eff.served("a"); got != 0 {
		t.Errorf("served(a)=%d want 0 (retry request must wait on the new wake, not fast-path)", got)
	}

	s.OnWakeDone(WakeDone{ModelID: "a"})
	if got := eff.served("a"); got != 1 {
		t.Errorf("served(a)=%d want 1 (retry succeeds once wake actually succeeds)", got)
	}
}

// TestFIFO_DrainQueue_AsleepModel_StartsWake covers the gap that would have
// reintroduced the hang bug via a different path: a request already sitting
// in the queue (blocked on an unrelated collision) whose model falls asleep
// while queued must be redirected to a wake, not granted via drainQueue's
// fast-path branch — idle-TTL sleep is driven by process state alone and is
// not aware of the scheduler's queue contents, so this is a real, not
// hypothetical, race window.
func TestFIFO_DrainQueue_AsleepModel_StartsWake(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateStopped
	eff.states["b"] = process.StateReady
	planner := &stubPlanner{evict: map[string][]string{"a": {"b"}}}
	s := newFIFO(planner, eff)

	// Occupy the collision: start a swap for "a" whose evict set includes
	// "b", then queue a fresh request for "b" — it collides because starting
	// "a"'s swap has already committed to evicting "b".
	s.OnRequest(req("a"))
	if got := eff.startsFor("a"); got != 1 {
		t.Fatalf("StartSwap(a)=%d want 1", got)
	}
	s.OnRequest(req("b")) // must queue: collides with a's in-flight swap
	if got := len(s.queued); got != 1 {
		t.Fatalf("queued=%d want 1 (b collides with a's swap)", got)
	}

	// "b" falls asleep while its request sits queued.
	s.OnModelSleeping("b")

	// Finishing a's swap drains the queue and must route b's queued request
	// through the wake path, not the fast-path grant.
	eff.states["a"] = process.StateReady
	s.OnSwapDone(SwapDone{ModelID: "a"})

	if got := eff.served("b"); got != 0 {
		t.Errorf("served(b)=%d want 0 (must wake before serving a sleeping model)", got)
	}
	if got := len(eff.wakes); got != 1 {
		t.Fatalf("StartWake calls=%d want 1", got)
	}
	if eff.wakes[0] != "b" {
		t.Errorf("StartWake called for %q want %q", eff.wakes[0], "b")
	}
}

// TestFIFO_OnCancel_WakeWaiter covers pruning a disconnected caller from an
// in-flight wake's waiters, mirroring OnCancel's existing handling of active
// swap waiters.
func TestFIFO_OnCancel_WakeWaiter(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	r1 := reqCh("a")
	r2 := reqCh("a")
	s.OnRequest(r1)
	s.OnRequest(r2)

	aw, ok := s.activeWake["a"]
	if !ok || len(aw.waiters) != 2 {
		t.Fatalf("activeWake[a] waiters=%v want 2 entries before cancel", aw)
	}

	s.OnCancel(r1)

	aw, ok = s.activeWake["a"]
	if !ok || len(aw.waiters) != 1 {
		t.Fatalf("activeWake[a] waiters after cancel = %v want 1 entry", aw)
	}

	s.OnWakeDone(WakeDone{ModelID: "a"})
	if got := eff.served("a"); got != 1 {
		t.Errorf("served(a)=%d want 1 (only the non-cancelled waiter)", got)
	}
}

// TestFIFO_OnShutdown_WakeWaiters covers that shutdown fails every waiter of
// an in-flight wake, mirroring existing swap-waiter handling.
func TestFIFO_OnShutdown_WakeWaiters(t *testing.T) {
	eff := newFakeEffects()
	eff.states["a"] = process.StateReady
	s := newFIFO(&stubPlanner{}, eff)

	s.OnModelSleeping("a")
	s.OnRequest(req("a"))
	s.OnRequest(req("a"))

	s.OnShutdown(errors.New("shutting down"))

	if got := eff.errored("a"); got != 2 {
		t.Errorf("errored(a)=%d want 2", got)
	}
}
