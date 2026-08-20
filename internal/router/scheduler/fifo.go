package scheduler

import (
	"fmt"
	"sort"
	"strconv"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/process"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

// defaultConcurrencyLimit caps simultaneous in-flight requests per model when
// the model config leaves concurrencyLimit unset.
const defaultConcurrencyLimit = 10

// activeSwap tracks one in-flight swap and the callers waiting on it.
type activeSwap struct {
	modelID string
	evict   []string
	waiters []HandlerReq
}

// activeWake tracks one in-flight wake and the callers waiting on it — the
// wake equivalent of activeSwap. A model can only be woken, never evicted
// while waking (waking implies it was never stopped), so this needs no evict
// list.
type activeWake struct {
	modelID string
	waiters []HandlerReq
}

// FIFO is the default scheduler. Requests are handled in a first-in, first-out order.
// To reduce swapping requests for a model that is already running will be handled
// immediately by the running process.
//
// Requests into this schedule are handled like this:
//
// A B C A B C --> A A B B C C
//
// The strategy is simple and reduces the number of swaps required.
type FIFO struct {
	name    string
	logger  *logmon.Monitor
	planner Swapper
	cfg     config.FifoConfig
	effects Effects

	limits     map[string]int
	active     map[string]*activeSwap
	reserved   map[string]int
	inFlight   map[string]int
	lastUsed   map[string]time.Time
	queued     []HandlerReq
	asleep     map[string]bool
	activeWake map[string]*activeWake
}

// eviction asks the planner which running models to evict so target can serve.
// A StatefulSwapper additionally receives each running model's inflight count
// and last-used time, and may return an error meaning target cannot fit; the
// caller must reject the request with it. A plain Swapper never errors.
func (s *FIFO) eviction(target string, running []string) ([]string, error) {
	ss, ok := s.planner.(StatefulSwapper)
	if !ok {
		return s.planner.EvictionFor(target, running), nil
	}
	infos := make([]RunningModel, 0, len(running))
	for _, id := range running {
		infos = append(infos, RunningModel{ID: id, InFlight: s.inFlight[id], LastUsed: s.lastUsed[id]})
	}
	return ss.EvictionForState(target, infos)
}

// NewFIFO builds a FIFO scheduler. Per-model concurrency limits are derived
// from models: each model's ConcurrencyLimit overrides defaultConcurrencyLimit
// when set to a value greater than zero.
func NewFIFO(name string, logger *logmon.Monitor, planner Swapper, cfg config.FifoConfig, models map[string]config.ModelConfig, eff Effects) *FIFO {
	limits := make(map[string]int, len(models))
	for id, mc := range models {
		limit := defaultConcurrencyLimit
		if mc.ConcurrencyLimit > 0 {
			limit = mc.ConcurrencyLimit
		}
		limits[id] = limit
	}

	return &FIFO{
		name:       name,
		logger:     logger,
		planner:    planner,
		cfg:        cfg,
		effects:    eff,
		limits:     limits,
		active:     make(map[string]*activeSwap),
		reserved:   make(map[string]int),
		inFlight:   make(map[string]int),
		lastUsed:   make(map[string]time.Time),
		asleep:     make(map[string]bool),
		activeWake: make(map[string]*activeWake),
	}
}

// OnRequest decides what to do with one incoming ServeHTTP request. It never
// blocks indefinitely: any work that has to wait (starting a process, stopping
// siblings, waiting for ready) is deferred to a swap goroutine and reported back
// via OnSwapDone.
//
// The decision tree, in order:
//
//  1. Unknown model — respond with ErrModelNotFound and move on.
//  2. Asleep — join or start a wake (see joinOrStartWake). Reported back via
//     OnWakeDone, mirroring how a swap is reported via OnSwapDone.
//  3. A swap to the same model is already in flight — attach this waiter so
//     one swap serves all callers that asked for the same model.
//  4. Fast path — the target process is already ready, the planner sees
//     nothing to evict, and no in-flight swap is evicting it. Hand back its
//     ServeHTTP immediately.
//  5. Would collide with an in-flight swap (we'd stop their target, or they're
//     stopping us) — park in the queue for OnSwapDone to drain.
//  6. Would evict a process that is still handling requests — park in the
//     queue. OnServeDone will retry when the busy process drains.
//  7. Otherwise — start a new swap. This may run in parallel with other active
//     swaps when their evict sets don't intersect.
func (s *FIFO) OnRequest(req HandlerReq) {
	// (1) Unknown model.
	state, ok := s.effects.ModelState(req.Model)
	if !ok {
		s.logger.Debugf("%s: model %s not handled by this router", s.name, req.Model)
		s.rejectAdmission(req, ErrModelNotFound)
		return
	}

	if !s.admit(req) {
		return
	}

	// (2) Sleeping — join or start a wake instead of falling through to the
	// swap decision tree below. Checked before active-swap-join: a model
	// can't be both asleep and mid-swap at once (sleep only applies to
	// processes that stay ProcessState=ready throughout the cycle, which a
	// swap target by definition is not).
	if s.asleep[req.Model] {
		s.joinOrStartWake(req)
		return
	}

	// (3) Join an in-flight swap for the same model.
	if sw, ok := s.active[req.Model]; ok {
		s.logger.Debugf("%s: joining in-flight swap for model %s (%d waiters)", s.name, req.Model, len(sw.waiters)+1)
		sw.waiters = append(sw.waiters, req)
		return
	}

	running := s.runningSet(req.Model)
	evict, evErr := s.eviction(req.Model, running)
	if evErr != nil {
		// The planner says target cannot be made to fit at all (e.g. footprint
		// exceeds capacity). Reject rather than queue forever.
		s.logger.Debugf("%s: rejecting request for model %s: %v", s.name, req.Model, evErr)
		s.grantError(req, evErr)
		return
	}

	// (4) Fast path: ready, nothing to evict, and nobody is evicting us.
	if state == process.StateReady && len(evict) == 0 && !collidesWith(req.Model, evict, s.active) {
		s.logger.Debugf("%s: fast-path serving model %s (already ready)", s.name, req.Model)
		s.grantHandler(req, req.Model)
		return
	}

	// (5) Collision with an in-flight swap — queue.
	if collidesWith(req.Model, evict, s.active) {
		s.logger.Debugf("%s: queuing request for model %s (collides with in-flight swap)", s.name, req.Model)
		s.enqueue(req)
		return
	}

	// (6) Would evict a busy process — queue until it drains.
	if conflictsWithInFlight(evict, s.inFlight) {
		s.logger.Debugf("%s: queuing request for model %s (would evict in-flight process)", s.name, req.Model)
		s.enqueue(req)
		return
	}

	// (7) Start a new (possibly parallel) swap.
	s.logger.Debugf("%s: starting swap for model %s, evicting %v", s.name, req.Model, evict)
	s.startSwap(req, evict, running)
}

// joinOrStartWake attaches req to an in-flight wake for its model, or starts
// a new one. Mirrors startSwap's join-or-start shape for activeSwap: this is
// what coalesces N concurrent requests to a sleeping model into exactly one
// wake call instead of N.
func (s *FIFO) joinOrStartWake(req HandlerReq) {
	if aw, ok := s.activeWake[req.Model]; ok {
		s.logger.Debugf("%s: joining in-flight wake for model %s (%d waiters)", s.name, req.Model, len(aw.waiters)+1)
		aw.waiters = append(aw.waiters, req)
		return
	}
	s.logger.Debugf("%s: starting wake for model %s", s.name, req.Model)
	s.activeWake[req.Model] = &activeWake{modelID: req.Model, waiters: []HandlerReq{req}}
	s.effects.StartWake(req.Model)
}

// OnCancel removes a request whose client has disconnected from the queue and
// from every in-flight swap's waiters. If the request was the sole waiter of an
// active swap, the swap goroutine is left to complete on its own — OnSwapDone
// will find no waiters and simply clean up. This prevents drainQueue from ever
// starting a model load for a caller that is no longer there.
func (s *FIFO) OnCancel(req HandlerReq) {
	removed := false

	// Prune from the queue.
	if len(s.queued) > 0 {
		kept := s.queued[:0]
		for _, q := range s.queued {
			if q.Respond == req.Respond {
				removed = true
				s.release(q.Model)
				continue
			}
			kept = append(kept, q)
		}
		s.queued = kept
	}

	// Prune from any active swap's waiters.
	for _, sw := range s.active {
		filtered := sw.waiters[:0]
		for _, w := range sw.waiters {
			if w.Respond == req.Respond {
				removed = true
				s.release(w.Model)
				continue
			}
			filtered = append(filtered, w)
		}
		sw.waiters = filtered
	}

	// Prune from any active wake's waiters — same reasoning as active swaps
	// above. The wake goroutine itself is left to finish; OnWakeDone will
	// find a (possibly empty) waiter list and clean up normally.
	for _, aw := range s.activeWake {
		filtered := aw.waiters[:0]
		for _, w := range aw.waiters {
			if w.Respond == req.Respond {
				removed = true
				s.release(w.Model)
				continue
			}
			filtered = append(filtered, w)
		}
		aw.waiters = filtered
	}

	if removed {
		s.logger.Debugf("%s: cancelled request for model %s pruned from scheduler", s.name, req.Model)
		broadcastQueuePositions(s.queued)
	}
}

// OnSwapDone fans the result out to every waiter that joined this swap, removes
// the swap from the active map, then walks the queue once, promoting any items
// that no longer collide with the remaining active set. FIFO order is preserved:
// items still blocked stay in place.
func (s *FIFO) OnSwapDone(ev SwapDone) {
	sw, ok := s.active[ev.ModelID]
	if !ok {
		return
	}
	delete(s.active, ev.ModelID)

	for _, w := range sw.waiters {
		if ev.Err != nil {
			s.grantError(w, ev.Err)
		} else {
			s.grantHandler(w, ev.ModelID)
		}
	}

	s.drainQueue()
}

// OnWakeDone fans the result out to every waiter that joined this wake.
//
// On success, waiters are granted directly: ProcessState was "ready"
// throughout the sleep cycle, so there is no further readiness wait, unlike
// a swap target which must be waited on via WaitReady. asleep is cleared.
//
// On failure, the correct response depends on the process's CURRENT state,
// re-checked here rather than assumed:
//
//   - State has moved off StateReady (e.g. the sleep call itself had failed
//     earlier and the TTL goroutine fell back to a real Stop): the backend
//     genuinely isn't running. asleep is cleared and waiters are re-queued —
//     drainQueue's existing decision tree safely cold-restarts it.
//
//   - State is STILL StateReady. Sleep/wake never change ProcessState, so
//     this is the common real failure: the backend really is asleep (or
//     wedged) and the /wake_up call itself failed — timeout, network blip,
//     engine stuck. Clearing asleep and redispatching here would hit the
//     fast path (state==Ready, nothing to evict) and forward the request
//     straight into the exact hang wake was added to prevent. Instead:
//     error these waiters now — bounded time, no hang, matching a swap
//     failure's own grantError convention — and leave asleep[modelID] set so
//     the NEXT request tries a fresh wake rather than retrying in a loop
//     within this one.
func (s *FIFO) OnWakeDone(ev WakeDone) {
	aw, ok := s.activeWake[ev.ModelID]
	if !ok {
		return
	}
	delete(s.activeWake, ev.ModelID)

	if ev.Err != nil {
		if state, ok := s.effects.ModelState(ev.ModelID); ok && state == process.StateReady {
			s.logger.Warnf("%s: wake failed for model %s while still marked ready, erroring waiters (will retry wake on next request): %v", s.name, ev.ModelID, ev.Err)
			for _, w := range aw.waiters {
				s.grantError(w, ev.Err)
			}
			return
		}
		s.logger.Warnf("%s: wake failed for model %s, falling back to cold-restart path: %v", s.name, ev.ModelID, ev.Err)
		delete(s.asleep, ev.ModelID)
		for _, w := range aw.waiters {
			s.enqueue(w)
		}
		s.drainQueue()
		return
	}

	delete(s.asleep, ev.ModelID)
	for _, w := range aw.waiters {
		s.grantHandler(w, ev.ModelID)
	}

	s.drainQueue()
}

// OnModelSleeping marks modelID asleep. Called from a
// shared.ModelSleepingEvent subscription; see that event's doc comment for
// why it fires before the sleep call is issued rather than after it
// completes — that ordering is what closes the race between "TTL goroutine
// decides to sleep" and "backend has actually gone to sleep".
func (s *FIFO) OnModelSleeping(modelID string) {
	s.logger.Debugf("%s: model %s marked asleep", s.name, modelID)
	s.asleep[modelID] = true
}

// OnServeDone decrements the per-model in-flight count and, when that drops to
// zero, retries the queue: requests whose swap was deferred because they would
// have evicted this (now-idle) process can now proceed.
func (s *FIFO) OnServeDone(ev ServeDoneEvent) {
	s.inFlight[ev.ModelID]--
	s.release(ev.ModelID)
	if s.inFlight[ev.ModelID] <= 0 {
		delete(s.inFlight, ev.ModelID)
		s.drainQueue()
	}
}

// OnUnload reconciles router-owned state with the impending Stop, performs the
// Stop (synchronously, via Effects) so callers of Unload remain blocked until
// each targeted process has exited, then drains the queue.
func (s *FIFO) OnUnload(targets []string, timeout time.Duration) {
	unloadErr := fmt.Errorf("%s: model unloaded", s.name)

	targetSet := make(map[string]bool, len(targets))
	for _, id := range targets {
		targetSet[id] = true
	}

	// Release waiters of any in-flight swap whose target is being unloaded.
	// The swap goroutine itself is left to finish on its own; when its
	// SwapDone arrives, OnSwapDone will find no entry in active and drop it.
	for id := range targetSet {
		sw, ok := s.active[id]
		if !ok {
			continue
		}
		for _, w := range sw.waiters {
			s.grantError(w, unloadErr)
		}
		delete(s.active, id)
	}

	// Drop queued requests addressed to unloaded models. Requests for other
	// models stay queued and may benefit from drainQueue at the end.
	if len(s.queued) > 0 {
		kept := s.queued[:0]
		for _, w := range s.queued {
			if targetSet[w.Model] {
				s.grantError(w, unloadErr)
				continue
			}
			kept = append(kept, w)
		}
		s.queued = kept
	}

	// Stop the targeted processes. Done synchronously so Unload's caller can
	// rely on "after Unload returns, the process is stopped". inFlight is
	// intentionally NOT cleared here: each dying handler will fire its tracked
	// serve and reach OnServeDone in the normal way.
	s.effects.StopProcesses(timeout, targets)

	// Removing entries from active above may have unblocked queued requests
	// that previously collided with the now-cancelled swaps.
	s.drainQueue()
}

// OnShutdown grants err to every waiter still held by the scheduler.
func (s *FIFO) OnShutdown(err error) {
	for _, sw := range s.active {
		for _, w := range sw.waiters {
			s.grantError(w, err)
		}
	}
	for _, aw := range s.activeWake {
		for _, w := range aw.waiters {
			s.grantError(w, err)
		}
	}
	for _, w := range s.queued {
		s.grantError(w, err)
	}
}

// grantHandler hands the caller a tracked handler for modelID and, only if the
// caller was still there to receive it, bumps the in-flight count. Incrementing
// when the grant failed would strand the counter and block future evictions.
// Concurrency-limit rejection happens earlier in admit, before a request can
// start the loading stream.
func (s *FIFO) grantHandler(req HandlerReq, modelID string) {
	if err := shared.SetReqData(req.Ctx, "fifo_priority", strconv.Itoa(s.cfg.Priority[req.Model])); err != nil {
		s.logger.Debugf("failed to set fifo_priority metadata: %v", err)
	}

	if s.effects.GrantServe(req, modelID) {
		s.inFlight[modelID]++
		s.lastUsed[modelID] = time.Now()
	} else {
		s.release(modelID)
	}
}

// grantError reports a post-admission error to the caller and releases the
// request's reserved concurrency slot.
func (s *FIFO) grantError(req HandlerReq, err error) {
	s.release(req.Model)
	s.effects.GrantError(req, err)
}

// admit performs the pre-stream admission handshake. Accepted requests reserve
// one future serving slot until they serve, cancel while waiting, or receive a
// post-admission error.
func (s *FIFO) admit(req HandlerReq) bool {
	if s.reserved[req.Model] >= s.limit(req.Model) {
		s.rejectAdmission(req, shared.ConcurrencyLimitError{})
		return false
	}
	if !sendAdmission(req, nil) {
		return false
	}
	s.reserved[req.Model]++
	return true
}

func (s *FIFO) rejectAdmission(req HandlerReq, err error) {
	sendAdmission(req, err)
}

func sendAdmission(req HandlerReq, err error) bool {
	if req.Admit == nil {
		return true
	}
	done := reqDone(req)
	select {
	case <-done:
		return false
	default:
	}
	select {
	case req.Admit <- err:
		return true
	case <-done:
		return false
	}
}

func reqDone(req HandlerReq) <-chan struct{} {
	if req.Ctx == nil {
		return nil
	}
	return req.Ctx.Done()
}

func (s *FIFO) release(modelID string) {
	if s.reserved[modelID] <= 0 {
		panic(fmt.Sprintf("%s: release without reservation for model %s", s.name, modelID))
	}
	s.reserved[modelID]--
	if s.reserved[modelID] == 0 {
		delete(s.reserved, modelID)
	}
}

// limit returns the per-model concurrency cap, defaulting to
// defaultConcurrencyLimit when the model has no explicit entry.
func (s *FIFO) limit(modelID string) int {
	if l, ok := s.limits[modelID]; ok {
		return l
	}
	return defaultConcurrencyLimit
}

// startSwap records the swap as active and launches it via Effects. running is
// the set EvictionFor saw, forwarded to OnSwapStart so the planner logs against
// the same picture it decided on.
func (s *FIFO) startSwap(initial HandlerReq, evict, running []string) {
	s.active[initial.Model] = &activeSwap{
		modelID: initial.Model,
		evict:   evict,
		waiters: []HandlerReq{initial},
	}
	s.planner.OnSwapStart(initial.Model, running)
	s.effects.StartSwap(initial.Model, evict)
}

// enqueue inserts req into the queue in priority order: it goes just before the
// first queued item whose priority is strictly lower, so higher-priority models
// are serviced first while equal-priority requests keep their arrival (FIFO)
// order. Priorities come from the FifoConfig; unlisted models default to 0.
func (s *FIFO) enqueue(req HandlerReq) {
	p := s.cfg.Priority[req.Model]
	i := len(s.queued)
	for j, q := range s.queued {
		if s.cfg.Priority[q.Model] < p {
			i = j
			break
		}
	}
	s.queued = append(s.queued, HandlerReq{})
	copy(s.queued[i+1:], s.queued[i:])
	s.queued[i] = req
	broadcastQueuePositions(s.queued)
}

// drainQueue walks the queued requests in order, re-running the OnRequest
// decision tree against the (now smaller) active set. Items that can now start
// or join become satisfied; items still blocked remain queued in original order
// so they get another chance on the next swap completion.
func (s *FIFO) drainQueue() {
	if len(s.queued) == 0 {
		return
	}
	pending := s.queued
	var remaining []HandlerReq
	for _, req := range pending {
		state, ok := s.effects.ModelState(req.Model)
		if !ok {
			s.grantError(req, ErrModelNotFound)
			continue
		}
		// A queued item's model was NOT asleep at the moment it was enqueued
		// (OnRequest's asleep-check runs before enqueue is ever reached), but
		// it can go to sleep while sitting in the queue: idle-TTL sleep is
		// driven by process state alone, decoupled from the scheduler's queue
		// contents. Re-check here — without this, a request queued for an
		// unrelated collision could later hit the fast-path branch below
		// against a now-sleeping backend and hang exactly the way a missing
		// admission-time check would.
		if s.asleep[req.Model] {
			s.logger.Debugf("%s: queued request for model %s is now asleep, joining/starting wake", s.name, req.Model)
			s.joinOrStartWake(req)
			continue
		}
		if sw, ok := s.active[req.Model]; ok {
			s.logger.Debugf("%s: queued request for model %s now joining in-flight swap", s.name, req.Model)
			sw.waiters = append(sw.waiters, req)
			continue
		}
		running := s.runningSet(req.Model)
		evict, evErr := s.eviction(req.Model, running)
		if evErr != nil {
			s.logger.Debugf("%s: rejecting queued request for model %s: %v", s.name, req.Model, evErr)
			s.grantError(req, evErr)
			continue
		}
		if state == process.StateReady && len(evict) == 0 && !collidesWith(req.Model, evict, s.active) {
			s.logger.Debugf("%s: queued request for model %s now served fast-path", s.name, req.Model)
			s.grantHandler(req, req.Model)
			continue
		}
		if collidesWith(req.Model, evict, s.active) {
			remaining = append(remaining, req)
			continue
		}
		if conflictsWithInFlight(evict, s.inFlight) {
			remaining = append(remaining, req)
			continue
		}
		s.logger.Debugf("%s: queued request for model %s now starting swap, evicting %v", s.name, req.Model, evict)
		s.startSwap(req, evict, running)
	}
	s.queued = remaining
	broadcastQueuePositions(s.queued)
}

// runningSet is the live model set handed to the Swapper: every process the
// baseRouter reports as running, unioned with the targets of in-flight swaps
// (excluding excludeActive, the model whose own swap is being decided — its
// in-flight entry must not count as "already running"). The result is sorted so
// eviction decisions derived from it are deterministic.
func (s *FIFO) runningSet(excludeActive string) []string {
	seen := make(map[string]struct{})
	var out []string
	add := func(id string) {
		if _, dup := seen[id]; dup {
			return
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	for id := range s.effects.RunningModels() {
		add(id)
	}
	for _, id := range activeTargets(s.active, excludeActive) {
		add(id)
	}
	sort.Strings(out)
	return out
}

// activeTargets returns the IDs of every in-flight swap target except exclude.
// The planner uses this to account for models committed to but not yet reflected
// in process state.
func activeTargets(active map[string]*activeSwap, exclude string) []string {
	if len(active) == 0 {
		return nil
	}
	out := make([]string, 0, len(active))
	for id := range active {
		if id == exclude {
			continue
		}
		out = append(out, id)
	}
	return out
}

// collidesWith reports whether a new swap with this target and evict set can
// safely run alongside the currently active swaps. Same-target callers should
// JOIN (handled before this) — they do not collide with themselves.
func collidesWith(target string, evict []string, active map[string]*activeSwap) bool {
	for id, sw := range active {
		if id == target {
			continue
		}
		if containsString(evict, id) {
			return true
		}
		if containsString(sw.evict, target) {
			return true
		}
		if slicesOverlap(evict, sw.evict) {
			return true
		}
	}
	return false
}

// slicesOverlap reports whether xs and ys share any common element.
func slicesOverlap(xs, ys []string) bool {
	for _, x := range xs {
		if containsString(ys, x) {
			return true
		}
	}
	return false
}

// conflictsWithInFlight reports whether any model in evict is still handling
// requests. Stopping a busy process would cancel its callers' connections, so
// the scheduler defers the swap until those callers finish.
func conflictsWithInFlight(evict []string, inFlight map[string]int) bool {
	for _, m := range evict {
		if inFlight[m] > 0 {
			return true
		}
	}
	return false
}

func containsString(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

// broadcastQueuePositions sends each queued request its current 1-indexed
// position. Sends are non-blocking: if the channel is full, the old value is
// drained first so the consumer always sees the latest position.
func broadcastQueuePositions(queued []HandlerReq) {
	for i, req := range queued {
		pos := i + 1
		select {
		case req.PositionCh <- pos:
		default:
			select {
			case <-req.PositionCh:
			default:
			}
			select {
			case req.PositionCh <- pos:
			default:
			}
		}
	}
}
