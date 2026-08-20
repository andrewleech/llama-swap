package process

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

// sleepHTTPTimeout bounds a single sleep/wake/is_sleeping call. Measured
// wake time is ~1-1.5s; this leaves generous headroom without risking a
// stuck TTL goroutine or a stuck doWake goroutine on a wedged backend.
const sleepHTTPTimeout = 30 * time.Second

// sleepModel calls the backend's dev-mode sleep API (level 1 only — level 2
// discards weights and reloads from disk on wake, which as of vLLM 0.26.0
// restores to zeroed/uninitialized state and never recovers; verified this
// is a vLLM bug independent of kvcached, not something this fork can work
// around, so level is not exposed as a parameter here).
func sleepModel(ctx context.Context, baseURL string) error {
	return postSleepRequest(ctx, baseURL+"/sleep?level=1")
}

// wakeModel calls the backend's wake_up API. Safe to call on an already-awake
// backend (verified: returns 200, is_sleeping stays false, no side effects)
// and safe to call while a sleep call is still in flight (verified: vLLM's
// engine core serializes sleep/wake internally regardless of HTTP arrival
// order — six races fired 10-50ms apart all resolved to a correct, awake,
// serving model). This is what makes the mark-before-act event ordering safe:
// the worst case for a request racing a not-yet-complete sleep is a redundant
// wake, not corruption.
func wakeModel(ctx context.Context, baseURL string) error {
	return postSleepRequest(ctx, baseURL+"/wake_up")
}

// isModelSleeping queries the backend's is_sleeping state. Used only for
// observability/debugging — the scheduler tracks sleep state itself (set on
// ModelSleepingEvent, cleared when doWake completes) rather than polling this
// on the hot path.
func isModelSleeping(ctx context.Context, baseURL string) (bool, error) {
	ctx, cancel := context.WithTimeout(ctx, sleepHTTPTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/is_sleeping", nil)
	if err != nil {
		return false, fmt.Errorf("building is_sleeping request: %w", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false, fmt.Errorf("calling is_sleeping: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("is_sleeping returned status %d", resp.StatusCode)
	}
	var body struct {
		IsSleeping bool `json:"is_sleeping"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return false, fmt.Errorf("decoding is_sleeping response: %w", err)
	}
	return body.IsSleeping, nil
}

func postSleepRequest(ctx context.Context, url string) error {
	ctx, cancel := context.WithTimeout(ctx, sleepHTTPTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		return fmt.Errorf("building request for %s: %w", url, err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("calling %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s returned status %d", url, resp.StatusCode)
	}
	return nil
}
