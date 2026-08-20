package process

import (
	"context"
	"net/http"
	"time"

	"github.com/mostlygeek/llama-swap/internal/logmon"
)

type ProcessState string

const (
	StateStopped  ProcessState = ProcessState("stopped")
	StateStarting ProcessState = ProcessState("starting")
	StateReady    ProcessState = ProcessState("ready")
	StateStopping ProcessState = ProcessState("stopping")

	// process is shutdown and will not be restarted
	StateShutdown ProcessState = ProcessState("shutdown")
)

type Process interface {
	// Run starts the process blocks until the process is terminated.
	// The timeout parameter controls how long to wait for the process to get
	// to a ready state to process traffic
	Run(timeout time.Duration) error

	// WaitReady blocks until the process is ready to serve requests
	// or the context is cancelled. It returns nil when the process is ready
	WaitReady(context.Context) error

	// Stop blocks until the process has terminated. It returns nil when
	// the process terminated as expected (exit 0)
	Stop(timeout time.Duration) error

	// State returns the current state of the process
	// Note: this is a snapshot of the state at the time of the call
	// and may change at any time after the call returns.
	State() ProcessState

	// ServeHTTP forwards requests to the underlying process
	// Calling it when the process is not ready will result in a
	// 503 response with a body indicating it is a llama-swap-error
	ServeHTTP(http.ResponseWriter, *http.Request)

	// Wake calls the backend's wake_up API against the process's own proxy
	// URL. Safe to call on an already-awake backend (verified no-op) or one
	// still mid-sleep (verified: the backend serializes sleep/wake internally,
	// so this either resolves immediately or once the in-flight sleep
	// completes — never corrupts state). Callers should only invoke this for
	// a model config.Sleep opted into; calling it on a backend that never
	// exposed the dev-mode sleep API will simply error.
	Wake(ctx context.Context) error

	// Sleep calls the backend's sleep (level 1) API against the process's own
	// proxy URL. Does NOT change ProcessState — the process stays "ready"
	// throughout (verified: /health and /v1/models both return 200 while
	// asleep). Callers must pair a successful mark-before-act
	// shared.ModelSleepingEvent emission with this call — see that event's
	// doc comment for why the ordering matters.
	Sleep(ctx context.Context) error

	// Logger returns the monitor that captures this process's stdout/stderr.
	Logger() *logmon.Monitor
}
