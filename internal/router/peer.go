package router

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httputil"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/shared"
)

type peerMember struct {
	peerID       string
	reverseProxy *httputil.ReverseProxy
	apiKey       string
}

// peerPattern is a peer model entry that contains glob metacharacters (* or ?).
// The raw pattern is compiled to an anchored regexp and matched against the
// requested model id when no exact model entry is found.
type peerPattern struct {
	raw    string
	re     *regexp.Regexp
	member *peerMember
}

type Peer struct {
	cfg    config.Config
	logger *logmon.Monitor
	peers  map[string]*peerMember
	// patterns holds glob entries, sorted most-specific-first so that a more
	// precise pattern always wins over a broader one (e.g. "claude-opus-*"
	// before "claude-*"). Consulted only after an exact lookup in peers misses.
	patterns []peerPattern

	shutdownCtx  context.Context
	shutdownFn   context.CancelFunc
	shuttingDown atomic.Bool
	inflight     sync.WaitGroup
}

// isGlobPattern reports whether s contains glob metacharacters that make it a
// wildcard model entry rather than an exact model id.
func isGlobPattern(s string) bool {
	return strings.ContainsAny(s, "*?")
}

// compileGlob translates a shell-style glob (only * and ? are special) into an
// anchored regexp. Unlike path.Match, * spans any character including '/', so
// patterns match slash-containing model ids such as "author/model-*".
func compileGlob(pattern string) (*regexp.Regexp, error) {
	var b strings.Builder
	b.WriteByte('^')
	for _, r := range pattern {
		switch r {
		case '*':
			b.WriteString(".*")
		case '?':
			b.WriteByte('.')
		default:
			b.WriteString(regexp.QuoteMeta(string(r)))
		}
	}
	b.WriteByte('$')
	return regexp.Compile(b.String())
}

// wildcardCount counts glob metacharacters in a pattern; fewer means more
// specific. Used to order patterns so precise ones match before broad ones.
func wildcardCount(s string) int {
	return strings.Count(s, "*") + strings.Count(s, "?")
}

func NewPeer(cfg config.Config, logger *logmon.Monitor) (*Peer, error) {
	peers := cfg.Peers
	modelMap := make(map[string]*peerMember)

	var patterns []peerPattern
	seenPatterns := make(map[string]struct{})

	peerIDs := make([]string, 0, len(peers))
	for peerID := range peers {
		peerIDs = append(peerIDs, peerID)
	}
	sort.Strings(peerIDs)

	for _, peerID := range peerIDs {
		peer := peers[peerID]

		peerTransport := &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				Timeout:   time.Duration(peer.Timeouts.Connect) * time.Second,
				KeepAlive: time.Duration(peer.Timeouts.KeepAlive) * time.Second,
			}).DialContext,
			TLSHandshakeTimeout:   time.Duration(peer.Timeouts.TLSHandshake) * time.Second,
			ResponseHeaderTimeout: time.Duration(peer.Timeouts.ResponseHeader) * time.Second,
			ExpectContinueTimeout: time.Duration(peer.Timeouts.ExpectContinue) * time.Second,
			ForceAttemptHTTP2:     true,
			MaxIdleConns:          100,
			MaxIdleConnsPerHost:   10,
			IdleConnTimeout:       time.Duration(peer.Timeouts.IdleConn) * time.Second,
		}

		reverseProxy := &httputil.ReverseProxy{
			Transport: peerTransport,
			Rewrite: func(r *httputil.ProxyRequest) {
				r.SetURL(peer.ProxyURL)
				r.Out.Host = r.Out.URL.Host
			},
		}

		reverseProxy.ModifyResponse = func(resp *http.Response) error {
			if strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
				resp.Header.Set("X-Accel-Buffering", "no")
			}
			return nil
		}

		reverseProxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
			logger.Warnf("peer %s: proxy error: %v", peerID, err)
			errMsg := fmt.Sprintf("peer proxy error: %v", err)
			if runtime.GOOS == "darwin" && strings.Contains(err.Error(), "connect: no route to host") {
				errMsg += " (hint: on macOS, check System Settings > Privacy & Security > Local Network permissions)"
			}
			http.Error(w, errMsg, http.StatusBadGateway)
		}

		pp := &peerMember{
			peerID:       peerID,
			reverseProxy: reverseProxy,
			apiKey:       peer.ApiKey,
		}

		for _, modelID := range peer.Models {
			if isGlobPattern(modelID) {
				if _, found := seenPatterns[modelID]; found {
					logger.Warnf("peer %s: pattern %s already mapped to another peer, skipping", peerID, modelID)
					continue
				}
				re, err := compileGlob(modelID)
				if err != nil {
					logger.Warnf("peer %s: invalid model pattern %q, skipping: %v", peerID, modelID, err)
					continue
				}
				seenPatterns[modelID] = struct{}{}
				patterns = append(patterns, peerPattern{raw: modelID, re: re, member: pp})
				continue
			}
			if _, found := modelMap[modelID]; found {
				logger.Warnf("peer %s: model %s already mapped to another peer, skipping", peerID, modelID)
				continue
			}
			modelMap[modelID] = pp
		}
	}

	// Order patterns most-specific-first: fewer wildcards win, then longer raw
	// patterns. Stable sort preserves the sorted-peerID insertion order on ties,
	// so matching is deterministic regardless of Go's map iteration order.
	sort.SliceStable(patterns, func(i, j int) bool {
		wi, wj := wildcardCount(patterns[i].raw), wildcardCount(patterns[j].raw)
		if wi != wj {
			return wi < wj
		}
		return len(patterns[i].raw) > len(patterns[j].raw)
	})

	shutdownCtx, shutdownFn := context.WithCancel(context.Background())

	return &Peer{
		cfg:         cfg,
		logger:      logger,
		peers:       modelMap,
		patterns:    patterns,
		shutdownCtx: shutdownCtx,
		shutdownFn:  shutdownFn,
	}, nil
}

// matchPattern returns the peer member for the first glob pattern that matches
// model, or nil when none match. Patterns are pre-sorted most-specific-first.
func (r *Peer) matchPattern(model string) *peerMember {
	for i := range r.patterns {
		if r.patterns[i].re.MatchString(model) {
			return r.patterns[i].member
		}
	}
	return nil
}

func (r *Peer) Handles(model string) bool {
	if _, ok := r.peers[model]; ok {
		return true
	}
	return r.matchPattern(model) != nil
}

func (r *Peer) Shutdown(timeout time.Duration) error {
	if !r.shuttingDown.CompareAndSwap(false, true) {
		return fmt.Errorf("shutdown already in progress")
	}

	if timeout == 0 {
		r.shutdownFn()
		r.inflight.Wait()
		return nil
	}

	done := make(chan struct{})
	go func() {
		r.inflight.Wait()
		close(done)
	}()

	select {
	case <-done:
		return nil
	case <-time.After(timeout):
		r.shutdownFn()
		r.inflight.Wait()
		return fmt.Errorf("peer shutdown timed out after %v", timeout)
	}
}

func (r *Peer) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if r.shuttingDown.Load() {
		shared.SendError(w, req, fmt.Errorf("peer proxy is shutting down"))
		return
	}
	r.inflight.Add(1)
	defer r.inflight.Done()

	data, err := shared.FetchContext(req, r.cfg)
	if err != nil {
		shared.SendError(w, req, err)
		return
	}

	pp, found := r.peers[data.ModelID]
	if !found {
		pp = r.matchPattern(data.ModelID)
		found = pp != nil
	}
	if !found {
		r.logger.Warnf("peer model not found: %s", data.ModelID)
		shared.SendError(w, req, ErrNoPeerModelFound)
		return
	}

	r.logger.Debugf("peer: routing model %s to peer %s", data.ModelID, pp.peerID)

	if pp.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+pp.apiKey)
		req.Header.Set("x-api-key", pp.apiKey)
	}

	// Cancel the proxy request when the client disconnects or shutdown times out.
	// AfterFunc links both parent contexts to our child without a goroutine leak.
	ctx, cancel := context.WithCancel(context.Background())
	stopReq := context.AfterFunc(req.Context(), cancel)
	stopShutdown := context.AfterFunc(r.shutdownCtx, cancel)
	req = req.WithContext(ctx)

	pp.reverseProxy.ServeHTTP(w, req)

	stopShutdown()
	stopReq()
	cancel()
}
