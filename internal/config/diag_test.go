package config

import (
	"strings"
	"testing"
)

// TestLoadConfig_VramRouterPreserved guards the bug where the final routing
// canonicalization in LoadConfigFromReader clobbered a `routing.router.use:
// vram` selection back to "group" (it only knew group/matrix), silently
// disabling vram mode.
func TestLoadConfig_VramRouterPreserved(t *testing.T) {
	yaml := `
models:
  m1:
    cmd: server --port ${PORT}
    resources: {devices: [1], vramMiB: 4000}
routing:
  router:
    use: vram
`
	c, err := LoadConfigFromReader(strings.NewReader(yaml))
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if c.Routing.Router.Use != "vram" {
		t.Fatalf("Router.Use = %q, want \"vram\" (canonicalization must not clobber vram)", c.Routing.Router.Use)
	}
	if got := c.Models["m1"].Resources; got.VRAMMiB != 4000 || len(got.Devices) != 1 || got.Devices[0] != 1 {
		t.Errorf("resources not parsed: %+v", got)
	}
}
