package config

import (
	"errors"
	"fmt"
	"runtime"

	"gopkg.in/yaml.v3"
)

const (
	MODEL_CONFIG_DEFAULT_TTL = -1
)

var validModalities = map[string]struct{}{
	"text":  {},
	"audio": {},
	"image": {},
}

// ModelCapConfig defines what modalities and features a model supports.
// Used in /v1/models to inform clients. An empty block (all zero values) is
// treated as not configured.
//
// The custom UnmarshalYAML stores an untyped representation so YAML anchors
// can be resolved before macro substitution. After ResolveMacros is called
// the typed fields (In, Out, Tools, Reranker, Context) are populated.
type ModelCapConfig struct {
	In       []string `yaml:"in"`
	Out      []string `yaml:"out"`
	Tools    bool     `yaml:"tools"`
	Reranker bool     `yaml:"reranker"`
	Context  int      `yaml:"context"`

	raw map[string]any
}

// UnmarshalYAML decodes capabilities into an untyped map. This materializes
// YAML aliases and merge keys while allowing macro placeholders in fields
// that will ultimately be decoded as ints or bools.
func (c *ModelCapConfig) UnmarshalYAML(value *yaml.Node) error {
	return value.Decode(&c.raw)
}

// ResolveMacros substitutes all macros in the untyped representation (LIFO
// order matching LoadConfigFromReader), then decodes the resolved values into
// the typed fields.
func (c *ModelCapConfig) ResolveMacros(macros MacroList) error {
	if c.raw == nil {
		return c.Validate()
	}

	var resolved any = c.raw
	for i := len(macros) - 1; i >= 0; i-- {
		entry := macros[i]
		var err error
		resolved, err = substituteMacroInValue(resolved, entry.Name, entry.Value)
		if err != nil {
			return fmt.Errorf("capabilities: failed macro substitution: %w", err)
		}
	}
	if err := validateNestedForUnknownMacros(resolved, "capabilities"); err != nil {
		return err
	}

	var node yaml.Node
	if err := node.Encode(resolved); err != nil {
		return fmt.Errorf("capabilities: failed to encode after macro substitution: %w", err)
	}
	*c = ModelCapConfig{}
	type rawCap ModelCapConfig
	if err := node.Decode((*rawCap)(c)); err != nil {
		return fmt.Errorf("capabilities: failed to decode after macro substitution: %w", err)
	}

	return c.Validate()
}

// Empty returns true when all fields are at their zero values.
func (c ModelCapConfig) Empty() bool {
	return len(c.In) == 0 && len(c.Out) == 0 && !c.Tools && !c.Reranker && c.Context == 0
}

// Validate checks that all modality values are recognized and context is
// non-negative. Returns an error if any value is invalid.
func (c ModelCapConfig) Validate() error {
	for _, m := range c.In {
		if _, ok := validModalities[m]; !ok {
			return fmt.Errorf("capabilities.in: invalid modality %q, must be one of: text, audio, image", m)
		}
	}
	for _, m := range c.Out {
		if _, ok := validModalities[m]; !ok {
			return fmt.Errorf("capabilities.out: invalid modality %q, must be one of: text, audio, image", m)
		}
	}
	if c.Context < 0 {
		return errors.New("capabilities.context: must be >= 0")
	}
	return nil
}

// TimeoutsConfig holds timeout settings for proxy connections
// 0 = no timeout
type TimeoutsConfig struct {
	Connect        int `yaml:"connect"`
	KeepAlive      int `yaml:"keepalive"`
	ResponseHeader int `yaml:"responseHeader"`
	TLSHandshake   int `yaml:"tlsHandshake"`
	ExpectContinue int `yaml:"expectContinue"`
	IdleConn       int `yaml:"idleConn"`
}

type ModelConfig struct {
	Cmd           string   `yaml:"cmd"`
	CmdStop       string   `yaml:"cmdStop"`
	Proxy         string   `yaml:"proxy"`
	Aliases       []string `yaml:"aliases"`
	Env           []string `yaml:"env"`
	CheckEndpoint string   `yaml:"checkEndpoint"`
	UnloadAfter   int      `yaml:"ttl"`
	UnloadTimeout int      `yaml:"unloadTimeout"`
	Unlisted      bool     `yaml:"unlisted"`
	UseModelName  string   `yaml:"useModelName"`

	// #179 for /v1/models
	Name        string `yaml:"name"`
	Description string `yaml:"description"`

	// Limit concurrency of HTTP requests to process
	ConcurrencyLimit int `yaml:"concurrencyLimit"`

	// Sleep opts a model into sleep-instead-of-stop: the TTL idle timer calls
	// the backend's sleep API instead of killing the process, and an incoming
	// request to a sleeping model triggers a wake instead of a cold restart.
	// Only meaningful for backends that expose POST /sleep?level=1, POST
	// /wake_up, and GET /is_sleeping (vLLM's dev-mode sleep API, requires
	// VLLM_SERVER_DEV_MODE=1 + --enable-sleep-mode on the backend). Ignored by
	// backends without those endpoints — such a model just never sleeps.
	Sleep bool `yaml:"sleep"`

	// Resources declares the model's GPU footprint, used by the "vram" router
	// mode to decide whether the model can be co-resident with others or which
	// least-recently-used models to evict to make room. Optional; a model with
	// no resources declared is treated as needing exclusive use of the GPUs.
	Resources ResourceConfig `yaml:"resources"`

	// Model filters see issue #174
	Filters ModelFilters `yaml:"filters"`

	// Macros: see #264
	// Model level macros take precedence over the global macros
	Macros MacroList `yaml:"macros"`

	// Metadata: see #264
	// Arbitrary metadata that can be exposed through the API
	Metadata map[string]any `yaml:"metadata"`

	// override global setting
	SendLoadingState *bool `yaml:"sendLoadingState"`

	// Timeout settings for proxy connections
	Timeouts TimeoutsConfig `yaml:"timeouts"`

	// Capabilities defines what modalities and features the model supports.
	Capabilities ModelCapConfig `yaml:"capabilities"`

	// Copy of HealthCheckTimeout from global config
	HealthCheckTimeout int `yaml:"healthCheckTimeout"`
}

// ResourceConfig declares a model's GPU footprint for the "vram" router mode.
//
//   - Devices lists the physical GPU indices (nvidia-smi order) the model
//     occupies. A single index means single-card; multiple means the model
//     splits across those cards.
//   - VRAMMiB is the model's TOTAL resident footprint across Devices; the vram
//     planner assumes it is spread evenly across them.
//
// Both must be set for a model to be "managed". A model missing either is
// treated as opaque: it runs alone (evicts everything, and is evicted by
// anything), preserving the exclusive-group behaviour for undeclared models.
type ResourceConfig struct {
	Devices []int `yaml:"devices"`
	VRAMMiB int   `yaml:"vramMiB"`
}

// Managed reports whether the model declared enough to participate in
// vram-based fit/eviction decisions.
func (r ResourceConfig) Managed() bool {
	return r.VRAMMiB > 0 && len(r.Devices) > 0
}

func (m *ModelConfig) UnmarshalYAML(unmarshal func(interface{}) error) error {
	type rawModelConfig ModelConfig
	defaults := rawModelConfig{
		Cmd:              "",
		CmdStop:          "",
		Proxy:            "http://localhost:${PORT}",
		Aliases:          []string{},
		Env:              []string{},
		CheckEndpoint:    "/health",
		UnloadAfter:      MODEL_CONFIG_DEFAULT_TTL, // use GlobalTTL
		UnloadTimeout:    0,                        // use global UnloadTimeout
		Unlisted:         false,
		UseModelName:     "",
		ConcurrencyLimit: 0,
		Sleep:            false,
		Name:             "",
		Description:      "",

		// matches http.DefaultTransport
		Timeouts: TimeoutsConfig{
			Connect:        30,
			KeepAlive:      30,
			ResponseHeader: 0,
			TLSHandshake:   10,
			ExpectContinue: 1,
			IdleConn:       90,
		},
	}

	// the default cmdStop to taskkill /f /t /pid ${PID}
	if runtime.GOOS == "windows" {
		defaults.CmdStop = "taskkill /f /t /pid ${PID}"
	}

	if err := unmarshal(&defaults); err != nil {
		return err
	}

	*m = ModelConfig(defaults)
	return nil
}

func (m *ModelConfig) SanitizedCommand() ([]string, error) {
	return SanitizeCommand(m.Cmd)
}

// ModelFilters embeds Filters and adds legacy support for strip_params field
// See issue #174
type ModelFilters struct {
	Filters `yaml:",inline"`
}

func (m *ModelFilters) UnmarshalYAML(unmarshal func(interface{}) error) error {
	type rawModelFilters ModelFilters
	defaults := rawModelFilters{}

	if err := unmarshal(&defaults); err != nil {
		return err
	}

	// Try to unmarshal with the old field name for backwards compatibility
	if defaults.StripParams == "" {
		var legacy struct {
			StripParams string `yaml:"strip_params"`
		}
		if legacyErr := unmarshal(&legacy); legacyErr != nil {
			return errors.New("failed to unmarshal legacy filters.strip_params: " + legacyErr.Error())
		}
		defaults.StripParams = legacy.StripParams
	}

	*m = ModelFilters(defaults)
	return nil
}

// SanitizedStripParams wraps Filters.SanitizedStripParams for backwards compatibility
// Returns ([]string, error) to match existing API
func (f ModelFilters) SanitizedStripParams() ([]string, error) {
	return f.Filters.SanitizedStripParams(), nil
}
