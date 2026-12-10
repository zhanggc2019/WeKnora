package main

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"log"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

type savedSettings struct {
	Values     map[string]string `json:"values"`
	Generation uint64            `json:"generation"`
}

type managed struct {
	ctx                              context.Context
	listen, dataPath, filePath, csrf string
	authURL                          string
	mu                               sync.RWMutex
	settings                         savedSettings
	active                           *bridge
	stopWorkers                      func()
}

// newManaged opens persisted settings or seeds the setup page from existing environment variables.
func newManaged(ctx context.Context, getenv func(string) string) (*managed, error) {
	listen, dataPath := servicePaths(getenv)
	m := &managed{
		ctx: ctx, listen: listen, dataPath: dataPath, filePath: dataPath + ".settings.json", csrf: rand.Text(),
		authURL: strings.TrimSpace(getenv("WECHAT_KF_AUTH_URL")),
	}
	data, err := os.ReadFile(m.filePath)
	switch {
	case err == nil:
		if err := json.Unmarshal(data, &m.settings); err != nil || m.settings.Values == nil {
			return nil, errors.New("invalid customer-service settings file")
		}
	case errors.Is(err, os.ErrNotExist):
		m.settings.Values = make(map[string]string, len(adminFields))
		for _, field := range adminFields {
			m.settings.Values[field.Name] = strings.TrimSpace(getenv(field.Name))
		}
		if m.settings.Values["WEKNORA_BASE_URL"] == "" {
			m.settings.Values["WEKNORA_BASE_URL"] = "http://127.0.0.1:8080"
		}
	default:
		return nil, err
	}
	cfg, err := m.validated(m.settings)
	if err == nil {
		db, err := openStore(cfg.dataPath, cfg.corpID+"/"+cfg.account, time.Now())
		if err != nil {
			return nil, err
		}
		m.active = newBridge(cfg, db, wechatAPI)
		m.stopWorkers = startWorkers(ctx, m.active)
	}
	return m, nil
}

// validated reuses the existing validation and selects the matching conversation journal.
func (m *managed) validated(state savedSettings) (config, error) {
	cfg, err := readConfig(func(key string) string { return state.Values[key] })
	if err != nil {
		return config{}, err
	}
	cfg.listen, cfg.dataPath = m.listen, m.dataPath
	if state.Generation != 0 {
		ext := filepath.Ext(cfg.dataPath)
		cfg.dataPath = strings.TrimSuffix(cfg.dataPath, ext) + "." + strconv.FormatUint(state.Generation, 10) + ext
	}
	return cfg, nil
}

// formConfig merges write-only credential fields without forwarding a saved key to a new address.
// The caller holds the settings lock while taking this snapshot.
func (m *managed) formConfig(form url.Values) (savedSettings, config, string) {
	next := savedSettings{Values: maps.Clone(m.settings.Values), Generation: m.settings.Generation}
	for _, field := range adminFields {
		value := strings.TrimSpace(form.Get(field.Name))
		if !field.Secret || value != "" {
			next.Values[field.Name] = value
		}
	}
	if strings.TrimRight(next.Values["WEKNORA_BASE_URL"], "/") != strings.TrimRight(m.settings.Values["WEKNORA_BASE_URL"], "/") &&
		m.settings.Values["WEKNORA_API_KEY"] != "" && strings.TrimSpace(form.Get("WEKNORA_API_KEY")) == "" {
		return next, config{}, "更改 WeKnora 地址时，请重新输入该地址对应的 API Key。"
	}
	cfg, err := m.validated(next)
	if err != nil {
		return next, config{}, settingsError(err)
	}
	return next, cfg, ""
}

// update validates and commits a web form before switching the running workers to it.
func (m *managed) update(form url.Values) (map[string]string, string, int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	next, cfg, message := m.formConfig(form)
	if message != "" {
		return next.Values, message, http.StatusBadRequest
	}
	var err error
	// Keep prior conversations out of a newly selected customer, backend identity, or knowledge scope.
	if m.active != nil && !sameScope(m.active.cfg, cfg) {
		next.Generation++
		cfg, err = m.validated(next)
		if err != nil {
			return next.Values, settingsError(err), http.StatusBadRequest
		}
	}
	reuse := m.active != nil && cfg.dataPath == m.active.cfg.dataPath
	var db *store
	if reuse {
		db = m.active.db
	} else {
		db, err = openStore(cfg.dataPath, cfg.corpID+"/"+cfg.account, time.Now())
		if err != nil {
			log.Printf("wechat-kf setup journal: %v", err)
			return next.Values, "无法打开消息记录，请查看服务日志。", http.StatusInternalServerError
		}
	}
	if err := writeSettings(m.filePath, next); err != nil {
		if !reuse {
			db.Close()
			if m.active != nil {
				os.Remove(cfg.dataPath)
			}
		}
		log.Printf("wechat-kf save settings: %v", err)
		return next.Values, "配置保存失败，请查看服务日志。", http.StatusInternalServerError
	}
	if m.active != nil {
		m.stopWorkers()
		if !reuse {
			m.active.db.Close()
		}
	}
	m.settings, m.active = next, newBridge(cfg, db, wechatAPI)
	m.stopWorkers = startWorkers(m.ctx, m.active)
	return nil, "", http.StatusSeeOther
}

// sameScope reports whether reusing customer sessions and pending replies is safe.
func sameScope(a, b config) bool {
	aKB, bKB := slices.Clone(a.kbIDs), slices.Clone(b.kbIDs)
	slices.Sort(aKB)
	slices.Sort(bKB)
	return a.corpID == b.corpID && a.account == b.account && a.apiKey == b.apiKey &&
		strings.TrimRight(a.baseURL, "/") == strings.TrimRight(b.baseURL, "/") && slices.Equal(aKB, bKB)
}

// writeSettings replaces the private settings file atomically after its contents are flushed.
func writeSettings(path string, settings savedSettings) error {
	file, err := os.CreateTemp(filepath.Dir(path), ".wechat-kf-settings-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	defer file.Close()
	if err := json.NewEncoder(file).Encode(settings); err != nil {
		return err
	}
	if err := file.Sync(); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(file.Name(), path)
}

// close releases the active workers and journal, including when shutdown follows an incomplete setup.
func (m *managed) close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.active != nil {
		m.stopWorkers()
		m.active.db.Close()
		m.active = nil
	}
}

// callbackRoutes keeps the setup form off the ingress used by WeChat.
func (m *managed) callbackRoutes() http.Handler {
	routes := http.NewServeMux()
	routes.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	routes.HandleFunc("GET /callback", m.forwardCallback)
	routes.HandleFunc("POST /callback", m.forwardCallback)
	return routes
}

// forwardCallback keeps the current journal open until any in-flight callback has been acknowledged.
func (m *managed) forwardCallback(w http.ResponseWriter, r *http.Request) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.active == nil {
		http.Error(w, "customer service is awaiting configuration", http.StatusServiceUnavailable)
		return
	}
	m.active.handleCallback(w, r)
}
