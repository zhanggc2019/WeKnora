package main

import (
	"context"
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
)

// TestAdminSetup verifies first-time setup, credential protection and persistence across restarts.
func TestAdminSetup(t *testing.T) {
	statePath := filepath.Join(t.TempDir(), "bridge.db")
	env := map[string]string{"WECHAT_KF_DATA_PATH": statePath, "WEKNORA_BASE_URL": "http://app:8080"}
	getenv := func(key string) string { return env[key] }
	m, err := newManaged(context.Background(), getenv)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.close)
	admin, public := m.adminRoutes(), m.callbackRoutes()
	page := adminRequest(admin, http.MethodGet, "http://localhost:8093/", nil, "")
	if page.Code != 200 || !strings.Contains(page.Body.String(), "微信客服配置") || !strings.Contains(page.Body.String(), "待配置") {
		t.Fatalf("expected setup page, got HTTP %d", page.Code)
	}
	if got := adminRequest(public, http.MethodGet, "http://localhost:8092/", nil, ""); got.Code != 404 {
		t.Fatalf("callback port exposes admin page: %d", got.Code)
	}
	if got := adminRequest(public, http.MethodGet, "http://localhost:8092/callback", nil, ""); got.Code != 503 {
		t.Fatalf("unconfigured callback returned HTTP %d", got.Code)
	}
	if got := adminRequest(admin, http.MethodGet, "http://attacker.example:8093/", nil, ""); got.Code != 403 {
		t.Fatalf("unexpected host returned HTTP %d", got.Code)
	}
	cfg := testConfig()
	form := adminFixture(cfg)
	if got := adminRequest(admin, http.MethodPost, "http://localhost:8093/", form, ""); got.Code != 403 {
		t.Fatalf("unsigned form returned HTTP %d", got.Code)
	}
	form.Set("csrf", m.csrf)
	if got := adminRequest(admin, http.MethodPost, "http://localhost:8093/", form, "http://example.test"); got.Code != 403 {
		t.Fatalf("cross-origin form returned HTTP %d", got.Code)
	}
	form.Set("WECHAT_KF_ENCODING_AES_KEY", "invalid")
	if got := adminRequest(admin, http.MethodPost, "http://localhost:8093/", form, "http://localhost:8093"); got.Code != 400 || strings.Contains(got.Body.String(), cfg.secret) {
		t.Fatalf("invalid settings returned HTTP %d or exposed a secret", got.Code)
	}
	form.Set("WECHAT_KF_ENCODING_AES_KEY", base64.RawStdEncoding.EncodeToString(cfg.callbackKey))
	if got := adminRequest(admin, http.MethodPost, "http://localhost:8093/", form, "http://localhost:8093"); got.Code != 303 {
		t.Fatalf("valid settings returned HTTP %d", got.Code)
	}
	page = adminRequest(admin, http.MethodGet, "http://localhost:8093/?saved=1", nil, "")
	if !strings.Contains(page.Body.String(), "配置已保存") || !strings.Contains(page.Body.String(), cfg.account) {
		t.Fatalf("saved state not displayed: HTTP %d", page.Code)
	}
	for _, secret := range []string{cfg.secret, cfg.callbackToken, cfg.apiKey, form.Get("WECHAT_KF_ENCODING_AES_KEY")} {
		if strings.Contains(page.Body.String(), secret) {
			t.Fatal("saved credential was rendered in the page")
		}
	}
	if got := callback(t, public, cfg, http.MethodGet, "active", false); got.Code != 200 || got.Body.String() != "active" {
		t.Fatalf("saved settings did not activate callback: HTTP %d", got.Code)
	}
	m.close()
	restarted, err := newManaged(context.Background(), getenv)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(restarted.close)
	if got := callback(t, restarted.callbackRoutes(), cfg, http.MethodGet, "persisted", false); got.Code != 200 || got.Body.String() != "persisted" {
		t.Fatalf("settings not retained after restart: HTTP %d", got.Code)
	}
}

// TestAdminEdit retains write-only credentials on safe edits and isolates customer sessions when scope changes.
func TestAdminEdit(t *testing.T) {
	m, err := newManaged(context.Background(), func(key string) string {
		if key == "WECHAT_KF_DATA_PATH" {
			return filepath.Join(t.TempDir(), "bridge.db")
		}
		return ""
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.close)
	cfg := testConfig()
	form := adminFixture(cfg)
	form.Set("csrf", m.csrf)
	admin := m.adminRoutes()
	location := "http://127.0.0.1:8093/"
	if got := adminRequest(admin, http.MethodPost, location, form, ""); got.Code != 303 {
		t.Fatalf("first save returned %d", got.Code)
	}
	for _, key := range []string{"WECHAT_KF_SECRET", "WECHAT_KF_CALLBACK_TOKEN", "WECHAT_KF_ENCODING_AES_KEY", "WEKNORA_API_KEY"} {
		form.Set(key, "")
	}
	form.Set("WEKNORA_BASE_URL", "http://other.test")
	if got := adminRequest(admin, http.MethodPost, location, form, ""); got.Code != 400 {
		t.Fatalf("moved existing API key to another server: HTTP %d", got.Code)
	}
	form.Set("WEKNORA_BASE_URL", "http://app:8080")
	if err := m.active.db.saveSession("alice", "previous-scope"); err != nil {
		t.Fatal(err)
	}
	form.Set("WEKNORA_KNOWLEDGE_BASE_IDS", "another-public-kb")
	if got := adminRequest(admin, http.MethodPost, location, form, ""); got.Code != 303 {
		t.Fatalf("scope update returned %d", got.Code)
	}
	if session, err := m.active.db.sessionFor("alice"); err != nil || session != "" {
		t.Fatalf("new scope inherited prior conversation: %q, %v", session, err)
	}
	if got := callback(t, m.callbackRoutes(), cfg, http.MethodGet, "secret-retained", false); got.Code != 200 {
		t.Fatalf("empty fields did not retain callback settings: HTTP %d", got.Code)
	}
}

// adminFixture returns a valid first-time form for an isolated test account.
func adminFixture(cfg config) url.Values {
	return url.Values{
		"WECHAT_KF_CORP_ID": {cfg.corpID}, "WECHAT_KF_OPEN_KFID": {cfg.account},
		"WECHAT_KF_SECRET": {cfg.secret}, "WECHAT_KF_CALLBACK_TOKEN": {cfg.callbackToken},
		"WECHAT_KF_ENCODING_AES_KEY": {base64.RawStdEncoding.EncodeToString(cfg.callbackKey)},
		"WEKNORA_BASE_URL":           {"http://app:8080"}, "WEKNORA_API_KEY": {cfg.apiKey},
		"WEKNORA_KNOWLEDGE_BASE_IDS": {strings.Join(cfg.kbIDs, ",")},
	}
}

// adminRequest drives the local administration or public callback HTTP handler.
func adminRequest(handler http.Handler, method, address string, form url.Values, origin string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(method, address, strings.NewReader(form.Encode()))
	if form != nil {
		request.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	}
	if origin != "" {
		request.Header.Set("Origin", origin)
	}
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, request)
	return response
}
