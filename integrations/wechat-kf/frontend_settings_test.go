package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

// TestFrontendSettings authorizes WeKnora system admins and masks secrets on both JSON responses.
func TestFrontendSettings(t *testing.T) {
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/auth/me" || r.Method != http.MethodGet || r.Header.Get("X-API-Key") != "" {
			t.Error("unexpected WeKnora authorization request")
		}
		switch r.Header.Get("Authorization") {
		case "Bearer admin-token":
			fmt.Fprint(w, `{"success":true,"data":{"user":{"is_system_admin":true}}}`)
		case "Bearer member-token":
			fmt.Fprint(w, `{"success":true,"data":{"user":{"is_system_admin":false}}}`)
		default:
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer auth.Close()
	env := map[string]string{
		"WECHAT_KF_DATA_PATH": filepath.Join(t.TempDir(), "bridge.db"),
		"WECHAT_KF_AUTH_URL":  auth.URL + "/api/v1/auth/me",
	}
	m, err := newManaged(context.Background(), func(key string) string { return env[key] })
	if err != nil {
		t.Fatal(err)
	}
	defer m.close()
	routes := m.adminRoutes()
	if got := adminRequest(routes, http.MethodGet, "http://localhost:8093/", nil, ""); got.Code != 404 {
		t.Fatalf("integrated deployment exposes the standalone settings page: HTTP %d", got.Code)
	}
	fixture := testConfig()
	fixture.callbackKey = make([]byte, 32)
	values := make(map[string]string)
	for key, val := range adminFixture(fixture) {
		values[key] = val[0]
	}
	// WeCom can set the unused bits in the final Base64 character.
	values["WECHAT_KF_ENCODING_AES_KEY"] = strings.Repeat("A", 42) + "B"
	for _, tc := range []struct {
		name, method, token string
		status              int
	}{
		{"anonymous read", http.MethodGet, "", 401},
		{"API key cannot act as admin", http.MethodPut, "fake-weknora-key", 401},
		{"expired login", http.MethodGet, "Bearer expired-token", 401},
		{"member write", http.MethodPut, "Bearer member-token", 403},
		{"system admin write", http.MethodPut, "Bearer admin-token", 200},
		{"system admin read", http.MethodGet, "Bearer admin-token", 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			response := settingsRequest(t, routes, tc.method, tc.token, values)
			if response.Code != tc.status {
				t.Fatalf("settings returned %d: %s", response.Code, response.Body)
			}
			if response.Code == 200 {
				body := response.Body.String()
				for _, secret := range []string{fixture.apiKey, fixture.secret, fixture.callbackToken, values["WECHAT_KF_ENCODING_AES_KEY"]} {
					if strings.Contains(body, secret) {
						t.Fatal("credential leaked in settings JSON")
					}
				}
				if !strings.Contains(body, `"configured":true`) || !strings.Contains(body, `"WEKNORA_API_KEY":true`) || !strings.Contains(body, fixture.account) {
					t.Fatalf("incorrect settings state: %s", body)
				}
			}
		})
	}
	if got := settingsRequest(t, m.callbackRoutes(), http.MethodGet, "Bearer admin-token", nil); got.Code != 404 {
		t.Fatalf("public callback listener exposes settings: HTTP %d", got.Code)
	}
	const echo = "verify saved callback key"
	if got := callback(t, m.callbackRoutes(), fixture, http.MethodGet, echo, false); got.Code != http.StatusOK || got.Body.String() != echo {
		t.Fatalf("saved key failed the callback challenge: HTTP %d", got.Code)
	}
}

// settingsRequest calls the JSON interface through the internal reverse-proxy hostname.
func settingsRequest(t *testing.T, h http.Handler, method, token string, settings map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	data, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(method, "http://wechat-kf:8093/settings", bytes.NewReader(data))
	request.Header.Set("Authorization", token)
	request.Header.Set("X-API-Key", "ignored-key")
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	h.ServeHTTP(response, request)
	return response
}
