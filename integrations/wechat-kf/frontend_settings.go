package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"net/http"
	"net/url"
	"strings"
	"time"
)

var frontendAuthClient = &http.Client{
	Timeout: 3 * time.Second,
	CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	},
}

type frontendSettings struct {
	Configured bool              `json:"configured"`
	Values     map[string]string `json:"values"`
	Secrets    map[string]bool   `json:"secrets"`
}

// authorizeFrontendSettings verifies the WeKnora login and platform-wide administrator role.
func (m *managed) authorizeFrontendSettings(r *http.Request) int {
	scheme, token, found := strings.Cut(r.Header.Get("Authorization"), " ")
	if !found || !strings.EqualFold(scheme, "Bearer") || strings.TrimSpace(token) == "" {
		return http.StatusUnauthorized
	}
	request, err := http.NewRequestWithContext(r.Context(), http.MethodGet, m.authURL, nil)
	if err != nil {
		return http.StatusBadGateway
	}
	request.Header.Set("Authorization", "Bearer "+token)
	response, err := frontendAuthClient.Do(request)
	if err != nil {
		return http.StatusBadGateway
	}
	defer response.Body.Close()
	switch response.StatusCode {
	case http.StatusUnauthorized, http.StatusForbidden:
		return response.StatusCode
	case http.StatusOK:
	default:
		return http.StatusBadGateway
	}
	var identity struct {
		Success bool `json:"success"`
		Data    struct {
			User struct {
				IsSystemAdmin bool `json:"is_system_admin"`
			} `json:"user"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&identity); err != nil {
		return http.StatusBadGateway
	}
	if !identity.Success || !identity.Data.User.IsSystemAdmin {
		return http.StatusForbidden
	}
	return http.StatusOK
}

// serveFrontendSettings shares the saved settings with the signed-in WeKnora UI.
func (m *managed) serveFrontendSettings(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	postOnly := r.URL.Path == "/test" || r.URL.Path == "/accounts"
	if postOnly && r.Method != http.MethodPost || !postOnly && r.Method != http.MethodGet && r.Method != http.MethodPut {
		allow := "GET, PUT"
		if postOnly {
			allow = "POST"
		}
		w.Header().Set("Allow", allow)
		writeFrontendError(w, http.StatusMethodNotAllowed, "Method not allowed")
		return
	}
	if status := m.authorizeFrontendSettings(r); status != http.StatusOK {
		writeFrontendError(w, status, http.StatusText(status))
		return
	}
	if r.Method != http.MethodGet {
		mediaType, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
		var fields map[string]string
		if mediaType != "application/json" || json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&fields) != nil || fields == nil {
			writeFrontendError(w, http.StatusBadRequest, "Invalid settings request")
			return
		}
		form := make(url.Values, len(fields))
		for name, value := range fields {
			form.Set(name, value)
		}
		if r.URL.Path == "/accounts" {
			m.serveFrontendAccounts(w, r, form)
			return
		}
		if r.URL.Path == "/test" {
			m.mu.RLock()
			_, cfg, message := m.formConfig(form)
			m.mu.RUnlock()
			if message != "" {
				writeFrontendError(w, http.StatusBadRequest, message)
				return
			}
			writeFrontendResult(w, checkConnections(r.Context(), cfg, wechatAPI))
			return
		}
		if _, message, status := m.update(form); status != http.StatusSeeOther {
			writeFrontendError(w, status, message)
			return
		}
	}
	m.mu.RLock()
	state := frontendSettings{Configured: m.active != nil, Values: make(map[string]string), Secrets: make(map[string]bool)}
	for _, field := range adminFields {
		value := m.settings.Values[field.Name]
		if field.Secret {
			state.Secrets[field.Name] = value != ""
		} else {
			state.Values[field.Name] = value
		}
	}
	m.mu.RUnlock()
	writeFrontendResult(w, state)
}

// serveFrontendAccounts uses only the app credentials and leaves saved settings untouched.
func (m *managed) serveFrontendAccounts(w http.ResponseWriter, r *http.Request, form url.Values) {
	corpID := strings.TrimSpace(form.Get("WECHAT_KF_CORP_ID"))
	secret := strings.TrimSpace(form.Get("WECHAT_KF_SECRET"))
	if secret == "" {
		m.mu.RLock()
		if corpID == m.settings.Values["WECHAT_KF_CORP_ID"] {
			secret = m.settings.Values["WECHAT_KF_SECRET"]
		}
		m.mu.RUnlock()
	}
	if corpID == "" || secret == "" {
		writeFrontendError(w, http.StatusBadRequest, "请先填写企业 ID 和自建应用 Secret。")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
	defer cancel()
	accounts, err := listManagedWeChatAccounts(ctx, newVendorClient(config{corpID: corpID, secret: secret}, wechatAPI))
	if err != nil {
		writeFrontendError(w, http.StatusBadGateway, fmt.Sprintf("无法读取微信客服账号。请检查企业 ID、自建应用 Secret 和应用授权（%v）。", err))
		return
	}
	writeFrontendResult(w, accounts)
}

// writeFrontendResult emits data in the common WeKnora response envelope.
func writeFrontendResult(w http.ResponseWriter, data any) {
	json.NewEncoder(w).Encode(struct {
		Success bool `json:"success"`
		Data    any  `json:"data"`
	}{true, data})
}

// writeFrontendError matches the WeKnora JSON error envelope without forwarding identity data.
func writeFrontendError(w http.ResponseWriter, status int, message string) {
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(struct {
		Success bool   `json:"success"`
		Message string `json:"message"`
	}{false, message})
}
