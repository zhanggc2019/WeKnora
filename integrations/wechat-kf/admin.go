package main

import (
	"crypto/subtle"
	_ "embed"
	"html/template"
	"net"
	"net/http"
	"strings"
)

type adminField struct {
	Name, Label, Hint, Type string
	Secret                  bool
}

var adminFields = []adminField{
	{Name: "WECHAT_KF_CORP_ID", Label: "企业 ID", Hint: "ww…", Type: "text"},
	{Name: "WECHAT_KF_OPEN_KFID", Label: "客服账号 ID", Hint: "wk…", Type: "text"},
	{Name: "WECHAT_KF_SECRET", Label: "自建应用 Secret", Type: "password", Secret: true},
	{Name: "WECHAT_KF_CALLBACK_TOKEN", Label: "回调 Token", Type: "password", Secret: true},
	{Name: "WECHAT_KF_ENCODING_AES_KEY", Label: "回调 EncodingAESKey", Hint: "43 个字符", Type: "password", Secret: true},
	{Name: "WEKNORA_BASE_URL", Label: "WeKnora 地址", Hint: "http://app:8080", Type: "url"},
	{Name: "WEKNORA_API_KEY", Label: "WeKnora API Key", Type: "password", Secret: true},
	{Name: "WEKNORA_KNOWLEDGE_BASE_IDS", Label: "对外知识库 ID", Hint: "多个 ID 用英文逗号分隔", Type: "text"},
}

type adminFieldView struct {
	adminField
	Value, Placeholder string
	Required           bool
}

type adminPage struct {
	CSRF, Error string
	Active      bool
	Saved       bool
	WeChat      []adminFieldView
	WeKnora     []adminFieldView
}

//go:embed admin.html
var adminHTML string

var adminTemplate = template.Must(template.New("admin").Parse(adminHTML))

// adminRoutes limits the settings surface to the local browser and a signed form submission.
func (m *managed) adminRoutes() http.Handler {
	routes := http.NewServeMux()
	routes.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		m.renderAdmin(w, nil, "", http.StatusOK, r.URL.Query().Get("saved") == "1")
	})
	routes.HandleFunc("POST /{$}", m.saveAdmin)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if m.authURL != "" {
			if r.URL.Path == "/settings" || r.URL.Path == "/test" || r.URL.Path == "/accounts" {
				m.serveFrontendSettings(w, r)
			} else {
				http.NotFound(w, r)
			}
			return
		}
		host, _, err := net.SplitHostPort(r.Host)
		if err != nil {
			host = r.Host
		}
		switch strings.ToLower(host) {
		case "localhost", "127.0.0.1", "::1", "[::1]":
		default:
			http.Error(w, "local configuration only", http.StatusForbidden)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		routes.ServeHTTP(w, r)
	})
}

// saveAdmin checks the browser origin and form token before accepting any settings change.
func (m *managed) saveAdmin(w http.ResponseWriter, r *http.Request) {
	origin := r.Header.Get("Origin")
	if origin != "" && origin != "http://"+r.Host {
		http.Error(w, "invalid form origin", http.StatusForbidden)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, 16<<10)
	if err := r.ParseForm(); err != nil {
		http.Error(w, "invalid settings form", http.StatusBadRequest)
		return
	}
	if subtle.ConstantTimeCompare([]byte(r.PostForm.Get("csrf")), []byte(m.csrf)) != 1 {
		http.Error(w, "invalid form token", http.StatusForbidden)
		return
	}
	values, message, status := m.update(r.PostForm)
	if status != http.StatusSeeOther {
		m.renderAdmin(w, values, message, status, false)
		return
	}
	http.Redirect(w, r, "/?saved=1", http.StatusSeeOther)
}

// renderAdmin returns only non-secret configuration values and indicates which secret fields can be kept.
func (m *managed) renderAdmin(w http.ResponseWriter, submitted map[string]string, message string, status int, saved bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	page := adminPage{CSRF: m.csrf, Error: message, Active: m.active != nil, Saved: saved && m.active != nil}
	for _, field := range adminFields {
		view := adminFieldView{adminField: field, Placeholder: field.Hint, Required: true}
		if field.Secret {
			if m.settings.Values[field.Name] != "" {
				view.Placeholder, view.Required = "已保存，留空沿用", false
			}
		} else if submitted != nil {
			view.Value = submitted[field.Name]
		} else {
			view.Value = m.settings.Values[field.Name]
		}
		if strings.HasPrefix(field.Name, "WECHAT_KF_") {
			page.WeChat = append(page.WeChat, view)
		} else {
			page.WeKnora = append(page.WeKnora, view)
		}
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(status)
	adminTemplate.Execute(w, page)
}

// settingsError gives the operator field-level feedback without including credential values.
func settingsError(err error) string {
	for _, field := range adminFields {
		if strings.HasPrefix(err.Error(), field.Name+" ") && strings.HasSuffix(err.Error(), "is required") {
			return "请填写「" + field.Label + "」。"
		}
	}
	switch {
	case strings.HasPrefix(err.Error(), "WECHAT_KF_ENCODING_AES_KEY "):
		return "回调 EncodingAESKey 必须是企业微信提供的 43 字符密钥。"
	case strings.HasPrefix(err.Error(), "WEKNORA_BASE_URL "):
		return "WeKnora 地址需以 http:// 或 https:// 开头，并去掉账号、密码及查询参数。"
	case strings.HasPrefix(err.Error(), "WEKNORA_KNOWLEDGE_BASE_IDS "):
		return "对外知识库 ID 之间使用英文逗号，末尾请勿添加逗号。"
	default:
		return "请检查配置后重试。"
	}
}
