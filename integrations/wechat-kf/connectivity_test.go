package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

// TestCheckConnections verifies account management rights and the API key capabilities independently.
func TestCheckConnections(t *testing.T) {
	for _, tc := range []struct {
		name           string
		manage         bool
		knowledgeAllow bool
	}{
		{"both available", true, true},
		{"account lacks API management", false, true},
		{"knowledge base not in scope", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig()
			vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/cgi-bin/gettoken":
					fmt.Fprint(w, `{"errcode":0,"access_token":"fixture-access","expires_in":7200}`)
				case "/cgi-bin/kf/account/list":
					if r.Method != http.MethodPost || r.URL.Query().Get("access_token") != "fixture-access" {
						t.Error("invalid WeChat account list request")
					}
					var page struct{ Offset, Limit int }
					decodeFixture(t, r, &page)
					if page.Offset == 0 {
						accounts := make([]map[string]string, page.Limit)
						for i := range accounts {
							accounts[i] = map[string]string{"open_kfid": "other"}
						}
						json.NewEncoder(w).Encode(map[string]any{"errcode": 0, "account_list": accounts})
						return
					}
					if page.Offset != page.Limit || page.Limit <= 0 {
						t.Error("account list did not advance by one page")
					}
					fmt.Fprintf(w, `{"errcode":0,"account_list":[{"open_kfid":"%s","manage_privilege":%v}]}`, cfg.account, tc.manage)
				default:
					t.Errorf("connectivity check attempted an unexpected WeChat action: %s", r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer vendor.Close()
			weknora := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.Header.Get("X-API-Key") != cfg.apiKey {
					t.Error("invalid WeKnora capability probe")
				}
				switch r.URL.Path {
				case "/api/v1/sessions":
					fmt.Fprint(w, `{"success":true,"data":[]}`)
				case "/api/v1/knowledge-bases/public-kb":
					if !tc.knowledgeAllow {
						w.WriteHeader(http.StatusForbidden)
						return
					}
					fmt.Fprint(w, `{"success":true,"data":{"id":"public-kb"}}`)
				default:
					t.Errorf("connectivity check accessed an unexpected WeKnora URL: %s", r.URL.Path)
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer weknora.Close()
			cfg.baseURL = weknora.URL
			result := checkConnections(context.Background(), cfg, vendor.URL)
			if result.WeChat.OK != tc.manage || result.WeKnora.OK != tc.knowledgeAllow {
				t.Fatalf("unexpected connectivity result: %+v", result)
			}
			if !tc.manage && !strings.Contains(result.WeChat.Message, "管理权限") || !tc.knowledgeAllow && !strings.Contains(result.WeKnora.Message, "知识库") {
				t.Fatalf("failure message does not describe the missing permission: %+v", result)
			}
		})
	}
}

// TestListManagedWeChatAccounts verifies that pagination only exposes selectable accounts.
func TestListManagedWeChatAccounts(t *testing.T) {
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/cgi-bin/gettoken" {
			fmt.Fprint(w, `{"errcode":0,"access_token":"fixture-access","expires_in":7200}`)
			return
		}
		if r.URL.Path != "/cgi-bin/kf/account/list" || r.Method != http.MethodPost {
			t.Error("unexpected account lookup request")
			http.NotFound(w, r)
			return
		}
		var request struct{ Offset, Limit int }
		decodeFixture(t, r, &request)
		if request.Offset == 0 {
			json.NewEncoder(w).Encode(map[string]any{"errcode": 0, "account_list": make([]wechatAccount, request.Limit)})
			return
		}
		if request.Offset != request.Limit {
			t.Error("account lookup did not advance by one page")
			http.NotFound(w, r)
			return
		}
		fmt.Fprint(w, `{"errcode":0,"account_list":[{"open_kfid":"wk-allowed","name":"Support","manage_privilege":true},{"open_kfid":"wk-denied","manage_privilege":false}]}`)
	}))
	defer vendor.Close()
	accounts, err := listManagedWeChatAccounts(context.Background(), newVendorClient(testConfig(), vendor.URL))
	if err != nil || len(accounts) != 1 || accounts[0].ID != "wk-allowed" || accounts[0].Name != "Support" {
		t.Fatalf("unexpected account list: %+v, %v", accounts, err)
	}
}

// TestConnectionEndpointRejectsUnauthenticatedAndIncompleteTests guards the read-only diagnostics boundary.
func TestConnectionEndpointRejectsUnauthenticatedAndIncompleteTests(t *testing.T) {
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, `{"success":true,"data":{"user":{"is_system_admin":true}}}`)
	}))
	defer auth.Close()
	env := map[string]string{"WECHAT_KF_DATA_PATH": filepath.Join(t.TempDir(), "bridge.db"), "WECHAT_KF_AUTH_URL": auth.URL}
	m, err := newManaged(context.Background(), func(key string) string { return env[key] })
	if err != nil {
		t.Fatal(err)
	}
	defer m.close()
	for _, tc := range []struct {
		path   string
		token  string
		status int
	}{{"/test", "", 401}, {"/test", "Bearer fixture-admin", 400}, {"/accounts", "", 401}, {"/accounts", "Bearer fixture-admin", 400}} {
		r := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(`{}`))
		r.Header.Set("Authorization", tc.token)
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		m.adminRoutes().ServeHTTP(w, r)
		if w.Code != tc.status {
			t.Fatalf("%s returned %d, expected %d", tc.path, w.Code, tc.status)
		}
	}
}
