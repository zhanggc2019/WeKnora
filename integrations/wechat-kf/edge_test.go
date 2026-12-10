package main

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// TestConfig rejects missing credentials, unsafe URLs and an empty public knowledge scope.
func TestConfig(t *testing.T) {
	fixture := testConfig()
	values := map[string]string{
		"WECHAT_KF_CORP_ID":          fixture.corpID,
		"WECHAT_KF_OPEN_KFID":        fixture.account,
		"WECHAT_KF_SECRET":           fixture.secret,
		"WECHAT_KF_CALLBACK_TOKEN":   fixture.callbackToken,
		"WECHAT_KF_ENCODING_AES_KEY": base64.RawStdEncoding.EncodeToString(fixture.callbackKey),
		"WEKNORA_BASE_URL":           "http://app:8080",
		"WEKNORA_API_KEY":            fixture.apiKey,
		"WEKNORA_KNOWLEDGE_BASE_IDS": "kb-one, kb-two",
	}
	get := func(key string) string { return values[key] }
	cfg, err := readConfig(get)
	if err != nil || len(cfg.kbIDs) != 2 || cfg.kbIDs[1] != "kb-two" || cfg.listen != "127.0.0.1:8092" || cfg.dataPath == "" {
		t.Fatalf("valid configuration: %+v %v", cfg, err)
	}
	for _, tc := range []struct{ name, value string }{
		{"WEKNORA_API_KEY", ""}, {"WECHAT_KF_ENCODING_AES_KEY", "invalid"},
		{"WEKNORA_BASE_URL", "file:///wrong"}, {"WEKNORA_KNOWLEDGE_BASE_IDS", "kb-one,"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := values[tc.name]
			values[tc.name] = tc.value
			defer func() { values[tc.name] = original }()
			if _, err := readConfig(get); err == nil || !strings.Contains(err.Error(), tc.name) {
				t.Fatalf("expected validation for %s, got %v", tc.name, err)
			}
		})
	}
}

// TestVendorRefresh checks that an expired token is refreshed and the original call is retried.
func TestVendorRefresh(t *testing.T) {
	var tokenNumber, calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/cgi-bin/gettoken" {
			fmt.Fprintf(w, `{"errcode":0,"access_token":"token%d","expires_in":7200}`, tokenNumber.Add(1))
			return
		}
		calls.Add(1)
		switch r.URL.Query().Get("access_token") {
		case "token1":
			fmt.Fprint(w, `{"errcode":42001}`)
		case "token2":
			fmt.Fprint(w, `{"errcode":0,"next_cursor":"advanced"}`)
		default:
			t.Error("unexpected token")
			w.WriteHeader(401)
		}
	}))
	defer server.Close()
	v := vendorClient{baseURL: server.URL, http: server.Client()}
	var page syncPage
	if err := v.call(context.Background(), "/cgi-bin/kf/sync_msg", syncRequest{}, &page); err != nil || page.NextCursor != "advanced" || tokenNumber.Load() != 2 || calls.Load() != 2 {
		t.Fatalf("token refresh: page=%+v tokens=%d calls=%d err=%v", page, tokenNumber.Load(), calls.Load(), err)
	}
	if got := (&vendorError{code: 42001}).Error(); !strings.Contains(got, "42001") {
		t.Fatalf("missing platform error code: %s", got)
	}
}

// TestAnswerRejections covers incomplete or unsuccessful QA and references outside the configured KB.
func TestAnswerRejections(t *testing.T) {
	for _, tc := range []struct {
		name, body, want string
		status           int
	}{
		{"wrong knowledge base", "data: {\"response_type\":\"references\",\"knowledge_references\":[{\"knowledge_base_id\":\"private\"}]}\n\ndata: {\"response_type\":\"answer\",\"content\":\"private answer\"}\n\ndata: {\"response_type\":\"complete\",\"done\":true}\n\n", noKnowledgeReply, 200},
		{"incomplete stream", "data: {\"response_type\":\"answer\",\"content\":\"partial\"}\n\n", "", 200},
		{"stream error", "data: {\"response_type\":\"error\",\"content\":\"model failed\",\"done\":true}\n\n", "", 200},
		{"legacy output-limit notice", fmt.Sprintf("data: {\"response_type\":\"answer\",\"content\":%q}\n\ndata: {\"response_type\":\"complete\",\"done\":true}\n\n", outputLimitNotice), answerTooLongReply, 200},
		{"empty truncated answer", "data: {\"response_type\":\"answer\",\"data\":{\"truncated\":true}}\n\ndata: {\"response_type\":\"complete\",\"done\":true}\n\n", answerTooLongReply, 200},
		{"grounded partial answer", "data: {\"response_type\":\"references\",\"knowledge_references\":[{\"knowledge_base_id\":\"public-kb\"}]}\n\ndata: {\"response_type\":\"answer\",\"content\":\"有资料的答复。\",\"data\":{\"truncated\":true}}\n\ndata: {\"response_type\":\"complete\",\"done\":true}\n\n", "有资料的答复。" + partialAnswerNote, 200},
		{"deleted session", "{}", "", 404},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig()
			db := testStore(t, cfg)
			if err := db.saveSession("alice", "existing"); err != nil {
				t.Fatal(err)
			}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()
			cfg.baseURL = server.URL
			answer, err := newBridge(cfg, db, server.URL).answer(context.Background(), "alice", "question")
			if answer != tc.want || (err != nil) != (tc.want == "") {
				t.Fatalf("answer=%q err=%v", answer, err)
			}
			if tc.status == 404 {
				if sessionID, err := db.sessionFor("alice"); sessionID != "" || err != nil {
					t.Fatalf("deleted session retained: %q %v", sessionID, err)
				}
			}
		})
	}
}

// TestSyncPreservesNewCallback verifies that an older in-flight response cannot discard a later wake-up.
func TestSyncPreservesNewCallback(t *testing.T) {
	cfg := testConfig()
	db := testStore(t, cfg)
	now := time.Now().Unix()
	for _, event := range []struct {
		token string
		at    int64
	}{{"old", now - 1}, {"new", now}, {"out-of-order", now - 2}} {
		if err := db.recordCallback(event.token, event.at); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.commitPage(cfg.account, "old", syncPage{NextCursor: "advanced"}); err != nil {
		t.Fatal(err)
	}
	if cursor, pending, err := db.syncState(); cursor != "advanced" || pending != "new" || err != nil {
		t.Fatalf("lost newer event: %q %q %v", cursor, pending, err)
	}
}

// TestServerLifecycle exercises the running HTTP service and graceful worker shutdown.
func TestServerLifecycle(t *testing.T) {
	probe, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg := testConfig()
	cfg.listen = probe.Addr().String()
	probe.Close()
	cfg.dataPath = filepath.Join(t.TempDir(), "bridge.db")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- run(ctx, cfg) }()
	client := &http.Client{Timeout: 300 * time.Millisecond}
	deadline := time.Now().Add(3 * time.Second)
	for {
		resp, err := client.Get("http://" + cfg.listen + "/healthz")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Fatalf("health returned %d", resp.StatusCode)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("server did not become healthy")
		}
		time.Sleep(20 * time.Millisecond)
	}
	cancel()
	select {
	case err := <-done:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("server did not shut down")
	}
}
