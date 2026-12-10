package main

import (
	"bytes"
	"context"
	"crypto/aes"
	"crypto/cipher"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

// TestCallback verifies the WeChat challenge and acknowledges only authenticated messages.
func TestCallback(t *testing.T) {
	cfg := testConfig()
	db := testStore(t, cfg)
	h := (&bridge{cfg: cfg, db: db}).routes()
	if response := callback(t, h, cfg, http.MethodGet, "challenge-123", false); response.Code != 200 || response.Body.String() != "challenge-123" {
		t.Fatalf("challenge: %d %q", response.Code, response.Body)
	}
	if response := callback(t, h, cfg, http.MethodPost, eventXML(cfg, "sync-token"), true); response.Code != 403 {
		t.Fatalf("invalid signature returned %d", response.Code)
	}
	wrongCorp := cfg
	wrongCorp.corpID = "another-corp"
	if response := callback(t, h, wrongCorp, http.MethodPost, eventXML(cfg, "sync-token"), false); response.Code != 403 {
		t.Fatalf("invalid recipient returned %d", response.Code)
	}
	otherAccount := cfg
	otherAccount.account = "different-account"
	if response := callback(t, h, cfg, http.MethodPost, eventXML(otherAccount, "ignored"), false); response.Code != 200 {
		t.Fatalf("other account returned %d", response.Code)
	}
	if _, pending, err := db.syncState(); err != nil || pending != "" {
		t.Fatalf("unauthorized or unrelated callback persisted: %q, %v", pending, err)
	}
	if response := callback(t, h, cfg, http.MethodPost, eventXML(cfg, "sync-token"), false); response.Code != 200 || response.Body.String() != "success" {
		t.Fatalf("valid event: %d %q", response.Code, response.Body)
	}
	if _, pending, err := db.syncState(); err != nil || pending != "sync-token" {
		t.Fatalf("callback not queued: %q, %v", pending, err)
	}
}

// TestBridgeFlow exercises message pagination, session isolation, grounding, deduplication and delivery retries.
func TestBridgeFlow(t *testing.T) {
	cfg := testConfig()
	ctx := context.Background()
	db := testStore(t, cfg)
	var cursorInputs []string
	var asked []string
	var sent []sendRequest
	var tokens, sessions int
	var sentSuccessful bool
	var calls sync.Mutex
	now := time.Now().Unix()
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Lock()
		defer calls.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path != "/cgi-bin/gettoken" && r.URL.Query().Get("access_token") != "access" {
			t.Error("missing cached access token")
		}
		switch r.URL.Path {
		case "/cgi-bin/gettoken":
			tokens++
			if r.URL.Query().Get("corpid") != cfg.corpID || r.URL.Query().Get("corpsecret") != cfg.secret {
				t.Error("wrong WeChat credentials")
			}
			fmt.Fprint(w, `{"errcode":0,"access_token":"access","expires_in":7200}`)
		case "/cgi-bin/kf/sync_msg":
			var input syncRequest
			decodeFixture(t, r, &input)
			cursorInputs = append(cursorInputs, input.Cursor)
			if input.Account != cfg.account || input.Token != "sync-token" {
				t.Errorf("unexpected sync request: %+v", input)
			}
			switch input.Cursor {
			case "":
				fmt.Fprintf(w, `{"errcode":0,"next_cursor":"page2","has_more":1,"msg_list":[
				{"msgid":"one","open_kfid":"%s","origin":3,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"退款政策？"}},
				{"msgid":"staff","open_kfid":"%s","origin":5,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"ignore"}},
				{"msgid":"old","open_kfid":"%s","origin":3,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"ignore old"}}]}`, cfg.account, now, cfg.account, now, cfg.account, now-3600)
			case "page2":
				fmt.Fprintf(w, `{"errcode":0,"next_cursor":"end","msg_list":[
				{"msgid":"one","open_kfid":"%s","origin":3,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"duplicate"}},
				{"msgid":"two","open_kfid":"%s","origin":3,"external_userid":"bob","send_time":%d,"msgtype":"text","text":{"content":"没有资料的问题"}},
				{"msgid":"three","open_kfid":"%s","origin":3,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"还有呢？"}}]}`, cfg.account, now, cfg.account, now, cfg.account, now)
			default:
				fmt.Fprint(w, `{"errcode":0,"next_cursor":"end","msg_list":[]}`)
			}
		case "/cgi-bin/kf/send_msg":
			var input sendRequest
			decodeFixture(t, r, &input)
			sent = append(sent, input)
			if !sentSuccessful {
				sentSuccessful = true
				fmt.Fprint(w, `{"errcode":-1,"errmsg":"system busy"}`)
				return
			}
			fmt.Fprint(w, `{"errcode":0}`)
		default:
			t.Errorf("unexpected WeChat path: %s", r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	defer vendor.Close()
	qa := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Lock()
		defer calls.Unlock()
		if r.Header.Get("X-API-Key") != cfg.apiKey {
			t.Error("missing WeKnora credentials")
		}
		if r.URL.Path == "/api/v1/sessions" {
			sessions++
			fmt.Fprintf(w, `{"success":true,"data":{"id":"session-%d"}}`, sessions)
			return
		}
		var input struct {
			Query           string   `json:"query"`
			KBs             []string `json:"knowledge_base_ids"`
			ReasoningEffort string   `json:"reasoning_effort"`
		}
		decodeFixture(t, r, &input)
		if len(input.KBs) != 1 || input.KBs[0] != "public-kb" {
			t.Errorf("query is not restricted to public KB: %v", input.KBs)
		}
		question, hasHint := strings.CutSuffix(input.Query, customerAnswerHint)
		if !hasHint || input.ReasoningEffort != "off" {
			t.Error("customer reply should be concise with thinking off")
		}
		asked = append(asked, r.URL.Path+" "+question)
		w.Header().Set("Content-Type", "text/event-stream")
		if question != "没有资料的问题" {
			fmt.Fprint(w, "data: {\"response_type\":\"references\",\"knowledge_references\":[{\"knowledge_base_id\":\"public-kb\"}]}\n\n")
		}
		fmt.Fprint(w, "data: {\"response_type\":\"answer\",\"content\":\"## 退款政策\\n\\n- **七天内**可退款<k\"}\n\n")
		fmt.Fprint(w, "data: {\"response_type\":\"answer\",\"content\":\"b doc=\\\"退款规定.pdf\\\" chunk_id=\\\"internal-id\\\" />。\",\"done\":true}\n\n")
		fmt.Fprint(w, "data: {\"response_type\":\"complete\",\"done\":true}\n\n")
	}))
	defer qa.Close()
	cfg.baseURL = qa.URL
	b := newBridge(cfg, db, vendor.URL)
	if res := callback(t, b.routes(), cfg, http.MethodPost, eventXML(cfg, "sync-token"), false); res.Code != 200 {
		t.Fatalf("callback: %d", res.Code)
	}
	for range 2 {
		if didWork, err := b.syncOnce(ctx); !didWork || err != nil {
			t.Fatalf("sync page: %v, %v", didWork, err)
		}
	}
	if didWork, err := b.syncOnce(ctx); didWork || err != nil {
		t.Fatalf("unexpected extra sync: %v %v", didWork, err)
	}
	if didWork, err := b.replyOnce(ctx); !didWork || err == nil {
		t.Fatalf("expected retryable send failure: %v, %v", didWork, err)
	}
	for range 3 {
		if didWork, err := b.replyOnce(ctx); !didWork || err != nil {
			t.Fatalf("deliver reply: %v, %v", didWork, err)
		}
	}
	if didWork, err := b.replyOnce(ctx); didWork || err != nil {
		t.Fatalf("queue not empty: %v, %v", didWork, err)
	}
	calls.Lock()
	defer calls.Unlock()
	if strings.Join(cursorInputs, "|") != "|page2" {
		t.Fatalf("unexpected sync cursors: %v", cursorInputs)
	}
	if tokens != 1 || sessions != 2 || len(asked) != 3 || len(sent) != 4 {
		t.Fatalf("unexpected calls: token=%d sessions=%d asks=%v sends=%d", tokens, sessions, asked, len(sent))
	}
	if asked[0] != "/api/v1/knowledge-chat/session-1 退款政策？" || asked[1] != "/api/v1/knowledge-chat/session-2 没有资料的问题" || asked[2] != "/api/v1/knowledge-chat/session-1 还有呢？" {
		t.Fatalf("mixed sessions: %v", asked)
	}
	if sent[0] != sent[1] || sent[0].ID == "" || sent[0].Account != cfg.account || sent[0].User != "alice" || sent[0].Text.Content != "退款政策\n\n• 七天内可退款。" || sent[2].User != "bob" || sent[2].Text.Content != noKnowledgeReply {
		t.Fatalf("unexpected replies: %+v", sent)
	}
}

// TestBridgePullsWithoutCallback verifies the fallback uses the shared cursor and leaves signed notifications immediate.
func TestBridgePullsWithoutCallback(t *testing.T) {
	cfg := testConfig()
	db := testStore(t, cfg)
	requests := make(chan map[string]any, 2)
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/cgi-bin/gettoken":
			fmt.Fprint(w, `{"errcode":0,"access_token":"access","expires_in":7200}`)
		case "/cgi-bin/kf/sync_msg":
			var input map[string]any
			decodeFixture(t, r, &input)
			requests <- input
			fmt.Fprintf(w, `{"errcode":0,"next_cursor":"current-cursor","msg_list":[{"msgid":"test-message","open_kfid":"%s","origin":3,"external_userid":"alice","send_time":%d,"msgtype":"text","text":{"content":"测试知识库问题"}}]}`, cfg.account, time.Now().Unix())
		default:
			t.Errorf("unexpected WeChat route: %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer vendor.Close()
	b := newBridge(cfg, db, vendor.URL)
	b.nextTokenlessPull = time.Time{}
	ctx := context.Background()
	if worked, err := b.syncOnce(ctx); !worked || err != nil {
		t.Fatalf("fallback did not fetch messages: %v, %v", worked, err)
	}
	first := <-requests
	if _, present := first["token"]; present || first["open_kfid"] != cfg.account {
		t.Fatalf("unexpected fallback request: %+v", first)
	}
	if job, err := db.nextReply(); err != nil || job.ID != "test-message" {
		t.Fatalf("fallback message was not queued: %v", err)
	}
	if worked, err := b.syncOnce(ctx); worked || err != nil {
		t.Fatalf("fallback ignored its interval: %v, %v", worked, err)
	}
	if err := db.recordCallback("real-notification-token", time.Now().Unix()); err != nil {
		t.Fatal(err)
	}
	if worked, err := b.syncOnce(ctx); !worked || err != nil {
		t.Fatalf("callback did not trigger an immediate read: %v, %v", worked, err)
	}
	second := <-requests
	if second["token"] != "real-notification-token" || second["cursor"] != "current-cursor" {
		t.Fatalf("notification did not resume the fallback cursor: %+v", second)
	}
}

// TestReplyResumesWithStableChunkID verifies retrying a later chunk does not resend the first one.
func TestReplyResumesWithStableChunkID(t *testing.T) {
	cfg := testConfig()
	db := testStore(t, cfg)
	if err := db.commitPage(cfg.account, "", syncPage{Messages: []inboundMessage{{
		ID: "long-reply", Account: cfg.account, User: "alice", Origin: 3, SentAt: time.Now().Unix(), Type: "text",
		Text: textMessage{Content: "需要长回复的问题"},
	}}}); err != nil {
		t.Fatal(err)
	}
	job, err := db.nextReply()
	if err != nil {
		t.Fatal(err)
	}
	answer := strings.Repeat("猫", 700) + "结束。"
	job.Answer = answer
	if err := db.saveReply(job); err != nil {
		t.Fatal(err)
	}
	requests := make(chan sendRequest, 3)
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/cgi-bin/gettoken":
			fmt.Fprint(w, `{"errcode":0,"access_token":"access","expires_in":7200}`)
		case "/cgi-bin/kf/send_msg":
			var sent sendRequest
			decodeFixture(t, r, &sent)
			requests <- sent
			if len(requests) == 2 {
				fmt.Fprint(w, `{"errcode":-1}`)
				return
			}
			fmt.Fprint(w, `{"errcode":0}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer vendor.Close()
	b := newBridge(cfg, db, vendor.URL)
	for i := range 3 {
		if i == 2 {
			// Rebuild the bridge to verify that its next chunk is read from the journal.
			b = newBridge(cfg, db, vendor.URL)
		}
		if worked, err := b.replyOnce(context.Background()); !worked || (err != nil) != (i == 1) {
			t.Fatalf("attempt %d: worked=%v, err=%v", i, worked, err)
		}
	}
	first, failed, retried := <-requests, <-requests, <-requests
	firstBody, firstNumbered := strings.CutPrefix(first.Text.Content, "（第 1 段）\n")
	secondBody, secondNumbered := strings.CutPrefix(retried.Text.Content, "（第 2 段）\n")
	if first.ID == retried.ID || failed != retried || !firstNumbered || !secondNumbered || firstBody+secondBody != answer {
		t.Fatal("chunk retry changed the ID, order, or content")
	}
	if job, err := db.nextReply(); err != nil || job.Seq != 0 {
		t.Fatalf("reply was not completed: %v", err)
	}
}

// TestStoreReopens confirms queued work and the tenant binding survive a process restart.
func TestStoreReopens(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bridge.db")
	now := time.Now()
	db, err := openStore(path, "corp/account", now)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.recordCallback("token", now.Unix()); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	wrong, err := openStore(path, "another/account", now)
	if err == nil {
		wrong.Close()
		t.Fatal("reused a different account's database")
	}
	db, err = openStore(path, "corp/account", now.Add(time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, pending, err := db.syncState(); err != nil || pending != "token" {
		t.Fatalf("lost pending callback: %q, %v", pending, err)
	}
}

// TestTextLimit checks both the UTF-8 byte limit and the final chunk's truncation boundary.
func TestTextLimit(t *testing.T) {
	short, rest := replyChunk("退款支持", 0)
	if short != "退款支持" || rest != "" {
		t.Fatalf("short reply changed: %q, %q", short, rest)
	}
	long := strings.Repeat("退", 900)
	first, rest := replyChunk(long, 0)
	body, numbered := strings.CutPrefix(first, "（第 1 段）\n")
	if len(first) > replyByteLimit || !utf8.ValidString(first) || !numbered || body+rest != long || rest == "" {
		t.Fatal("first chunk did not retain the remaining reply")
	}
	last, rest := replyChunk(long, maxReplyParts-1)
	if len(last) > replyByteLimit || !utf8.ValidString(last) || !strings.HasSuffix(last, "…") || rest != "" {
		t.Fatal("last permitted chunk did not apply the byte limit")
	}
	paragraph := strings.Repeat("您", 600) + "。\n"
	first, rest = replyChunk(paragraph+long, 0)
	if first != "（第 1 段）\n"+paragraph || rest != long {
		t.Fatal("chunk did not prefer a nearby paragraph boundary")
	}
}

// testConfig supplies credential-shaped fixture values local to this test process.
func testConfig() config {
	return config{corpID: "ww-fixture", account: "wk-fixture", secret: "fake-secret", callbackToken: "fake-token", callbackKey: bytes.Repeat([]byte{17}, 32), apiKey: "fake-weknora-key", kbIDs: []string{"public-kb"}}
}

// testStore opens an isolated database for a test run.
func testStore(t *testing.T, cfg config) *store {
	t.Helper()
	db, err := openStore(filepath.Join(t.TempDir(), "bridge.db"), cfg.corpID+"/"+cfg.account, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

// decodeFixture decodes a captured request without aborting the HTTP server goroutine.
func decodeFixture(t *testing.T, r *http.Request, value any) {
	t.Helper()
	if err := json.NewDecoder(r.Body).Decode(value); err != nil {
		t.Errorf("decode request: %v", err)
	}
}

// eventXML creates a test callback notification for one customer-service account.
func eventXML(cfg config, token string) string {
	return fmt.Sprintf(`<xml><ToUserName>%s</ToUserName><CreateTime>%d</CreateTime><MsgType>event</MsgType><Event>kf_msg_or_event</Event><Token>%s</Token><OpenKfId>%s</OpenKfId></xml>`, cfg.corpID, time.Now().Unix(), token, cfg.account)
}

// callback encrypts an official-format test fixture and submits it to the bridge.
func callback(t *testing.T, h http.Handler, cfg config, method, plaintext string, badSignature bool) *httptest.ResponseRecorder {
	t.Helper()
	data := make([]byte, 20)
	binary.BigEndian.PutUint32(data[16:], uint32(len(plaintext)))
	data = append(data, plaintext...)
	data = append(data, cfg.corpID...)
	padding := 32 - len(data)%32
	data = append(data, bytes.Repeat([]byte{byte(padding)}, padding)...)
	block, err := aes.NewCipher(cfg.callbackKey)
	if err != nil {
		t.Fatal(err)
	}
	cipher.NewCBCEncrypter(block, cfg.callbackKey[:aes.BlockSize]).CryptBlocks(data, data)
	encrypted := base64.StdEncoding.EncodeToString(data)
	timestamp := strconv.FormatInt(time.Now().Unix(), 10)
	nonce := "fixture-nonce"
	sig := signature(cfg.callbackToken, timestamp, nonce, encrypted)
	if badSignature {
		sig = strings.Repeat("0", 40)
	}
	query := url.Values{"timestamp": {timestamp}, "nonce": {nonce}, "msg_signature": {sig}}
	body := ""
	if method == http.MethodGet {
		query.Set("echostr", encrypted)
	} else {
		body = "<xml><Encrypt>" + encrypted + "</Encrypt></xml>"
	}
	res := httptest.NewRecorder()
	h.ServeHTTP(res, httptest.NewRequest(method, "/callback?"+query.Encode(), strings.NewReader(body)))
	return res
}
