package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sync"
	"time"
)

const wechatAPI = "https://qyapi.weixin.qq.com"

type vendorClient struct {
	baseURL, corpID, secret string
	http                    *http.Client
	mu                      sync.Mutex
	token                   string
	tokenExpiry             time.Time
}

// newVendorClient configures the official WeChat API client and refuses credential-bearing redirects.
func newVendorClient(cfg config, baseURL string) *vendorClient {
	return &vendorClient{
		baseURL: baseURL, corpID: cfg.corpID, secret: cfg.secret,
		http: &http.Client{Timeout: 15 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}},
	}
}

type vendorError struct{ code int }

// Error reports only the platform code because the response may contain customer data.
func (e *vendorError) Error() string { return fmt.Sprintf("WeChat API error %d", e.code) }

type syncRequest struct {
	Account string `json:"open_kfid"`
	Cursor  string `json:"cursor,omitempty"`
	Token   string `json:"token,omitempty"`
	Limit   int    `json:"limit"`
}

type syncPage struct {
	NextCursor string           `json:"next_cursor"`
	HasMore    int              `json:"has_more"`
	Messages   []inboundMessage `json:"msg_list"`
}

type textMessage struct {
	Content string `json:"content"`
}

type inboundMessage struct {
	ID      string      `json:"msgid"`
	Account string      `json:"open_kfid"`
	User    string      `json:"external_userid"`
	Origin  int         `json:"origin"`
	SentAt  int64       `json:"send_time"`
	Type    string      `json:"msgtype"`
	Text    textMessage `json:"text"`
}

type sendRequest struct {
	ID      string      `json:"msgid"`
	Account string      `json:"open_kfid"`
	User    string      `json:"touser"`
	Type    string      `json:"msgtype"`
	Text    textMessage `json:"text"`
}

// call fetches a cached access token and refreshes it once if WeChat rejects it.
func (v *vendorClient) call(ctx context.Context, path string, payload, result any) error {
	token, err := v.accessToken(ctx, "")
	if err != nil {
		return err
	}
	query := url.Values{"access_token": {token}}
	err = v.request(ctx, http.MethodPost, path, query, payload, result)
	var platformErr *vendorError
	if !errors.As(err, &platformErr) || (platformErr.code != 40001 && platformErr.code != 40014 && platformErr.code != 42001) {
		return err
	}
	token, err = v.accessToken(ctx, token)
	if err != nil {
		return err
	}
	query.Set("access_token", token)
	return v.request(ctx, http.MethodPost, path, query, payload, result)
}

// accessToken serializes refreshes so ingestion and delivery share one credential.
func (v *vendorClient) accessToken(ctx context.Context, rejected string) (string, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.token != "" && v.token != rejected && time.Now().Before(v.tokenExpiry) {
		return v.token, nil
	}
	var response struct {
		Token     string `json:"access_token"`
		ExpiresIn int    `json:"expires_in"`
	}
	query := url.Values{"corpid": {v.corpID}, "corpsecret": {v.secret}}
	if err := v.request(ctx, http.MethodGet, "/cgi-bin/gettoken", query, nil, &response); err != nil {
		return "", err
	}
	if response.Token == "" || response.ExpiresIn <= 0 {
		return "", errors.New("WeChat returned an invalid access token")
	}
	v.token = response.Token
	v.tokenExpiry = time.Now().Add(time.Duration(response.ExpiresIn) * time.Second * 9 / 10)
	return v.token, nil
}

// request performs a bounded JSON call without exposing credential query parameters in errors.
func (v *vendorClient) request(ctx context.Context, method, path string, query url.Values, payload, result any) error {
	var body io.Reader
	if payload != nil {
		data, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		body = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(ctx, method, v.baseURL+path+"?"+query.Encode(), body)
	if err != nil {
		return fmt.Errorf("%s: invalid WeChat request", path)
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := v.http.Do(req)
	if err != nil {
		return fmt.Errorf("%s: WeChat request failed", path)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: WeChat HTTP status %d", path, resp.StatusCode)
	}
	var data json.RawMessage
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&data); err != nil {
		return fmt.Errorf("%s: invalid WeChat response", path)
	}
	var envelope struct {
		Code *int `json:"errcode"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil || envelope.Code == nil {
		return fmt.Errorf("%s: missing WeChat response code", path)
	}
	if *envelope.Code != 0 {
		return &vendorError{code: *envelope.Code}
	}
	if result != nil {
		if err := json.Unmarshal(data, result); err != nil {
			return fmt.Errorf("%s: invalid WeChat response fields", path)
		}
	}
	return nil
}
