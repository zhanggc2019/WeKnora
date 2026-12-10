package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

type connectionCheck struct {
	OK      bool   `json:"ok"`
	Message string `json:"message"`
}

type connectionResults struct {
	WeChat  connectionCheck `json:"wechat"`
	WeKnora connectionCheck `json:"weknora"`
}

const wechatAccountPageSize = 100

type wechatAccount struct {
	ID        string `json:"open_kfid"`
	Name      string `json:"name"`
	CanManage bool   `json:"manage_privilege"`
}

// readWeChatAccountPage fetches one page using the authorized custom app.
func readWeChatAccountPage(ctx context.Context, vendor *vendorClient, offset int) ([]wechatAccount, error) {
	var page struct {
		Accounts []wechatAccount `json:"account_list"`
	}
	request := struct {
		Offset int `json:"offset"`
		Limit  int `json:"limit"`
	}{offset, wechatAccountPageSize}
	err := vendor.call(ctx, "/cgi-bin/kf/account/list", request, &page)
	return page.Accounts, err
}

// listManagedWeChatAccounts lists only accounts the app may manage through the API.
func listManagedWeChatAccounts(ctx context.Context, vendor *vendorClient) ([]wechatAccount, error) {
	accounts := make([]wechatAccount, 0)
	for offset := 0; ; offset += wechatAccountPageSize {
		page, err := readWeChatAccountPage(ctx, vendor, offset)
		if err != nil {
			return nil, err
		}
		for _, account := range page {
			if account.CanManage && account.ID != "" {
				accounts = append(accounts, account)
			}
		}
		if len(page) < wechatAccountPageSize {
			return accounts, nil
		}
	}
}

// checkConnections runs both read-only probes with a shared time budget and leaves active settings untouched.
func checkConnections(ctx context.Context, cfg config, vendorURL string) connectionResults {
	ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	var wg sync.WaitGroup
	var result connectionResults
	wg.Add(1)
	go func() {
		defer wg.Done()
		result.WeChat = checkWeChatAccount(ctx, newVendorClient(cfg, vendorURL), cfg.account)
	}()
	result.WeKnora = checkWeKnoraAccess(ctx, cfg)
	wg.Wait()
	return result
}

// checkWeChatAccount checks the configured account and the app's permission to send and receive messages.
func checkWeChatAccount(ctx context.Context, vendor *vendorClient, account string) connectionCheck {
	for offset := 0; ; offset += wechatAccountPageSize {
		page, err := readWeChatAccountPage(ctx, vendor, offset)
		if err != nil {
			return connectionCheck{Message: fmt.Sprintf("无法读取微信客服账号。请检查企业 ID、自建应用 Secret 和应用授权（%v）。", err)}
		}
		for _, entry := range page {
			if entry.ID != account {
				continue
			}
			if !entry.CanManage {
				return connectionCheck{Message: "自建应用对该客服账号缺少管理权限，请在企微后台授权该账号通过 API 管理。"}
			}
			return connectionCheck{OK: true, Message: "已确认客服账号和收发消息权限。"}
		}
		if len(page) < wechatAccountPageSize {
			return connectionCheck{Message: "应用可访问的账号中找不到这个客服账号 ID。"}
		}
	}
}

// checkWeKnoraAccess verifies chat and retrieval permissions without starting a session or generating an answer.
func checkWeKnoraAccess(ctx context.Context, cfg config) connectionCheck {
	if detail := probeWeKnora(ctx, cfg, "/api/v1/sessions?page=1&page_size=1"); detail != "" {
		return connectionCheck{Message: "会话接口未通过，请检查 WeKnora 地址和 API Key 的会话权限（" + detail + "）。"}
	}
	for _, id := range cfg.kbIDs {
		if detail := probeWeKnora(ctx, cfg, "/api/v1/knowledge-bases/"+url.PathEscape(id)); detail != "" {
			return connectionCheck{Message: "无法读取所选知识库，请检查知识库 ID、API Key 的检索权限和授权范围（" + detail + "）。"}
		}
	}
	return connectionCheck{OK: true, Message: "会话权限和所选知识库的访问范围已验证。"}
}

// probeWeKnora checks the API envelope without following redirects or returning credential or response data.
func probeWeKnora(ctx context.Context, cfg config, path string) string {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(cfg.baseURL, "/")+path, nil)
	if err != nil {
		return "请求地址无效"
	}
	request.Header.Set("X-API-Key", cfg.apiKey)
	response, err := frontendAuthClient.Do(request)
	if err != nil {
		return "连接失败或超时"
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Sprintf("HTTP %d", response.StatusCode)
	}
	var result struct{ Success bool }
	if err := json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&result); err != nil || !result.Success {
		return "接口响应异常"
	}
	return ""
}
