package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"log"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	weknora "github.com/Tencent/WeKnora/client"
)

const (
	noKnowledgeReply      = "抱歉，知识库里暂时没有找到可以确认的答案。请联系人工客服进一步核实。"
	serviceBusyReply      = "抱歉，暂时无法查询知识库。请稍后再试，或联系人工客服。"
	answerTooLongReply    = "这个问题需要分开说明。你可以先问一个具体方面，我会根据知识库回答。"
	customerAnswerHint    = "\n\n请用提问所用的语言简要回答，先给结论，再分段或用编号列出主要要点，避免使用 Markdown 表格，控制在约 500 字以内。"
	partialAnswerNote     = "\n\n（回答达到长度上限，可以继续询问其中一个方面。）"
	outputLimitNotice     = "Sorry, this answer hit the model's per-response output limit before any text was produced. Try narrowing the question, or raise max_completion_tokens."
	replyByteLimit        = 2048
	maxReplyParts         = 5
	tokenlessPullInterval = time.Minute
)

type bridge struct {
	cfg               config
	db                *store
	vendor            *vendorClient
	qa                *weknora.Client
	nextTokenlessPull time.Time
}

// newBridge wires the official WeKnora SDK and independent WeChat API client.
func newBridge(cfg config, db *store, vendorURL string) *bridge {
	return &bridge{
		cfg:               cfg,
		db:                db,
		vendor:            newVendorClient(cfg, vendorURL),
		qa:                weknora.NewClient(cfg.baseURL, weknora.WithAPIKey(cfg.apiKey), weknora.WithTimeout(90*time.Second)),
		nextTokenlessPull: time.Now().Add(tokenlessPullInterval),
	}
}

// syncOnce pulls one page immediately after a callback, or periodically while callbacks are absent.
func (b *bridge) syncOnce(ctx context.Context) (bool, error) {
	cursor, token, err := b.db.syncState()
	if err != nil {
		return false, err
	}
	now := time.Now()
	if token == "" && now.Before(b.nextTokenlessPull) {
		return false, nil
	}
	// WeCom applies stricter rate limits to requests without a callback token.
	b.nextTokenlessPull = now.Add(tokenlessPullInterval)
	var page syncPage
	req := syncRequest{Account: b.cfg.account, Cursor: cursor, Token: token, Limit: 100}
	if err := b.vendor.call(ctx, "/cgi-bin/kf/sync_msg", req, &page); err != nil {
		return true, err
	}
	if page.HasMore != 0 && (page.NextCursor == "" || page.NextCursor == cursor) {
		return true, errors.New("WeChat pagination cursor did not advance")
	}
	return true, b.db.commitPage(b.cfg.account, token, page)
}

// replyOnce generates a grounded answer and delivers its next chunk with a stable message ID.
func (b *bridge) replyOnce(ctx context.Context) (bool, error) {
	job, err := b.db.nextReply()
	if err != nil || job.Seq == 0 {
		return false, err
	}
	if time.Since(time.Unix(job.SentAt, 0)) >= 48*time.Hour {
		return true, b.db.finishReply(job.Seq)
	}
	if job.Answer == "" {
		answer, err := b.answer(ctx, job.User, job.Question)
		if err != nil {
			if ctx.Err() != nil {
				return true, ctx.Err()
			}
			job.Attempts++
			if job.Attempts < 3 {
				return true, errors.Join(err, b.db.saveReply(job))
			}
			answer = serviceBusyReply
		}
		job.Answer, job.Question, job.Attempts = answer, "", 0
		if err := b.db.saveReply(job); err != nil {
			return true, err
		}
	}
	content, remaining := replyChunk(job.Answer, job.Part)
	messageIdentity := b.cfg.corpID + "/" + b.cfg.account + "/" + job.ID
	// Retain the first-chunk ID used by existing queued replies.
	if job.Part > 0 {
		messageIdentity += "/" + strconv.Itoa(job.Part)
	}
	id := sha256.Sum256([]byte(messageIdentity))
	request := sendRequest{ID: hex.EncodeToString(id[:16]), Account: b.cfg.account, User: job.User, Type: "text", Text: textMessage{Content: content}}
	if err := b.vendor.call(ctx, "/cgi-bin/kf/send_msg", request, nil); err != nil {
		if ctx.Err() != nil {
			return true, ctx.Err()
		}
		job.Attempts++
		if job.Attempts >= 5 {
			return true, errors.Join(err, b.db.finishReply(job.Seq))
		}
		return true, errors.Join(err, b.db.saveReply(job))
	}
	if remaining != "" {
		job.Answer, job.Part, job.Attempts = remaining, job.Part+1, 0
		return true, b.db.saveReply(job)
	}
	if err := b.db.finishReply(job.Seq); err != nil {
		return true, err
	}
	log.Printf("wechat-kf reply accepted by WeCom (knowledge_answer=%t, parts=%d)", job.Answer != noKnowledgeReply && job.Answer != serviceBusyReply && job.Answer != answerTooLongReply, job.Part+1)
	return true, nil
}

// answer consumes a complete WeKnora SSE response and requires references within the configured public KBs.
func (b *bridge) answer(ctx context.Context, user, question string) (string, error) {
	sessionID, err := b.db.sessionFor(user)
	if err != nil {
		return "", err
	}
	if sessionID == "" {
		session, err := b.qa.CreateSession(ctx, &weknora.CreateSessionRequest{Title: "微信客服会话"})
		if err != nil || session.ID == "" {
			return "", errors.New("WeKnora could not create a customer session")
		}
		sessionID = session.ID
		if err := b.db.saveSession(user, sessionID); err != nil {
			return "", err
		}
	}
	request := &weknora.KnowledgeQARequest{
		Query: question + customerAnswerHint, KnowledgeBaseIDs: b.cfg.kbIDs, ReasoningEffort: "off", DisableTitle: true, Channel: "api",
	}
	var answer strings.Builder
	var complete, hasReference, outsideScope, truncated, bufferFull bool
	// Citations and Markdown take up bytes in the raw SSE stream before formatting.
	const replyBufferLimit = 64 * 1024
	err = b.qa.KnowledgeQAStream(ctx, sessionID, request, func(event *weknora.StreamResponse) error {
		switch event.ResponseType {
		case weknora.ResponseTypeReferences:
			for _, ref := range event.KnowledgeReferences {
				if ref == nil || !slices.Contains(b.cfg.kbIDs, ref.KnowledgeBaseID) {
					outsideScope = true
					continue
				}
				hasReference = true
			}
		case weknora.ResponseTypeAnswer:
			if limited, _ := event.Data["truncated"].(bool); limited {
				truncated = true
			}
			if !bufferFull {
				remaining := replyBufferLimit - answer.Len()
				answer.WriteString(replyPrefix(event.Content, remaining))
				bufferFull = len(event.Content) > remaining
			}
		case weknora.ResponseTypeComplete:
			complete = event.Done
		case weknora.ResponseTypeError:
			return errors.New("WeKnora ended the answer with an error")
		}
		if complete {
			return io.EOF
		}
		return nil
	})
	if err != nil && !errors.Is(err, io.EOF) {
		var apiError *weknora.APIError
		if errors.As(err, &apiError) && apiError.StatusCode == http.StatusNotFound {
			return "", errors.Join(errors.New("WeKnora session no longer exists"), b.db.saveSession(user, ""))
		}
		return "", errors.New("WeKnora could not answer the customer question")
	}
	if !complete {
		return "", errors.New("WeKnora answer stream ended before completion")
	}
	truncated = truncated || bufferFull
	text := formatWechatReply(answer.String())
	if text == outputLimitNotice || (truncated && text == "") {
		return answerTooLongReply, nil
	}
	if !hasReference || outsideScope || text == "" {
		return noKnowledgeReply, nil
	}
	if truncated {
		text += partialAnswerNote
	}
	return text, nil
}

// replyChunk labels multipart replies and prefers to split at a paragraph or sentence boundary.
func replyChunk(text string, index int) (string, string) {
	if index == 0 && len(text) <= replyByteLimit {
		return text, ""
	}
	label := "（第 " + strconv.Itoa(index+1) + " 段）\n"
	limit := replyByteLimit - len(label)
	if len(text) <= limit {
		return label + text, ""
	}
	if index >= maxReplyParts-1 {
		return label + replyPrefix(text, limit-len("…")) + "…", ""
	}
	chunk := replyPrefix(text, limit)
	if boundary := strings.LastIndexAny(chunk, "\n。！？"); boundary >= len(chunk)*3/4 {
		_, size := utf8.DecodeRuneInString(chunk[boundary:])
		chunk = chunk[:boundary+size]
	}
	return label + chunk, text[len(chunk):]
}

// replyPrefix returns the longest prefix within the byte limit without splitting a UTF-8 character.
func replyPrefix(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	for !utf8.RuneStart(text[limit]) {
		limit--
	}
	return text[:limit]
}
