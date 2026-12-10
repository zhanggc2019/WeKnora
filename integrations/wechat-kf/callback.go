package main

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/sha1"
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/xml"
	"errors"
	"io"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"
)

// signature implements WeChat's callback signature over the sorted protocol fields.
func signature(token, timestamp, nonce, encrypted string) string {
	fields := []string{token, timestamp, nonce, encrypted}
	sort.Strings(fields)
	digest := sha1.Sum([]byte(strings.Join(fields, "")))
	return hex.EncodeToString(digest[:])
}

// decryptCallback validates the WeChat envelope padding and bound corporate recipient.
func decryptCallback(cfg config, encrypted string) ([]byte, error) {
	const envelopeHeader = 20 // 16 random bytes followed by a big-endian payload length.
	invalidEnvelope := errors.New("invalid WeChat callback envelope")
	data, err := base64.StdEncoding.DecodeString(encrypted)
	if err != nil || len(data) < 32 || len(data)%aes.BlockSize != 0 {
		return nil, invalidEnvelope
	}
	block, err := aes.NewCipher(cfg.callbackKey)
	if err != nil {
		return nil, err
	}
	cipher.NewCBCDecrypter(block, cfg.callbackKey[:aes.BlockSize]).CryptBlocks(data, data)
	pad := int(data[len(data)-1])
	if pad < 1 || pad > 32 || len(data)-pad < envelopeHeader {
		return nil, invalidEnvelope
	}
	for _, value := range data[len(data)-pad:] {
		if int(value) != pad {
			return nil, invalidEnvelope
		}
	}
	data = data[:len(data)-pad]
	size := binary.BigEndian.Uint32(data[16:envelopeHeader])
	if uint64(size) > uint64(len(data)-envelopeHeader) {
		return nil, invalidEnvelope
	}
	end := envelopeHeader + int(size)
	if subtle.ConstantTimeCompare(data[end:], []byte(cfg.corpID)) != 1 {
		return nil, invalidEnvelope
	}
	return data[envelopeHeader:end], nil
}

// routes exposes only health, callback verification and callback notification.
func (b *bridge) routes() http.Handler {
	routes := http.NewServeMux()
	routes.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	routes.HandleFunc("GET /callback", b.handleCallback)
	routes.HandleFunc("POST /callback", b.handleCallback)
	return routes
}

// handleCallback authenticates the encrypted WeChat request and quickly journals its wake-up token.
func (b *bridge) handleCallback(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	timestamp, nonce := query.Get("timestamp"), query.Get("nonce")
	t := time.Now()
	seconds, err := strconv.ParseInt(timestamp, 10, 64)
	if err != nil || seconds < t.Add(-10*time.Minute).Unix() || seconds > t.Add(10*time.Minute).Unix() || nonce == "" {
		http.Error(w, "invalid callback", http.StatusForbidden)
		return
	}
	encrypted := query.Get("echostr")
	if r.Method == http.MethodPost {
		var envelope struct {
			XMLName xml.Name `xml:"xml"`
			Encrypt string   `xml:"Encrypt"`
		}
		data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64<<10))
		if err != nil || xml.Unmarshal(data, &envelope) != nil {
			http.Error(w, "invalid callback XML", http.StatusBadRequest)
			return
		}
		encrypted = envelope.Encrypt
	}
	if encrypted == "" || subtle.ConstantTimeCompare([]byte(signature(b.cfg.callbackToken, timestamp, nonce, encrypted)), []byte(query.Get("msg_signature"))) != 1 {
		http.Error(w, "invalid callback", http.StatusForbidden)
		return
	}
	plaintext, err := decryptCallback(b.cfg, encrypted)
	if err != nil {
		http.Error(w, "invalid callback", http.StatusForbidden)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	if r.Method == http.MethodGet {
		w.Write(plaintext)
		return
	}
	var event struct {
		XMLName xml.Name `xml:"xml"`
		Corp    string   `xml:"ToUserName"`
		Type    string   `xml:"MsgType"`
		Event   string   `xml:"Event"`
		Account string   `xml:"OpenKfId"`
		Token   string   `xml:"Token"`
	}
	if xml.Unmarshal(plaintext, &event) != nil || event.Corp != b.cfg.corpID {
		http.Error(w, "invalid callback event", http.StatusBadRequest)
		return
	}
	if event.Type == "event" && event.Event == "kf_msg_or_event" && event.Account == b.cfg.account && event.Token != "" {
		if err := b.db.recordCallback(event.Token, seconds); err != nil {
			http.Error(w, "callback temporarily unavailable", http.StatusServiceUnavailable)
			return
		}
	}
	io.WriteString(w, "success")
}
