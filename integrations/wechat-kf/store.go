package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	bolt "go.etcd.io/bbolt"
)

var (
	stateBucket   = []byte("state")
	queueBucket   = []byte("queue")
	seenBucket    = []byte("seen")
	sessionBucket = []byte("sessions")
	bindingKey    = []byte("binding")
	startedKey    = []byte("started")
	cursorKey     = []byte("cursor")
	pendingKey    = []byte("pending")
	pendingAtKey  = []byte("pending_at")
)

type store struct{ *bolt.DB }

type queuedReply struct {
	Seq      uint64 `json:"-"`
	ID       string `json:"id"`
	User     string `json:"user"`
	Question string `json:"question"`
	SentAt   int64  `json:"sent_at"`
	Answer   string `json:"answer,omitempty"`
	Attempts int    `json:"attempts,omitempty"`
	Part     int    `json:"part,omitempty"`
}

// openStore initializes the journal and refuses to mix accounts in an existing volume.
func openStore(path, binding string, now time.Time) (*store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return nil, err
	}
	db, err := bolt.Open(path, 0600, &bolt.Options{Timeout: time.Second})
	if err != nil {
		return nil, err
	}
	err = db.Update(func(tx *bolt.Tx) error {
		for _, name := range [][]byte{stateBucket, queueBucket, seenBucket, sessionBucket} {
			if _, err := tx.CreateBucketIfNotExists(name); err != nil {
				return err
			}
		}
		state := tx.Bucket(stateBucket)
		if current := state.Get(bindingKey); current != nil {
			if string(current) != binding {
				return errors.New("state volume belongs to a different WeChat customer-service account")
			}
			return nil
		}
		if err := state.Put(bindingKey, []byte(binding)); err != nil {
			return err
		}
		return state.Put(startedKey, []byte(strconv.FormatInt(now.Unix(), 10)))
	})
	if err != nil {
		db.Close()
		return nil, err
	}
	return &store{db}, nil
}

// recordCallback saves the newest wake-up token before acknowledging the callback.
func (s *store) recordCallback(token string, timestamp int64) error {
	return s.Update(func(tx *bolt.Tx) error {
		state := tx.Bucket(stateBucket)
		last, _ := strconv.ParseInt(string(state.Get(pendingAtKey)), 10, 64)
		if timestamp < last {
			return nil
		}
		if err := state.Put(pendingAtKey, []byte(strconv.FormatInt(timestamp, 10))); err != nil {
			return err
		}
		return state.Put(pendingKey, []byte(token))
	})
}

// syncState returns the persisted cursor and the current short-lived wake-up token.
func (s *store) syncState() (cursor, token string, err error) {
	err = s.View(func(tx *bolt.Tx) error {
		state := tx.Bucket(stateBucket)
		cursor = string(state.Get(cursorKey))
		timestamp, _ := strconv.ParseInt(string(state.Get(pendingAtKey)), 10, 64)
		if timestamp >= time.Now().Add(-10*time.Minute).Unix() {
			token = string(state.Get(pendingKey))
		}
		return nil
	})
	return
}

// commitPage advances the cursor in the same transaction that durably queues its messages.
func (s *store) commitPage(account, token string, page syncPage) error {
	sort.SliceStable(page.Messages, func(i, j int) bool { return page.Messages[i].SentAt < page.Messages[j].SentAt })
	return s.Update(func(tx *bolt.Tx) error {
		state, seen, queue := tx.Bucket(stateBucket), tx.Bucket(seenBucket), tx.Bucket(queueBucket)
		started, err := strconv.ParseInt(string(state.Get(startedKey)), 10, 64)
		if err != nil {
			return err
		}
		for _, msg := range page.Messages {
			question := strings.TrimSpace(msg.Text.Content)
			if msg.Origin != 3 || msg.Type != "text" || msg.Account != account || msg.ID == "" || msg.User == "" || question == "" || msg.SentAt < started {
				continue
			}
			if seen.Get([]byte(msg.ID)) != nil {
				continue
			}
			seq, err := queue.NextSequence()
			if err != nil {
				return err
			}
			job := queuedReply{Seq: seq, ID: msg.ID, User: msg.User, Question: question, SentAt: msg.SentAt}
			if err := putReply(queue, job); err != nil {
				return err
			}
			if err := seen.Put([]byte(msg.ID), []byte{1}); err != nil {
				return err
			}
		}
		if page.NextCursor != "" {
			if err := state.Put(cursorKey, []byte(page.NextCursor)); err != nil {
				return err
			}
		}
		// A callback may have arrived while the HTTP request was in flight.
		if page.HasMore == 0 && string(state.Get(pendingKey)) == token {
			return state.Delete(pendingKey)
		}
		return nil
	})
}

// nextReply reads the oldest pending text so follow-up questions stay ordered.
func (s *store) nextReply() (job queuedReply, err error) {
	err = s.View(func(tx *bolt.Tx) error {
		key, data := tx.Bucket(queueBucket).Cursor().First()
		if key == nil {
			return nil
		}
		job.Seq = binary.BigEndian.Uint64(key)
		return json.Unmarshal(data, &job)
	})
	return
}

// putReply writes a pending reply or updates its retry state.
func putReply(queue *bolt.Bucket, job queuedReply) error {
	data, err := json.Marshal(job)
	if err != nil {
		return err
	}
	return queue.Put(binary.BigEndian.AppendUint64(nil, job.Seq), data)
}

// saveReply persists the generated answer before attempting external delivery.
func (s *store) saveReply(job queuedReply) error {
	return s.Update(func(tx *bolt.Tx) error { return putReply(tx.Bucket(queueBucket), job) })
}

// finishReply removes the transient content while retaining the incoming message deduplication key.
func (s *store) finishReply(seq uint64) error {
	return s.Update(func(tx *bolt.Tx) error {
		return tx.Bucket(queueBucket).Delete(binary.BigEndian.AppendUint64(nil, seq))
	})
}

// sessionFor looks up the WeKnora session bound to this external customer.
func (s *store) sessionFor(user string) (sessionID string, err error) {
	key := sha256.Sum256([]byte(user))
	err = s.View(func(tx *bolt.Tx) error {
		sessionID = string(tx.Bucket(sessionBucket).Get(key[:]))
		return nil
	})
	return
}

// saveSession records a new customer session, or clears a deleted WeKnora session.
func (s *store) saveSession(user, sessionID string) error {
	key := sha256.Sum256([]byte(user))
	return s.Update(func(tx *bolt.Tx) error {
		sessions := tx.Bucket(sessionBucket)
		if sessionID == "" {
			return sessions.Delete(key[:])
		}
		return sessions.Put(key[:], []byte(sessionID))
	})
}
