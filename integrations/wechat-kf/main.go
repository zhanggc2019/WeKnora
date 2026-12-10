package main

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"
)

type config struct {
	corpID, account, secret, callbackToken string
	callbackKey                            []byte
	baseURL, apiKey                        string
	kbIDs                                  []string
	listen, dataPath                       string
}

// readConfig validates the two credentials and requires an explicit set of external knowledge bases.
func readConfig(getenv func(string) string) (config, error) {
	var cfg config
	var rawKey, kbIDs string
	for _, setting := range []struct {
		name string
		dest *string
	}{
		{"WECHAT_KF_CORP_ID", &cfg.corpID},
		{"WECHAT_KF_OPEN_KFID", &cfg.account},
		{"WECHAT_KF_SECRET", &cfg.secret},
		{"WECHAT_KF_CALLBACK_TOKEN", &cfg.callbackToken},
		{"WECHAT_KF_ENCODING_AES_KEY", &rawKey},
		{"WEKNORA_BASE_URL", &cfg.baseURL},
		{"WEKNORA_API_KEY", &cfg.apiKey},
		{"WEKNORA_KNOWLEDGE_BASE_IDS", &kbIDs},
	} {
		*setting.dest = strings.TrimSpace(getenv(setting.name))
		if *setting.dest == "" {
			return config{}, fmt.Errorf("%s is required", setting.name)
		}
	}
	// WeCom's 43-character keys can have nonzero unused bits in the final Base64 character.
	key, err := base64.RawStdEncoding.DecodeString(rawKey)
	if len(rawKey) != 43 || err != nil || len(key) != 32 {
		return config{}, errors.New("WECHAT_KF_ENCODING_AES_KEY must be a 43-character EncodingAESKey")
	}
	cfg.callbackKey = key
	base, err := url.Parse(cfg.baseURL)
	if err != nil || (base.Scheme != "http" && base.Scheme != "https") || base.Hostname() == "" || base.User != nil || base.RawQuery != "" || base.Fragment != "" {
		return config{}, errors.New("WEKNORA_BASE_URL must be an HTTP(S) base URL without credentials, query or fragment")
	}
	for _, id := range strings.Split(kbIDs, ",") {
		id = strings.TrimSpace(id)
		if id == "" {
			return config{}, errors.New("WEKNORA_KNOWLEDGE_BASE_IDS contains an empty ID")
		}
		cfg.kbIDs = append(cfg.kbIDs, id)
	}
	cfg.listen, cfg.dataPath = servicePaths(getenv)
	return cfg, nil
}

// servicePaths reads the callback listener and journal path independently of account configuration.
func servicePaths(getenv func(string) string) (listen, dataPath string) {
	listen, dataPath = getenv("WECHAT_KF_LISTEN"), getenv("WECHAT_KF_DATA_PATH")
	if listen == "" {
		listen = "127.0.0.1:8092"
	}
	if dataPath == "" {
		dataPath = ".wechat-kf/bridge.db"
	}
	return listen, dataPath
}

// runWorker drains available work independently of the callback and backs off after API errors.
func runWorker(ctx context.Context, name string, step func(context.Context) (bool, error)) {
	for ctx.Err() == nil {
		worked, err := step(ctx)
		if worked && err == nil {
			continue
		}
		delay := time.Second
		if err != nil && ctx.Err() == nil {
			log.Printf("wechat-kf %s: %v", name, err)
			delay = 5 * time.Second
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay):
		}
	}
}

// startWorkers starts ingestion and delivery and returns a function which drains them before a config swap.
func startWorkers(ctx context.Context, b *bridge) func() {
	ctx, cancel := context.WithCancel(ctx)
	var workers sync.WaitGroup
	workers.Add(2)
	for name, step := range map[string]func(context.Context) (bool, error){"sync": b.syncOnce, "reply": b.replyOnce} {
		go func() {
			defer workers.Done()
			runWorker(ctx, name, step)
		}()
	}
	return func() {
		cancel()
		workers.Wait()
	}
}

// newHTTPServer applies the same request limits to the callback and local setup page.
func newHTTPServer(addr string, handler http.Handler) *http.Server {
	return &http.Server{
		Addr: addr, Handler: handler, ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout: 5 * time.Second, WriteTimeout: 5 * time.Second, IdleTimeout: 30 * time.Second,
		MaxHeaderBytes: 16 << 10,
	}
}

// serve binds all requested listeners before accepting requests and shuts them down together.
func serve(ctx context.Context, servers ...*http.Server) error {
	listeners := make([]net.Listener, 0, len(servers))
	for _, server := range servers {
		listener, err := net.Listen("tcp", server.Addr)
		if err != nil {
			for _, bound := range listeners {
				bound.Close()
			}
			return err
		}
		listeners = append(listeners, listener)
	}
	serverErr := make(chan error, len(servers))
	for i, server := range servers {
		listener := listeners[i]
		go func() { serverErr <- server.Serve(listener) }()
		log.Printf("wechat-kf listening on %s", listener.Addr())
	}
	var err error
	select {
	case err = <-serverErr:
	case <-ctx.Done():
	}
	shutdown, stop := context.WithTimeout(context.Background(), 5*time.Second)
	defer stop()
	for _, server := range servers {
		err = errors.Join(err, server.Shutdown(shutdown))
	}
	return err
}

// run starts the existing environment-only deployment with its original journal path.
func run(ctx context.Context, cfg config) error {
	db, err := openStore(cfg.dataPath, cfg.corpID+"/"+cfg.account, time.Now())
	if err != nil {
		return err
	}
	defer db.Close()
	b := newBridge(cfg, db, wechatAPI)
	defer startWorkers(ctx, b)()
	return serve(ctx, newHTTPServer(cfg.listen, b.routes()))
}

// runWithAdmin serves the local settings and callback listeners independently.
func runWithAdmin(ctx context.Context, adminListen string) error {
	m, err := newManaged(ctx, os.Getenv)
	if err != nil {
		return err
	}
	defer m.close()
	admin := newHTTPServer(adminListen, m.adminRoutes())
	admin.WriteTimeout = 15 * time.Second
	return serve(ctx, newHTTPServer(m.listen, m.callbackRoutes()), admin)
}

// main loads deployment credentials and serves until interrupted.
func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if adminListen := os.Getenv("WECHAT_KF_ADMIN_LISTEN"); adminListen != "" {
		if err := runWithAdmin(ctx, adminListen); err != nil {
			log.Fatal(err)
		}
		return
	}
	cfg, err := readConfig(os.Getenv)
	if err != nil {
		log.Fatal(err)
	}
	if err := run(ctx, cfg); err != nil {
		log.Fatal(err)
	}
}
