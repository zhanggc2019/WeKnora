module github.com/Tencent/WeKnora/integrations/wechat-kf

go 1.24.2

require (
	github.com/Tencent/WeKnora/client v0.0.0
	go.etcd.io/bbolt v1.4.3
)

require (
	github.com/yuin/goldmark v1.8.2
	golang.org/x/sys v0.29.0 // indirect
)

replace github.com/Tencent/WeKnora/client => ../../client
