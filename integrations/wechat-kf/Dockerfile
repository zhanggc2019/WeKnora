ARG WEKNORA_APP_IMAGE=wechatopenai/weknora-app:latest

FROM golang:1.26-alpine AS build
WORKDIR /src
COPY client/go.mod client/go.mod
COPY integrations/wechat-kf/go.mod integrations/wechat-kf/go.sum integrations/wechat-kf/
WORKDIR /src/integrations/wechat-kf
RUN --mount=type=cache,target=/go/pkg/mod go mod download
COPY client /src/client
COPY integrations/wechat-kf/*.go integrations/wechat-kf/admin.html ./
RUN --mount=type=cache,target=/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /wechat-kf .

FROM ${WEKNORA_APP_IMAGE}
COPY --from=build /wechat-kf /usr/local/bin/wechat-kf
COPY --chmod=0755 integrations/wechat-kf/app-entrypoint.sh /usr/local/bin/weknora-with-wechat-kf
RUN install -d -m 0700 -o 10001 -g 10001 /var/lib/weknora-wechat-kf
ENTRYPOINT ["/usr/local/bin/weknora-with-wechat-kf"]
CMD ["./WeKnora"]
