# syntax=docker/dockerfile:1

FROM golang:1.24-alpine AS builder

WORKDIR /src

COPY go.mod go.sum ./
RUN go mod download

COPY main.go ./
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o /out/stat-service .

FROM alpine:3.20

WORKDIR /app

# certs 主要是保險（若未來有對外 HTTPS 需求）
RUN apk add --no-cache ca-certificates

COPY --from=builder /out/stat-service /app/stat-service

ENV STAT_PORT=8002 \
    SQLITE_PATH=/data/listenai.db

EXPOSE 8002

CMD ["/app/stat-service"]