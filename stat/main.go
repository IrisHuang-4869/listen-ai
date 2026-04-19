package main

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"

	_ "modernc.org/sqlite"
)

type Post struct {
	ID             int    `json:"id"`
	Platform       string `json:"platform"`
	Author         string `json:"author"`
	Content        string `json:"content"`
	CreatedAt      string `json:"created_at"`
	Sentiment      string `json:"sentiment"`
	SentimentScore int    `json:"sentiment_score"`
}

type StatsRequest struct {
	IncludeKeywords []string `json:"include_keywords"`
	ExcludeKeywords []string `json:"exclude_keywords"`
	FromDate        string   `json:"from_date"`
	ToDate          string   `json:"to_date"`
	ExampleLimit    int      `json:"example_limit"`
	PostLimit       int      `json:"post_limit"`
}

type KeywordCount struct {
	Keyword string `json:"keyword"`
	Count   int    `json:"count"`
}

type TrendPoint struct {
	Date  string `json:"date"`
	Count int    `json:"count"`
}

type SentimentPercentage struct {
	Positive float64 `json:"positive"`
	Neutral  float64 `json:"neutral"`
	Negative float64 `json:"negative"`
}

type StatsResponse struct {
	MentionCount        int                 `json:"mention_count"`
	TopKeywords         []KeywordCount      `json:"top_keywords"`
	Trends              []TrendPoint        `json:"trends"`
	ExamplePosts        []Post              `json:"example_posts"`
	Posts               []Post              `json:"posts"`
	SentimentPercentage SentimentPercentage `json:"sentiment_percentage"`
}

type InsertPostRequest struct {
	Platform  string `json:"platform"`
	Author    string `json:"author"`
	Content   string `json:"content"`
	CreatedAt string `json:"created_at"`
}

type InsertPostResponse struct {
	ID             int    `json:"id"`
	Sentiment      string `json:"sentiment"`
	SentimentScore int    `json:"sentiment_score"`
}

var stopWords = map[string]bool{
	"the": true, "a": true, "an": true, "and": true, "or": true, "to": true,
	"of": true, "in": true, "on": true, "for": true, "with": true, "is": true,
	"are": true, "it": true, "this": true, "that": true, "my": true, "our": true,
	"your": true, "but": true, "from": true, "at": true, "was": true,
}

// indexTokenRe 與 extractKeywordTokens 共用：抽出英文字 + CJK bigram 作為倒排索引 key。
var indexTokenRe = regexp.MustCompile(`[a-zA-Z']+|[\p{Han}]+`)

func parseDateRange(fromDate, toDate string) (string, string, error) {
	layout := "2006-01-02"
	now := time.Now()

	if fromDate == "" {
		fromDate = now.AddDate(0, 0, -30).Format(layout)
	}
	if toDate == "" {
		toDate = now.Format(layout)
	}

	if _, err := time.Parse(layout, fromDate); err != nil {
		return "", "", fmt.Errorf("invalid from_date: %w", err)
	}
	if _, err := time.Parse(layout, toDate); err != nil {
		return "", "", fmt.Errorf("invalid to_date: %w", err)
	}

	return fromDate, toDate, nil
}

func containsNone(text string, words []string) bool {
	l := strings.ToLower(text)
	for _, w := range words {
		w = strings.TrimSpace(strings.ToLower(w))
		if w == "" {
			continue
		}
		if strings.Contains(l, w) {
			return false
		}
	}
	return true
}

// extractIndexTokens 為倒排索引產生 token list（與舊 extractKeywordTokens 行為一致）。
// 注意這與 lexicon.go 的 tokenizeForLexicon 不同：這裡用 Han bigram，目的是為了匹配
// 使用者搜尋的關鍵字（通常為兩字詞），不做詞典 longest-match。
func extractIndexTokens(content string) []string {
	matches := indexTokenRe.FindAllString(strings.ToLower(content), -1)
	tokens := make([]string, 0, len(matches)*2)
	for _, m := range matches {
		if isHanOnlyToken(m) {
			tokens = append(tokens, hanBigrams(m)...)
			continue
		}
		tokens = append(tokens, m)
	}
	return tokens
}

func isHanOnlyToken(text string) bool {
	if text == "" {
		return false
	}
	for _, r := range text {
		if !unicode.Is(unicode.Han, r) {
			return false
		}
	}
	return true
}

func hanBigrams(text string) []string {
	runes := []rune(text)
	if len(runes) < 2 {
		return nil
	}
	if len(runes) == 2 {
		return []string{text}
	}
	bigrams := make([]string, 0, len(runes)-1)
	for i := 0; i < len(runes)-1; i++ {
		bigrams = append(bigrams, string(runes[i:i+2]))
	}
	return bigrams
}

// tokenOccurrences 將 content 切詞後過濾掉停用詞與過短 token，回傳 token -> 次數。
func tokenOccurrences(content string) map[string]int {
	occ := map[string]int{}
	for _, t := range extractIndexTokens(content) {
		if isTooShortKeyword(t) || stopWords[t] {
			continue
		}
		occ[t]++
	}
	return occ
}

func isTooShortKeyword(token string) bool {
	if isHanOnlyToken(token) {
		return len([]rune(token)) < 2
	}
	return len(token) <= 2
}

func dateOnly(createdAt string) string {
	if len(createdAt) >= 10 {
		return createdAt[:10]
	}
	return createdAt
}

// ── Schema setup & migration ──────────────────────────────────────────────────

func setupDatabase(db *sql.DB) error {
	stmts := []string{
		`CREATE TABLE IF NOT EXISTS posts (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			platform TEXT NOT NULL,
			author TEXT NOT NULL,
			content TEXT NOT NULL,
			created_at TEXT NOT NULL,
			created_date TEXT NOT NULL DEFAULT '',
			sentiment_label TEXT NOT NULL DEFAULT 'neutral',
			sentiment_score INTEGER NOT NULL DEFAULT 0
		)`,
		`CREATE TABLE IF NOT EXISTS keyword_index (
			keyword       TEXT NOT NULL,
			post_id       INTEGER NOT NULL,
			occurrences   INTEGER NOT NULL
		)`,
		`CREATE TABLE IF NOT EXISTS daily_aggregates (
			created_date  TEXT PRIMARY KEY,
			total         INTEGER NOT NULL,
			pos_count     INTEGER NOT NULL,
			neu_count     INTEGER NOT NULL,
			neg_count     INTEGER NOT NULL
		)`,
	}

	for _, s := range stmts {
		if _, err := db.Exec(s); err != nil {
			return err
		}
	}

	if err := ensureColumn(db, "posts", "created_date", "TEXT NOT NULL DEFAULT ''"); err != nil {
		return err
	}
	if err := ensureColumn(db, "posts", "sentiment_label", "TEXT NOT NULL DEFAULT 'neutral'"); err != nil {
		return err
	}
	if err := ensureColumn(db, "posts", "sentiment_score", "INTEGER NOT NULL DEFAULT 0"); err != nil {
		return err
	}

	indexes := []string{
		`CREATE INDEX IF NOT EXISTS idx_posts_date         ON posts(created_date)`,
		`CREATE INDEX IF NOT EXISTS idx_posts_date_sent    ON posts(created_date, sentiment_label)`,
		`CREATE INDEX IF NOT EXISTS idx_kw_post            ON keyword_index(post_id)`,
		`CREATE INDEX IF NOT EXISTS idx_kw_keyword_post    ON keyword_index(keyword, post_id)`,
	}
	for _, s := range indexes {
		if _, err := db.Exec(s); err != nil {
			return err
		}
	}

	return nil
}

func ensureColumn(db *sql.DB, table, column, decl string) error {
	rows, err := db.Query(fmt.Sprintf(`PRAGMA table_info(%s)`, table))
	if err != nil {
		return err
	}
	defer rows.Close()

	for rows.Next() {
		var (
			cid     int
			name    string
			ctype   string
			notNull int
			dflt    sql.NullString
			pk      int
		)
		if err := rows.Scan(&cid, &name, &ctype, &notNull, &dflt, &pk); err != nil {
			return err
		}
		if name == column {
			return nil
		}
	}

	stmt := fmt.Sprintf(`ALTER TABLE %s ADD COLUMN %s %s`, table, column, decl)
	_, err = db.Exec(stmt)
	return err
}

// rebuildAll 重建 sentiment 欄位、keyword_index、daily_aggregates。
// 適用於：(a) 從舊 schema 升級首次啟動；(b) 詞表 / token 規則更新後手動觸發。
// 策略：先 drop keyword_index 的索引與資料，sequential append（rowid 插入很快），
// 全部寫入後再重建索引。這避免了 1M+ 隨機 b-tree 插入。
func rebuildAll(db *sql.DB) (map[string]int, error) {
	for _, p := range []string{
		`PRAGMA synchronous=OFF`,
		`PRAGMA cache_size=-200000`,
		`PRAGMA temp_store=MEMORY`,
	} {
		if _, err := db.Exec(p); err != nil {
			return nil, err
		}
	}
	defer func() {
		_, _ = db.Exec(`PRAGMA synchronous=NORMAL`)
	}()

	if _, err := db.Exec(`DROP INDEX IF EXISTS idx_kw_post`); err != nil {
		return nil, err
	}
	if _, err := db.Exec(`DROP INDEX IF EXISTS idx_kw_keyword_post`); err != nil {
		return nil, err
	}

	tx, err := db.Begin()
	if err != nil {
		return nil, err
	}
	defer tx.Rollback() //nolint:errcheck

	if _, err := tx.Exec(`DELETE FROM keyword_index`); err != nil {
		return nil, err
	}
	if _, err := tx.Exec(`DELETE FROM daily_aggregates`); err != nil {
		return nil, err
	}

	rows, err := tx.Query(`SELECT id, content, created_at FROM posts`)
	if err != nil {
		return nil, err
	}

	type postRow struct {
		id        int
		content   string
		createdAt string
	}
	var posts []postRow
	for rows.Next() {
		var p postRow
		if err := rows.Scan(&p.id, &p.content, &p.createdAt); err != nil {
			rows.Close()
			return nil, err
		}
		posts = append(posts, p)
	}
	rows.Close()

	updPost, err := tx.Prepare(`UPDATE posts SET sentiment_label=?, sentiment_score=?, created_date=? WHERE id=?`)
	if err != nil {
		return nil, err
	}
	defer updPost.Close()

	insKW, err := tx.Prepare(`INSERT INTO keyword_index(keyword, post_id, occurrences) VALUES (?, ?, ?)`)
	if err != nil {
		return nil, err
	}
	defer insKW.Close()

	upsertAgg, err := tx.Prepare(`INSERT INTO daily_aggregates(created_date, total, pos_count, neu_count, neg_count)
		VALUES (?, 1, ?, ?, ?)
		ON CONFLICT(created_date) DO UPDATE SET
			total = total + 1,
			pos_count = pos_count + excluded.pos_count,
			neu_count = neu_count + excluded.neu_count,
			neg_count = neg_count + excluded.neg_count`)
	if err != nil {
		return nil, err
	}
	defer upsertAgg.Close()

	totalKW := 0
	for _, p := range posts {
		label, score := classifyText(p.content)
		date := dateOnly(p.createdAt)
		if _, err := updPost.Exec(label, score, date, p.id); err != nil {
			return nil, err
		}

		for tok, occ := range tokenOccurrences(p.content) {
			if _, err := insKW.Exec(tok, p.id, occ); err != nil {
				return nil, err
			}
			totalKW++
		}

		pos, neu, neg := 0, 0, 0
		switch label {
		case "positive":
			pos = 1
		case "negative":
			neg = 1
		default:
			neu = 1
		}
		if _, err := upsertAgg.Exec(date, pos, neu, neg); err != nil {
			return nil, err
		}
	}

	if err := tx.Commit(); err != nil {
		return nil, err
	}

	log.Printf("rebuild: creating indexes on keyword_index (%d rows)...", totalKW)
	tIdx := time.Now()
	if _, err := db.Exec(`CREATE INDEX IF NOT EXISTS idx_kw_post         ON keyword_index(post_id)`); err != nil {
		return nil, err
	}
	if _, err := db.Exec(`CREATE INDEX IF NOT EXISTS idx_kw_keyword_post ON keyword_index(keyword, post_id)`); err != nil {
		return nil, err
	}
	log.Printf("rebuild: indexes built in %.2fs", time.Since(tIdx).Seconds())

	return map[string]int{
		"posts":        len(posts),
		"keyword_rows": totalKW,
	}, nil
}

func writeJSON(w http.ResponseWriter, status int, payload interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func normalizeCreatedAt(value string) (string, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return time.Now().UTC().Format(time.RFC3339), nil
	}
	t, err := time.Parse(time.RFC3339, value)
	if err != nil {
		return "", fmt.Errorf("created_at must be RFC3339 format")
	}
	return t.UTC().Format(time.RFC3339), nil
}

// ── Read path ─────────────────────────────────────────────────────────────────

// fetchFilteredPostIDs 走索引：若有 include_keywords 從 keyword_index 取交集；
// 否則直接以 created_date 範圍掃 posts。
func fetchFilteredPosts(db *sql.DB, req StatsRequest) ([]Post, error) {
	fromDate, toDate, err := parseDateRange(req.FromDate, req.ToDate)
	if err != nil {
		return nil, err
	}

	includeKWs := normalizeKeywords(req.IncludeKeywords)
	postLimit := req.PostLimit
	if postLimit <= 0 {
		postLimit = 500
	}

	var (
		rows *sql.Rows
	)

	if len(includeKWs) > 0 {
		// 讓查詢計劃先用 idx_posts_date 範圍掃描（高選擇性），再用 keyword_index PK 做點查。
		placeholders := strings.Repeat("?,", len(includeKWs))
		placeholders = placeholders[:len(placeholders)-1]
		args := make([]interface{}, 0, len(includeKWs)+3)
		args = append(args, fromDate, toDate)
		for _, kw := range includeKWs {
			args = append(args, kw)
		}
		args = append(args, postLimit*2)

		query := fmt.Sprintf(`
			SELECT p.id, p.platform, p.author, p.content, p.created_at,
			       p.sentiment_label, p.sentiment_score
			FROM posts p
			WHERE p.created_date BETWEEN ? AND ?
			  AND EXISTS (
				SELECT 1 FROM keyword_index ki
				WHERE ki.post_id = p.id AND ki.keyword IN (%s)
			  )
			ORDER BY p.created_date DESC, p.id DESC
			LIMIT ?`, placeholders)
		rows, err = db.Query(query, args...)
	} else {
		rows, err = db.Query(`
			SELECT id, platform, author, content, created_at,
			       sentiment_label, sentiment_score
			FROM posts
			WHERE created_date BETWEEN ? AND ?
			ORDER BY created_date DESC, id DESC
			LIMIT ?`, fromDate, toDate, postLimit*2)
	}
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	posts := []Post{}
	for rows.Next() {
		var p Post
		if err := rows.Scan(&p.ID, &p.Platform, &p.Author, &p.Content, &p.CreatedAt, &p.Sentiment, &p.SentimentScore); err != nil {
			return nil, err
		}
		// exclude_keywords 仍走 in-memory 過濾（負向匹配不適合用倒排索引）
		if !containsNone(p.Content, req.ExcludeKeywords) {
			continue
		}
		posts = append(posts, p)
		if len(posts) >= postLimit {
			break
		}
	}

	return posts, nil
}

func normalizeKeywords(words []string) []string {
	out := []string{}
	seen := map[string]bool{}
	for _, w := range words {
		w = strings.ToLower(strings.TrimSpace(w))
		if w == "" || seen[w] {
			continue
		}
		seen[w] = true
		out = append(out, w)
	}
	return out
}

// computeTopKeywords 從已過濾的 posts subset 抽詞頻並排序（與 main 分支一致行為，
// 避免對 keyword_index 全表 GROUP BY 的高成本）。keyword_index 改為主要服務於
// include_keywords 過濾與 admin tooling。
func computeTopKeywords(posts []Post, excludeKWs []string, topN int) []KeywordCount {
	excludedMap := map[string]bool{}
	for _, w := range excludeKWs {
		w = strings.ToLower(strings.TrimSpace(w))
		if w != "" {
			excludedMap[w] = true
		}
	}

	freq := map[string]int{}
	for _, p := range posts {
		for tok, occ := range tokenOccurrences(p.Content) {
			if excludedMap[tok] {
				continue
			}
			freq[tok] += occ
		}
	}

	items := make([]KeywordCount, 0, len(freq))
	for k, c := range freq {
		items = append(items, KeywordCount{Keyword: k, Count: c})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].Count == items[j].Count {
			return items[i].Keyword < items[j].Keyword
		}
		return items[i].Count > items[j].Count
	})
	if len(items) > topN {
		items = items[:topN]
	}
	return items
}

// computeTrends 直接從 daily_aggregates 取（無關鍵字）；有關鍵字時退回對 posts 統計。
func computeTrends(db *sql.DB, fromDate, toDate string, postIDs []int) ([]TrendPoint, error) {
	if len(postIDs) == 0 {
		rows, err := db.Query(`
			SELECT created_date, total
			FROM daily_aggregates
			WHERE created_date BETWEEN ? AND ?
			ORDER BY created_date ASC`, fromDate, toDate)
		if err != nil {
			return nil, err
		}
		defer rows.Close()

		out := []TrendPoint{}
		for rows.Next() {
			var tp TrendPoint
			if err := rows.Scan(&tp.Date, &tp.Count); err != nil {
				return nil, err
			}
			out = append(out, tp)
		}
		return out, nil
	}

	// 有關鍵字過濾結果：以 posts 集合計算
	placeholders := strings.Repeat("?,", len(postIDs))
	placeholders = placeholders[:len(placeholders)-1]
	args := make([]interface{}, 0, len(postIDs))
	for _, id := range postIDs {
		args = append(args, id)
	}
	rows, err := db.Query(
		fmt.Sprintf(`SELECT created_date, COUNT(*) FROM posts WHERE id IN (%s) GROUP BY created_date ORDER BY created_date ASC`, placeholders),
		args...,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []TrendPoint{}
	for rows.Next() {
		var tp TrendPoint
		if err := rows.Scan(&tp.Date, &tp.Count); err != nil {
			return nil, err
		}
		out = append(out, tp)
	}
	return out, nil
}

// computeSentimentPercentage 無關鍵字時走 daily_aggregates；有關鍵字時統計提供的 posts。
func computeSentimentPercentage(db *sql.DB, fromDate, toDate string, posts []Post, hasKeywordFilter bool) (SentimentPercentage, error) {
	if !hasKeywordFilter {
		row := db.QueryRow(`
			SELECT COALESCE(SUM(total),0), COALESCE(SUM(pos_count),0), COALESCE(SUM(neu_count),0), COALESCE(SUM(neg_count),0)
			FROM daily_aggregates
			WHERE created_date BETWEEN ? AND ?`, fromDate, toDate)
		var total, pos, neu, neg int
		if err := row.Scan(&total, &pos, &neu, &neg); err != nil {
			return SentimentPercentage{}, err
		}
		if total == 0 {
			return SentimentPercentage{}, nil
		}
		return SentimentPercentage{
			Positive: round2(float64(pos) / float64(total) * 100),
			Neutral:  round2(float64(neu) / float64(total) * 100),
			Negative: round2(float64(neg) / float64(total) * 100),
		}, nil
	}

	if len(posts) == 0 {
		return SentimentPercentage{}, nil
	}
	pos, neu, neg := 0, 0, 0
	for _, p := range posts {
		switch p.Sentiment {
		case "positive":
			pos++
		case "negative":
			neg++
		default:
			neu++
		}
	}
	total := len(posts)
	return SentimentPercentage{
		Positive: round2(float64(pos) / float64(total) * 100),
		Neutral:  round2(float64(neu) / float64(total) * 100),
		Negative: round2(float64(neg) / float64(total) * 100),
	}, nil
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}

// ── Write path ────────────────────────────────────────────────────────────────

// insertPostTx 在單一 transaction 內執行：INSERT posts + INSERT keyword_index 多筆 + UPSERT daily_aggregates。
func insertPostTx(db *sql.DB, req InsertPostRequest, createdAt string) (InsertPostResponse, error) {
	label, score := classifyText(req.Content)
	createdDate := dateOnly(createdAt)

	tx, err := db.Begin()
	if err != nil {
		return InsertPostResponse{}, err
	}
	defer tx.Rollback() //nolint:errcheck

	res, err := tx.Exec(
		`INSERT INTO posts (platform, author, content, created_at, created_date, sentiment_label, sentiment_score)
		 VALUES (?, ?, ?, ?, ?, ?, ?)`,
		req.Platform, req.Author, req.Content, createdAt, createdDate, label, score,
	)
	if err != nil {
		return InsertPostResponse{}, err
	}

	id64, err := res.LastInsertId()
	if err != nil {
		return InsertPostResponse{}, err
	}
	postID := int(id64)

	stmt, err := tx.Prepare(`INSERT INTO keyword_index(keyword, post_id, occurrences) VALUES (?, ?, ?)`)
	if err != nil {
		return InsertPostResponse{}, err
	}
	for tok, occ := range tokenOccurrences(req.Content) {
		if _, err := stmt.Exec(tok, postID, occ); err != nil {
			stmt.Close()
			return InsertPostResponse{}, err
		}
	}
	stmt.Close()

	pos, neu, neg := 0, 0, 0
	switch label {
	case "positive":
		pos = 1
	case "negative":
		neg = 1
	default:
		neu = 1
	}
	if _, err := tx.Exec(`
		INSERT INTO daily_aggregates(created_date, total, pos_count, neu_count, neg_count)
		VALUES (?, 1, ?, ?, ?)
		ON CONFLICT(created_date) DO UPDATE SET
			total = total + 1,
			pos_count = pos_count + ?,
			neu_count = neu_count + ?,
			neg_count = neg_count + ?`,
		createdDate, pos, neu, neg, pos, neu, neg,
	); err != nil {
		return InsertPostResponse{}, err
	}

	if err := tx.Commit(); err != nil {
		return InsertPostResponse{}, err
	}

	return InsertPostResponse{ID: postID, Sentiment: label, SentimentScore: score}, nil
}

// ── HTTP handlers ─────────────────────────────────────────────────────────────

func main() {
	port := os.Getenv("STAT_PORT")
	if port == "" {
		port = "8002"
	}
	sqlitePath := os.Getenv("SQLITE_PATH")
	if sqlitePath == "" {
		sqlitePath = "./listenai.db"
	}

	db, err := sql.Open("sqlite", sqlitePath)
	if err != nil {
		log.Fatalf("failed to open sqlite: %v", err)
	}
	defer db.Close()

	// SQLite 啟動調校
	for _, pragma := range []string{
		`PRAGMA journal_mode=WAL`,
		`PRAGMA synchronous=NORMAL`,
		`PRAGMA temp_store=MEMORY`,
		`PRAGMA mmap_size=268435456`,
	} {
		if _, err := db.Exec(pragma); err != nil {
			log.Printf("pragma failed (%s): %v", pragma, err)
		}
	}

	if err := setupDatabase(db); err != nil {
		log.Fatalf("failed to setup database: %v", err)
	}

	// 啟動時若 daily_aggregates 為空但 posts 有資料 → 背景自動 backfill（從舊版 DB 升級）
	go func() {
		if err := autoBackfillIfNeeded(db); err != nil {
			log.Fatalf("failed to backfill: %v", err)
		}
	}()

	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		ready := backfillState.done && backfillState.err == nil
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":   "ok",
			"service":  "stat",
			"port":     port,
			"mode":     "precomputed",
			"ready":    ready,
			"backfill": map[string]interface{}{"running": backfillState.running, "done": backfillState.done},
		})
	})

	http.HandleFunc("/stats", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}

		var req StatsRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request body"})
			return
		}

		fromDate, toDate, err := parseDateRange(req.FromDate, req.ToDate)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}

		includeKWs := normalizeKeywords(req.IncludeKeywords)
		excludeKWs := normalizeKeywords(req.ExcludeKeywords)

		posts, err := fetchFilteredPosts(db, req)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}

		topKW := computeTopKeywords(posts, excludeKWs, 10)

		var trends []TrendPoint
		if len(includeKWs) == 0 {
			trends, err = computeTrends(db, fromDate, toDate, nil)
		} else {
			ids := make([]int, 0, len(posts))
			for _, p := range posts {
				ids = append(ids, p.ID)
			}
			trends, err = computeTrends(db, fromDate, toDate, ids)
		}
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}

		sentPct, err := computeSentimentPercentage(db, fromDate, toDate, posts, len(includeKWs) > 0)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}

		exampleLimit := req.ExampleLimit
		if exampleLimit <= 0 {
			exampleLimit = 5
		}
		examplePosts := posts
		if len(examplePosts) > exampleLimit {
			examplePosts = examplePosts[:exampleLimit]
		}

		// mention_count：無關鍵字 → 用 daily_aggregates 加總；有關鍵字 → 用回傳的 posts 數量
		mentionCount := len(posts)
		if len(includeKWs) == 0 {
			row := db.QueryRow(`SELECT COALESCE(SUM(total),0) FROM daily_aggregates WHERE created_date BETWEEN ? AND ?`, fromDate, toDate)
			_ = row.Scan(&mentionCount)
		}

		// 維持向後相容：trends 格式 sort by date asc
		sort.Slice(trends, func(i, j int) bool { return trends[i].Date < trends[j].Date })

		resp := StatsResponse{
			MentionCount:        mentionCount,
			TopKeywords:         topKW,
			Trends:              trends,
			ExamplePosts:        examplePosts,
			Posts:               posts,
			SentimentPercentage: sentPct,
		}
		writeJSON(w, http.StatusOK, resp)
	})

	http.HandleFunc("/posts", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}

		var req InsertPostRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request body"})
			return
		}

		req.Platform = strings.TrimSpace(req.Platform)
		req.Author = strings.TrimSpace(req.Author)
		req.Content = strings.TrimSpace(req.Content)

		if req.Platform == "" || req.Author == "" || req.Content == "" {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "platform, author, and content are required"})
			return
		}

		createdAt, err := normalizeCreatedAt(req.CreatedAt)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}

		resp, err := insertPostTx(db, req, createdAt)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusCreated, resp)
	})

	http.HandleFunc("/admin/rebuild", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		summary, err := rebuildAll(db)
		if err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"status": "ok", "summary": summary})
	})

	addr := ":" + port
	log.Printf("stat service listening on %s", addr)
	if err := http.ListenAndServe(addr, nil); err != nil {
		log.Fatalf("server failed: %v", err)
	}
}

// 全域 backfill 狀態旗標（讓 /health 回報是否準備就緒）
var backfillState = struct {
	running bool
	done    bool
	err     error
}{}

// autoBackfillIfNeeded：若 posts 表有資料但 daily_aggregates 為空，視為剛從舊 schema 升級，
// 同步執行 rebuild。對小 / 中等規模資料同步即可；超大規模可改為背景任務但需注意一致性。
func autoBackfillIfNeeded(db *sql.DB) error {
	var postCount, aggCount int
	if err := db.QueryRow(`SELECT COUNT(*) FROM posts`).Scan(&postCount); err != nil {
		return err
	}
	if err := db.QueryRow(`SELECT COUNT(*) FROM daily_aggregates`).Scan(&aggCount); err != nil {
		return err
	}
	if postCount == 0 || aggCount > 0 {
		backfillState.done = true
		return nil
	}
	log.Printf("auto-backfill: posts=%d, aggregates=0; rebuilding...", postCount)
	backfillState.running = true
	t0 := time.Now()
	summary, err := rebuildAll(db)
	backfillState.running = false
	backfillState.done = true
	backfillState.err = err
	if err != nil {
		return err
	}
	log.Printf("auto-backfill done in %.2fs: %v", time.Since(t0).Seconds(), summary)
	return nil
}
